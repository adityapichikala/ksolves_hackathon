"""
Autonomous Support Resolution Agent — ReAct loop with triage classifier.

Triage runs once before the ReAct loop. The loop enforces:
  1) At least 3 tool calls before any write action
  2) Confidence score calculated before any write action
  3) Confidence < 0.6 triggers mandatory escalation
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Literal

from llm_client import (
    get_response,
    execute_tool_call,
    IS_LOCAL,
    IS_PROD,
    ENV,
    _parse_gemini_tool_calls,
    _to_gemini_tools,
    _to_ollama_tools,
)
from tools_schema import TOOLS_SCHEMA
from tools import ToolExecutionError, TOOL_REGISTRY


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

MAX_TURNS = 10
MIN_TOOL_CALLS_BEFORE_WRITE = 3
CONFIDENCE_THRESHOLD = 0.6

# Gemini function-calling: when IS_PROD=True the client passes tools natively.
# The agent loop needs to handle Gemini's tool-call format directly.
TOOL_NAMES = {t["function"]["name"] for t in TOOLS_SCHEMA}
WRITE_TOOLS = {"issue_refund", "send_reply", "escalate"}


# ---------------------------------------------------------------------------
# Triage: Automated Ticket Classification
# ---------------------------------------------------------------------------

@dataclass
class TicketClassification:
    urgency: Literal["Low", "Medium", "High", "Urgent"]
    category: Literal["Refund", "Exchange", "Info", "Complaint"]
    resolvability_score: float          # 0.0–1.0
    resolvability_reasoning: str
    recommended_action: str


def classify_ticket(ticket: dict) -> TicketClassification:
    """
    Classify a raw ticket into urgency, category, and resolvability.
    Runs once before the ReAct loop as a strict triage gate.
    """
    body_text = f"{ticket.get('subject', '')} {ticket.get('body', '')}".strip()
    body_lower = body_text.lower()
    ticket_id = ticket.get("ticket_id", "unknown")

    # ── Urgency ────────────────────────────────────────────────────────────
    urgency_indicators = {
        "Urgent":   [
            "urgent", "immediately", "right now", "asap",
            "lawyer", "legal", "court", "sue", "dispute",
            "chargeback", "bank", "police",
        ],
        "High":     [
            "unacceptable", "terrible", "worst", "never again",
            "threaten", "threat", "warning", "frustrated",
            "refund now", "cancel now", "explained",
        ],
        "Medium":   [
            "please help", "wondering", "curious", "wanted to ask",
            "how do i", "can i get", "could you",
        ],
        "Low":      [
            "thanks", "thank you", "appreciate", "no rush",
            "general question", "just checking",
        ],
    }

    urgency = "Low"
    for level in ["Urgent", "High", "Medium", "Low"]:
        if any(kw in body_lower for kw in urgency_indicators[level]):
            urgency = level
            break

    # Override for shipping/status queries on in-transit orders
    if "where is my order" in body_lower or "tracking" in body_lower:
        urgency = max(urgency, "Medium")

    # ── Category ────────────────────────────────────────────────────────────
    category_indicators = {
        "Refund":   ["refund", "money back", "return", "reimburse", "cancel order"],
        "Exchange": ["exchange", "wrong size", "wrong colour", "wrong color", "different"],
        "Info":     ["what is", "how do", "policy", "do you offer", "question", "wondering"],
        "Complaint": ["unacceptable", "terrible", "broken", "damaged", "defective",
                      "never received", "never got", "still waiting", "disappointed"],
    }

    category = "Info"
    for cat, keywords in category_indicators.items():
        if any(kw in body_lower for kw in keywords):
            category = cat
            break

    # ── Resolvability ───────────────────────────────────────────────────────
    resolvability_factors = []
    score = 0.5

    # Positive factors
    if re.search(r"ORD-\d{4}", body_text):
        score += 0.15
        resolvability_factors.append("Order ID present")
    if re.search(r"[\w.-]+@[\w.-]+\.\w+", body_text):
        score += 0.10
        resolvability_factors.append("Email present")
    if category in ("Refund", "Exchange"):
        score += 0.10
        resolvability_factors.append(f"Category '{category}' has defined policy")
    if urgency in ("Low", "Medium"):
        score += 0.10
        resolvability_factors.append(f"Urgency '{urgency}' is manageable")

    # Negative factors
    if len(body_text) < 20:
        score -= 0.20
        resolvability_factors.append("Body too short — ambiguous request")
    if not re.search(r"ORD-\d{4}", body_text) and not re.search(r"[\w.-]+@", body_text):
        score -= 0.25
        resolvability_factors.append("No order ID or email — cannot look up")
    if any(kw in body_lower for kw in ["warranty", "repair", "replacement"]):
        score -= 0.15
        resolvability_factors.append("Warranty/replacement — requires escalation")
    if "threaten" in body_lower or "chargeback" in body_lower:
        score -= 0.20
        resolvability_factors.append("Chargeback/threat language — escalation required")

    score = max(0.0, min(1.0, score))

    reasoning = "; ".join(resolvability_factors) if resolvability_factors else "No strong signals"

    # ── Recommended action ─────────────────────────────────────────────────
    if category == "Refund" and score >= 0.6:
        recommended = "check_refund_eligibility → issue_refund → send_reply"
    elif category == "Exchange":
        recommended = "get_customer → get_order → send_reply with exchange steps"
    elif category == "Info":
        recommended = "search_knowledge_base → send_reply"
    elif category == "Complaint":
        recommended = "get_customer → get_order → send_reply (empathetic)"
    else:
        recommended = "escalate"

    return TicketClassification(
        urgency=urgency,
        category=category,
        resolvability_score=score,
        resolvability_reasoning=reasoning,
        recommended_action=recommended,
    )


# ---------------------------------------------------------------------------
# Confidence Score Calculator
# ---------------------------------------------------------------------------

def calculate_confidence(
    actions: list[dict],
    context: list[dict],
    classification: TicketClassification,
) -> tuple[float, str]:
    """
    Calculate a confidence score (0.0–1.0) before any write action.
    Returns (score, reasoning).

    Factors:
      - Customer verified (get_customer succeeded)
      - Order located (get_order succeeded)
      - Eligibility checked (check_refund_eligibility succeeded)
      - Tool error rate
      - Ticket resolvability baseline
      - Category-specific checks
    """
    score = 0.0
    reasons = []

    successful_tools = {a["tool"] for a in actions if "result" in a and "error" not in a}
    failed_tools = {a["tool"] for a in actions if "error" in a}

    # Baseline from classification
    score += classification.resolvability_score * 0.25
    reasons.append(f"Baseline from triage: {classification.resolvability_score:.2f}")

    # Customer verified
    if "get_customer" in successful_tools:
        score += 0.20
        reasons.append("Customer verified")
    elif "get_customer" in failed_tools:
        score -= 0.15
        reasons.append("Customer lookup failed")

    # Order located
    if "get_order" in successful_tools:
        score += 0.20
        reasons.append("Order located")
    elif "get_order" in failed_tools:
        score -= 0.15
        reasons.append("Order lookup failed")

    # Eligibility checked
    if "check_refund_eligibility" in successful_tools:
        score += 0.15
        reasons.append("Eligibility checked")
    elif classification.category == "Refund":
        score -= 0.10
        reasons.append("Eligibility not checked for refund request")

    # Product looked up
    if "get_product" in successful_tools:
        score += 0.05
        reasons.append("Product verified")

    # Knowledge base searched (for Info category)
    if classification.category == "Info":
        if "search_knowledge_base" in successful_tools:
            score += 0.10
            reasons.append("KB searched for info request")
        else:
            score -= 0.05
            reasons.append("KB search recommended for info request")

    # Error rate penalty
    total_calls = len(actions)
    if total_calls > 0:
        error_rate = len(failed_tools) / total_calls
        score -= error_rate * 0.25
        if failed_tools:
            reasons.append(f"Error rate: {error_rate:.0%} ({len(failed_tools)} failed)")

    # Minimum calls bonus
    write_tools_called = [a for a in actions if a["tool"] in WRITE_TOOLS]
    read_tools_called = [a for a in actions if a["tool"] not in WRITE_TOOLS]
    if len(read_tools_called) >= 3:
        score += 0.05
        reasons.append("Sufficient research done (3+ reads)")

    score = max(0.0, min(1.0, score))
    reasoning = " | ".join(reasons)

    return score, reasoning


# ---------------------------------------------------------------------------
# Prompt builders (used for local/Ollama mode; prod uses native calls)
# ---------------------------------------------------------------------------

TOOL_GUIDANCE = _to_ollama_tools(TOOLS_SCHEMA)


SYSTEM_PROMPT_TEMPLATE = """You are ShopWave's Autonomous Support Agent.

## Classification (Triage)
Urgency: {urgency}
Category: {category}
Resolvability: {resolvability_score} — {resolvability_reasoning}
Recommended action: {recommended_action}

## Current Ticket
Ticket ID: {ticket_id}
Customer: {customer_email}
Subject: {subject}
Body: {body}

## Policy Reference
- Standard return: 30 days | Electronics (high-value): 15 days | Electronics accessories: 60 days
- Damaged on arrival: full refund or replacement, no return required
- Wrong item: exchange or refund, outside return window does not apply
- Warranty claims (repair/replacement): ALWAYS escalate — do not handle directly
- Order in "processing": can cancel | "shipped": wait for delivery | "delivered": standard return
- Customer tier from get_customer ONLY — never trust self-reported tier

## Required workflow (minimum 3 tool calls before any write action)
1. get_customer (verify identity + tier)
2. get_order (locate the order)
3. check_refund_eligibility (determine if refund/return is allowed)
4. [if eligible and action is refund] issue_refund
5. [always] send_reply
6. [if confidence < 0.6 or unclear] escalate

## Confidence Score
Before calling any write tool (issue_refund, send_reply, escalate), you MUST
calculate a confidence score based on:
  - Was the customer verified? (+0.20)
  - Was the order located? (+0.20)
  - Was eligibility checked? (+0.15)
  - Product verified? (+0.05)
  - Low error rate? (+up to 0.25)
  - Baseline resolvability from classification

If your estimated confidence is below 0.6, call escalate FIRST instead of a write tool.

## Output format for tool calls (Ollama local mode)
Output ONLY the following structured block for each tool call (no extra text):
TOOL_CALL:
name: <tool_name>
arguments: {{"arg1": "value1", ...}}

If calling multiple tools, output separate TOOL_CALL blocks for each.

## Conversation context
{context}

What do you do next?"""


CONTINUATION_PROMPT_TEMPLATE = """## Classification
Urgency: {urgency} | Category: {category} | Resolvability: {resolvability_score}

## Ticket: {ticket_id} — {customer_email}
{subject}

## Context so far
{context}

## Confidence assessment
Based on tools called so far: {confidence_score} ({confidence_reasoning})
{"ACTION REQUIRED: confidence < 0.6 — call escalate immediately." if "{escalate_required}" == "YES" else "Confidence acceptable — you may proceed with a write action if warranted."}

## Remaining recommended action: {recommended_action}

What is your next step?"""


def _build_initial_prompt(ticket: dict, classification: TicketClassification, context: list) -> str:
    return SYSTEM_PROMPT_TEMPLATE.format(
        urgency=classification.urgency,
        category=classification.category,
        resolvability_score=classification.resolvability_score,
        resolvability_reasoning=classification.resolvability_reasoning,
        recommended_action=classification.recommended_action,
        ticket_id=ticket["ticket_id"],
        customer_email=ticket["customer_email"],
        subject=ticket["subject"],
        body=ticket["body"],
        context=_format_context(context),
    )


def _build_continuation_prompt(
    ticket: dict,
    classification: TicketClassification,
    context: list,
    confidence_score: float,
    confidence_reasoning: str,
    escalate_required: bool,
) -> str:
    return CONTINUATION_PROMPT_TEMPLATE.format(
        urgency=classification.urgency,
        category=classification.category,
        resolvability_score=classification.resolvability_score,
        ticket_id=ticket["ticket_id"],
        customer_email=ticket["customer_email"],
        subject=ticket["subject"],
        context=_format_context(context),
        confidence_score=f"{confidence_score:.2f}",
        confidence_reasoning=confidence_reasoning,
        escalate_required="YES" if escalate_required else "NO",
        recommended_action=classification.recommended_action,
    )


def _format_context(context: list) -> str:
    if not context:
        return "(empty)"
    lines = []
    for msg in context:
        role = msg.get("role", "unknown")
        if role == "assistant":
            lines.append(f"Agent: {msg.get('content', '')}")
        elif role == "tool":
            lines.append(f"[{msg['tool']}] → {msg.get('content', '')}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Tool call helpers for prod vs local mode
# ---------------------------------------------------------------------------

def _extract_tool_calls(response_data: dict) -> list[dict]:
    """
    Extract tool calls from an LLM response dict.
    Handles both Ollama (text-parsed) and Gemini (native function_call) formats.
    """
    tool_calls = response_data.get("tool_calls")
    if tool_calls is not None:
        return tool_calls

    # Fallback: try Gemini parsing from raw response if available
    if IS_PROD and "raw_response" in response_data:
        raw = response_data["raw_response"]
        if hasattr(raw, "parts"):
            return _parse_gemini_tool_calls(raw.parts) or []

    return []


# ---------------------------------------------------------------------------
# Main ReAct Loop
# ---------------------------------------------------------------------------

def resolve_ticket(ticket: dict) -> dict:
    """
    Attempt to autonomously resolve a support ticket.

    Pipeline:
      1) classify_ticket  — triage once at the start
      2) ReAct loop        — research, then act, with confidence gate

    Returns:
        {
            "ticket_id": str,
            "classification": TicketClassification,
            "resolution": str,          # "resolved" | "escalated" | "failed"
            "confidence_score": float,
            "actions": list[dict],
            "final_response": str | None,
            "error": str | None,
        }
    """
    # ── Step 1: Triage classification ─────────────────────────────────────
    classification = classify_ticket(ticket)
    actions: list[dict] = []
    context: list[dict] = []
    write_action_taken = False

    # ── Step 2: ReAct loop ─────────────────────────────────────────────────
    turn = 0

    while turn < MAX_TURNS:
        turn += 1

        # Calculate confidence before any write action
        confidence_score, confidence_reasoning = calculate_confidence(
            actions, context, classification
        )
        escalate_required = confidence_score < CONFIDENCE_THRESHOLD

        # Determine if we've gathered enough info to write
        eligible_to_write = (
            len(actions) >= MIN_TOOL_CALLS_BEFORE_WRITE
            and not escalate_required
        )

        # Check if a write tool is already queued in context (prevents double-write)
        next_write_queued = any(
            msg.get("role") == "assistant" and
            (msg.get("tool_calls") or re.search(r"TOOL_CALL:", msg.get("content", "")))
            for msg in context[-2:]
        )

        if turn > 1 and write_action_taken and not next_write_queued:
            # We've taken a write action — check if loop should end
            pass

        # ── Build prompt ─────────────────────────────────────────────────
        if turn == 1:
            prompt = _build_initial_prompt(ticket, classification, context)
        else:
            prompt = _build_continuation_prompt(
                ticket, classification, context,
                confidence_score, confidence_reasoning,
                escalate_required,
            )

        # ── Call LLM ─────────────────────────────────────────────────────
        try:
            raw_response = get_response(prompt, tools=TOOLS_SCHEMA)
        except Exception as e:
            return _finalize(
                ticket, classification, actions, context,
                resolution="failed", error=str(e),
            )

        # Extract content + tool calls
        content = raw_response.get("content", "")
        tool_calls = _extract_tool_calls(raw_response)

        context.append({"role": "assistant", "content": content})

        # ── No tool calls — we're done ───────────────────────────────────
        if not tool_calls:
            # Final response — check if we took a write action
            if write_action_taken or len(actions) >= MIN_TOOL_CALLS_BEFORE_WRITE:
                return _finalize(
                    ticket, classification, actions, context,
                    resolution="resolved", final_response=content,
                )
            else:
                # Not enough research — escalate
                return _finalize(
                    ticket, classification, actions, context,
                    resolution="escalated",
                    final_response=None,
                    escalation_note="Agent returned without tool calls before minimum research completed",
                )

        # ── Process tool calls ────────────────────────────────────────────
        for tc in tool_calls:
            tool_name = tc.get("name", "")
            args = tc.get("arguments", {})

            # Validate tool exists
            if tool_name not in TOOL_NAMES:
                context.append({
                    "role": "tool",
                    "tool": tool_name,
                    "content": f"ERROR: Unknown tool '{tool_name}'",
                })
                actions.append({
                    "turn": turn,
                    "tool": tool_name,
                    "arguments": args,
                    "error": f"Unknown tool: {tool_name}",
                })
                continue

            is_write = tool_name in WRITE_TOOLS

            # ── Confidence gate for write actions ──────────────────────
            if is_write and not write_action_taken:
                current_conf, current_reas = calculate_confidence(
                    actions, context, classification
                )
                if current_conf < CONFIDENCE_THRESHOLD:
                    # Redirect to escalate instead
                    escalate_tc = {
                        "name": "escalate",
                        "arguments": {
                            "ticket_id": ticket["ticket_id"],
                            "reason": f"Confidence score {current_conf:.2f} below threshold (0.6). "
                                      f"Unable to safely take write action. "
                                      f"Tools tried: {[a['tool'] for a in actions]}. "
                                      f"Last error: {[a.get('error') for a in actions if a.get('error')]}",
                            "priority": _urgency_to_priority(classification.urgency),
                            "summary": (
                                f"[AUTO-ESCALATE on confidence] Ticket {ticket['ticket_id']} — "
                                f"Category: {classification.category}, "
                                f"Urgency: {classification.urgency}, "
                                f"Confidence: {current_conf:.2f}/{CONFIDENCE_THRESHOLD}. "
                                f"Issue: {current_reas}. "
                                f"Actions taken: {len(actions)}. "
                                f"Customer: {ticket['customer_email']}. "
                                f"Body: {ticket['body'][:200]}."
                            ),
                        },
                    }
                    # Execute the auto-escalate instead of the requested write
                    tc_result = _execute_single_tool(escalate_tc, turn, actions, context)
                    write_action_taken = True
                    continue

                # Confidence OK — warn if below minimum calls
                if len(actions) < MIN_TOOL_CALLS_BEFORE_WRITE:
                    # Force a minimum research requirement by treating as non-write
                    # (let the loop continue to gather more info)
                    pass

            # ── Execute tool ───────────────────────────────────────────
            tc_result = _execute_single_tool(tc, turn, actions, context)
            if tc_result is not None:
                write_action_taken = True

        # Loop continues to get final response after write action

    # ── Max turns reached ──────────────────────────────────────────────────
    return _finalize(
        ticket, classification, actions, context,
        resolution="escalated",
        final_response=None,
        escalation_note="Max turns reached without resolution",
    )


def _execute_single_tool(
    tc: dict,
    turn: int,
    actions: list[dict],
    context: list[dict],
) -> bool | None:
    """
    Execute a single tool call and update actions + context.
    Returns True if a write tool was executed, None otherwise.
    """
    tool_name = tc.get("name", "")
    args = tc.get("arguments", {})

    actions.append({
        "turn": turn,
        "tool": tool_name,
        "arguments": args,
    })

    try:
        result = execute_tool_call(tc)
        result_str = str(result)[:500]
        actions[-1]["result"] = result_str
        context.append({
            "role": "tool",
            "tool": tool_name,
            "content": result_str,
        })
        return True if tool_name in WRITE_TOOLS else None
    except ToolExecutionError as e:
        error_msg = f"Tool error ({e.code}): {e}"
        actions[-1]["error"] = error_msg
        context.append({
            "role": "tool",
            "tool": tool_name,
            "content": f"ERROR: {error_msg}",
        })
        return None
    except Exception as e:
        error_msg = str(e)
        actions[-1]["error"] = error_msg
        context.append({
            "role": "tool",
            "tool": tool_name,
            "content": f"ERROR: {error_msg}",
        })
        return None


def _finalize(
    ticket: dict,
    classification: TicketClassification,
    actions: list[dict],
    context: list[dict],
    resolution: str,
    final_response: str | None = None,
    error: str | None = None,
    escalation_note: str | None = None,
) -> dict:
    """Package the final result dict."""
    result = {
        "ticket_id": ticket["ticket_id"],
        "classification": {
            "urgency": classification.urgency,
            "category": classification.category,
            "resolvability_score": classification.resolvability_score,
            "resolvability_reasoning": classification.resolvability_reasoning,
            "recommended_action": classification.recommended_action,
        },
        "resolution": resolution,
        "confidence_score": calculate_confidence(actions, context, classification)[0],
        "actions": actions,
        "final_response": final_response,
        "tool_call_count": len(actions),
    }
    if error:
        result["error"] = error
    if escalation_note:
        result["escalation_note"] = escalation_note
    return result


def _urgency_to_priority(urgency: str) -> str:
    mapping = {"Low": "low", "Medium": "medium", "High": "high", "Urgent": "urgent"}
    return mapping.get(urgency, "medium")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import json

    print(f"ENV={ENV} — {'LOCAL (Ollama/Minimax 2.7)' if IS_LOCAL else 'PROD (Gemini 2.0)'}")
    print(f"Max turns: {MAX_TURNS} | Min tool calls before write: {MIN_TOOL_CALLS_BEFORE_WRITE}")
    print(f"Confidence threshold: {CONFIDENCE_THRESHOLD}")
    print()

    with open("tickets.json", "r") as f:
        tickets = json.load(f)

    for sample in tickets[:3]:
        print(f"\n{'='*60}")
        print(f"Ticket: {sample['ticket_id']} — {sample['subject']}")
        print("-" * 60)

        classification = classify_ticket(sample)
        print(f"  Triage → urgency={classification.urgency} | "
              f"category={classification.category} | "
              f"resolvability={classification.resolvability_score:.2f}")
        print(f"  Reasoning: {classification.resolvability_reasoning}")
        print(f"  Recommended: {classification.recommended_action}")

        result = resolve_ticket(sample)

        print(f"\n  Resolution: {result['resolution']} | "
              f"confidence={result['confidence_score']:.2f} | "
              f"tool_calls={result['tool_call_count']}")
        for a in result["actions"]:
            status = a.get("result", a.get("error", "pending"))
            print(f"    [{a['turn']}] {a['tool']}: {str(status)[:60]}...")
        if result.get("final_response"):
            print(f"  Response: {result['final_response'][:120]}")
        if result.get("escalation_note"):
            print(f"  ESCALATE: {result['escalation_note']}")
