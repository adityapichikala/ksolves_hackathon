# Failure Modes & System Resilience

This document describes 3 documented failure scenarios the ShopWave Agent is designed to handle, and explains exactly how the system responds to each.

---

## Scenario 1: Complete Tool Timeout (Hostile Mock Failures)

### Description

A read tool such as `check_refund_eligibility`, `get_customer`, or `get_order` hangs for longer than the configured timeout, or returns a cascading series of HTTP 500 errors. In production, this could be caused by a downstream database outage, a Redis cache miss, or a misconfigured network path.

### Chaos injection model (in development)

| Chaos event | Probability | Behavior |
|---|---|---|
| 3-second timeout | 15% | `time.sleep(3)` → raise `ToolExecutionError(code=504)` |
| Internal server error | 5% | Raise `ToolExecutionError(code=500)` |
| Malformed JSON response | 5% | Return invalid string instead of dict |

### How the system handles it

1. **`tools.py` raises `ToolExecutionError`** — the error bubbles up from `TOOL_REGISTRY[tool_name](**args)` inside `agent.py`'s `_execute_single_tool()`.

2. **`agent.py` catches it in the ReAct loop** — the error is appended to `actions` with `"error"` key and a `"ERROR: ..."` string is added to `context`. The loop continues.

3. **`main.py`'s retry loop intercepts it** — `process_single_ticket()` catches `ToolExecutionError` and all other exceptions, then retries the entire `resolve_ticket()` call up to 3 times with exponential backoff (2s → 4s → 8s).

4. **Dead-letter queue** — If all 3 attempts fail (e.g., chaos dice keep landing on error), the ticket is converted to a `DeadLetterEntry` and written to `dead_letter_queue.json` with the full traceback and raw ticket data. The `ThreadPoolExecutor` worker for that ticket is released; it does not crash or block other workers.

### Outcome

The main process completes successfully. Affected tickets are isolated in `dead_letter_queue.json` for human review. No ticket crashes the application.

---

## Scenario 2: The Hallucination / Low-Confidence Trap

### Description

The LLM attempts to take a write action (e.g., `issue_refund`) without having first verified the customer's identity or located the order. This is a hallucination scenario: the model reasons incorrectly that it has enough context when it does not.

### How the system handles it

1. **Pre-write confidence gate** — Before every write tool call (`issue_refund`, `send_reply`, `escalate`), `calculate_confidence()` is called:

   ```
   score  = triage_baseline × 0.25
           + (customer verified ? +0.20 : -0.15)
           + (order located ? +0.20 : -0.15)
           + (eligibility checked ? +0.15 : 0)
           + (product verified ? +0.05 : 0)
           - (error_rate × 0.25)
           + (read_tools >= 3 ? +0.05 : 0)
   ```

   If `score < 0.6`, the write action is **blocked**.

2. **Automatic escalation instead of write** — When the gate fails, the agent does NOT call the requested write tool. Instead, it auto-generates an `escalate` tool call with a structured summary:

   ```python
   {
       "name": "escalate",
       "arguments": {
           "ticket_id": ticket["ticket_id"],
           "reason": f"Confidence score {score:.2f} below threshold (0.6). "
                     f"Tools tried: [get_customer, get_order]. "
                     f"Last error: None.",
           "priority": _urgency_to_priority(classification.urgency),
           "summary": "[AUTO-ESCALATE on confidence] ..."
       }
   }
   ```

3. **Minimum 3-tool-call rule** — The ReAct loop defers all write tools until at least 3 tool calls have been made. Even with a confidence score ≥ 0.6, the agent must first call `get_customer`, `get_order`, and `check_refund_eligibility` (or equivalent read tools) before any write action is permitted.

### Outcome

No unauthorized refund or reply is issued. The ticket is escalated to a human agent with a full structured summary of what the agent tried and why confidence was insufficient.

---

## Scenario 3: Missing Context / Ambiguous Tickets

### Description

A customer submits a ticket with no order ID, no product description, and no actionable detail (e.g., *"my thing is broken pls help"* — TKT-020 from the dataset). The agent has no lookup keys and no policy anchor. Resolving the ticket would require guessing.

### How the system handles it

1. **Pre-loop triage classifier** — `classify_ticket()` runs once before the ReAct loop begins. It assigns a **resolvability score** of 0.0–1.0 based on signals in the raw ticket:

   | Factor | Score delta |
   |---|---|
   | Order ID present (`ORD-XXXX`) | +0.15 |
   | Email present | +0.10 |
   | Category is Refund/Exchange | +0.10 |
   | Urgency is Low/Medium | +0.10 |
   | Body length < 20 characters | −0.20 |
   | No order ID AND no email | −0.25 |
   | Warranty/replacement keywords | −0.15 |
   | Threatening language | −0.20 |

   For a completely ambiguous ticket (no order ID, no email, vague body), the baseline score drops to ~0.35.

2. **Confidence compounding** — Even if the agent attempts to resolve such a ticket, the confidence score in `calculate_confidence()` cannot recover because `get_order` will fail to find anything, and `check_refund_eligibility` has no anchor. The final score will fall below 0.6, triggering Scenario 2 (auto-escalation).

3. **Escalation before guessing** — The `recommended_action` in the classification dataclass is set to `"escalate"` when the resolvability score is below 0.5. The system sends a professional clarification reply asking for the order ID rather than attempting a blind resolution.

### Example: TKT-020

```
Subject: "my thing is broken pls help"
Body:    "hey so the thing i bought isnt working right can you help me out"
```

**Triage output:**
- `urgency`: Medium (vague but not threatening)
- `category`: Complaint
- `resolvability_score`: 0.35 (no order ID, no email, short body)
- `recommended_action`: "escalate"

**ReAct loop behavior:**
- Agent attempts `get_customer` with no email → fails to identify
- Agent attempts `get_order` with no order ID → no match
- `calculate_confidence()` returns score ~0.15 (below 0.6 threshold)
- Auto-escalation triggered with structured summary

### Outcome

The ticket is escalated to a human agent with a structured summary requesting the order ID or additional details. No refund or action is taken without verifiable context.