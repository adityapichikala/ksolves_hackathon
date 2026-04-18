"""
main.py — Hackathon submission entry point.

Loads all 20 tickets from tickets.json and processes them concurrently via
ThreadPoolExecutor. Each ticket gets a retry loop with exponential backoff
(3 attempts). Fully processed tickets are written to audit_log.json.
Tickets that exhaust all retries are routed to dead_letter_queue.json.

Usage:
    python main.py            # uses ENV=local by default
    ENV=prod python main.py  # uses Gemini 2.0
"""

from __future__ import annotations

import json
import os
import random
import sys
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

BASE_DIR = Path(__file__).parent
TICKETS_PATH = BASE_DIR / "tickets.json"
AUDIT_LOG_PATH = BASE_DIR / "audit_log.json"
DEAD_LETTER_PATH = BASE_DIR / "dead_letter_queue.json"

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

MAX_WORKERS = 10          # concurrent tickets processed at once
MAX_RETRIES = 3           # retry budget per ticket
BASE_BACKOFF_SECS = 2.0   # exponential base: 2s, 4s, 8s


# ---------------------------------------------------------------------------
# Result types
# ---------------------------------------------------------------------------

@dataclass
class ProcessedTicket:
    ticket_id: str
    classification: dict[str, Any]
    resolution: str          # "resolved" | "escalated" | "failed"
    confidence_score: float
    actions: list[dict]
    final_response: str | None
    tool_call_count: int
    attempts: int
    error: str | None = None

    def to_dict(self) -> dict:
        return {
            "ticket_id": self.ticket_id,
            "classification": self.classification,
            "resolution": self.resolution,
            "confidence_score": self.confidence_score,
            "actions": self.actions,
            "final_response": self.final_response,
            "tool_call_count": self.tool_call_count,
            "attempts": self.attempts,
            "error": self.error,
        }


@dataclass
class DeadLetterEntry:
    ticket_id: str
    raw_ticket: dict
    error: str
    traceback: str
    attempts: int
    failed_at: str

    def to_dict(self) -> dict:
        return {
            "ticket_id": self.ticket_id,
            "raw_ticket": self.raw_ticket,
            "error": self.error,
            "traceback": self.traceback,
            "attempts": self.attempts,
            "failed_at": self.failed_at,
        }


# ---------------------------------------------------------------------------
# Audit logger
# ---------------------------------------------------------------------------

def write_audit_log(results: list[ProcessedTicket]) -> None:
    """
    Write all completed ticket results to audit_log.json.
    Each entry is a clean, enterprise-ready JSON object.
    """
    log = {
        "metadata": {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "env": os.getenv("ENV", "local"),
            "total_processed": len(results),
            "resolved": sum(1 for r in results if r.resolution == "resolved"),
            "escalated": sum(1 for r in results if r.resolution == "escalated"),
            "failed": sum(1 for r in results if r.resolution == "failed"),
        },
        "results": [r.to_dict() for r in results],
    }
    with open(AUDIT_LOG_PATH, "w", encoding="utf-8") as f:
        json.dump(log, f, indent=2, ensure_ascii=False)
    print(f"\n[AUDIT] audit_log.json written — {len(results)} tickets")


def write_dead_letter_queue(entries: list[DeadLetterEntry]) -> None:
    """
    Append dead-letter entries to dead_letter_queue.json.
    """
    # Load existing dead_letters list if file exists
    existing: list[dict] = []
    if DEAD_LETTER_PATH.exists():
        try:
            with open(DEAD_LETTER_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
                existing = data.get("dead_letters", [])
        except Exception:
            existing = []

    # Merge and deduplicate by ticket_id
    ids_seen = {e["ticket_id"] for e in existing}
    merged = existing + [e.to_dict() for e in entries if e.ticket_id not in ids_seen]

    dlq = {
        "metadata": {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "env": os.getenv("ENV", "local"),
            "total_dead_letters": len(merged),
        },
        "dead_letters": merged,
    }
    with open(DEAD_LETTER_PATH, "w", encoding="utf-8") as f:
        json.dump(dlq, f, indent=2, ensure_ascii=False)
    print(f"\n[DLQ] dead_letter_queue.json written — {len(entries)} new entries")


# ---------------------------------------------------------------------------
# Retry loop with exponential backoff
# ---------------------------------------------------------------------------

def process_single_ticket(ticket: dict) -> ProcessedTicket | DeadLetterEntry:
    """
    Attempt to resolve a single ticket with up to MAX_RETRIES retries.

    Hostile mock errors (500s, timeouts, malformed JSON) bubble up as
    ToolExecutionError from tools.py. We catch all exceptions here.
    """
    from agent import resolve_ticket
    from tools import ToolExecutionError

    ticket_id = ticket.get("ticket_id", "unknown")
    attempts = 0

    for attempt in range(1, MAX_RETRIES + 1):
        attempts = attempt
        backoff = BASE_BACKOFF_SECS * (2 ** (attempt - 1))

        try:
            # Give hostile mocks a fresh random state each attempt
            random.seed(None)

            result = resolve_ticket(ticket)

            return ProcessedTicket(
                ticket_id=ticket_id,
                classification=result["classification"],
                resolution=result["resolution"],
                confidence_score=result["confidence_score"],
                actions=result["actions"],
                final_response=result.get("final_response"),
                tool_call_count=result["tool_call_count"],
                attempts=attempts,
                error=result.get("error"),
            )

        except ToolExecutionError as e:
            # Hostile mock error — retry
            print(f"  [{ticket_id}] attempt {attempt}/{MAX_RETRIES} — "
                  f"ToolExecutionError({e.code}): {e}")
            if attempt < MAX_RETRIES:
                _sleep(backoff)

        except Exception as e:
            # Any other unexpected error — retry
            print(f"  [{ticket_id}] attempt {attempt}/{MAX_RETRIES} — "
                  f"{type(e).__name__}: {e}")
            if attempt < MAX_RETRIES:
                _sleep(backoff)

    # All retries exhausted → dead letter
    return DeadLetterEntry(
        ticket_id=ticket_id,
        raw_ticket=ticket,
        error=f"Exhausted {MAX_RETRIES} retries",
        traceback=traceback.format_exc(),
        attempts=attempts,
        failed_at=datetime.now(timezone.utc).isoformat(),
    )


def _sleep(seconds: float) -> None:
    """Sleep for a given number of seconds. Extracted for testability."""
    import time
    time.sleep(seconds)


# ---------------------------------------------------------------------------
# Concurrency entry point
# ---------------------------------------------------------------------------

def process_all_tickets() -> tuple[list[ProcessedTicket], list[DeadLetterEntry]]:
    """
    Load tickets, dispatch them to ThreadPoolExecutor, collect results.
    Returns (completed, dead_letters) for post-processing.
    """
    with open(TICKETS_PATH, "r", encoding="utf-8") as f:
        tickets = json.load(f)

    total = len(tickets)
    print(f"[BOOT] Loaded {total} tickets from {TICKETS_PATH}")
    print(f"[BOOT] Max workers: {MAX_WORKERS} | Max retries: {MAX_RETRIES}")
    print(f"[BOOT] ENV={os.getenv('ENV', 'local')} — "
          f"{'Ollama (Minimax 2.7)' if os.getenv('ENV', 'local') == 'local' else 'Gemini 2.0'}")
    print()

    completed: list[ProcessedTicket] = []
    dead_letters: list[DeadLetterEntry] = []

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        future_to_ticket = {
            executor.submit(process_single_ticket, ticket): ticket
            for ticket in tickets
        }

        for future in as_completed(future_to_ticket):
            ticket = future_to_ticket[future]
            ticket_id = ticket.get("ticket_id", "unknown")
            try:
                result = future.result()
                if isinstance(result, DeadLetterEntry):
                    dead_letters.append(result)
                    print(f"[DLQ] {ticket_id} — routed to dead letter queue")
                else:
                    completed.append(result)
                    print(f"[DONE] {ticket_id} — {result.resolution} "
                          f"(conf={result.confidence_score:.2f}, "
                          f"calls={result.tool_call_count}, attempts={result.attempts})")
            except Exception as e:
                # Should not reach here — process_single_ticket handles all retries
                print(f"[FATAL] {ticket_id} — unhandled exception: {e}")
                dead_letters.append(DeadLetterEntry(
                    ticket_id=ticket_id,
                    raw_ticket=ticket,
                    error=str(e),
                    traceback=traceback.format_exc(),
                    attempts=MAX_RETRIES,
                    failed_at=datetime.now(timezone.utc).isoformat(),
                ))

    return completed, dead_letters


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main() -> int:
    print("=" * 60)
    print("  ShopWave Autonomous Support Agent — Hackathon Runner")
    print("=" * 60)
    print()

    completed, dead_letters = process_all_tickets()

    print()
    print(f"[SHUTDOWN] All tickets processed")
    print(f"  Completed: {len(completed)}")
    print(f"  Dead letters: {len(dead_letters)}")
    print()

    # Write outputs
    if completed:
        write_audit_log(completed)
    else:
        print("[AUDIT] No completed tickets to log")

    if dead_letters:
        write_dead_letter_queue(dead_letters)
    else:
        print("[DLQ] No dead letters — dead_letter_queue.json not written")

    print()
    if dead_letters:
        print(f"[WARN] {len(dead_letters)} ticket(s) require manual review")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())