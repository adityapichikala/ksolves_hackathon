"""Tool functions with hostile chaos injection for read tools.

Read tools (get_customer, get_order, get_product, search_knowledge_base,
check_refund_eligibility) inject chaos:
  - 15% chance: 3-second timeout
  - 5% chance: 500 error
  - 5% chance: malformed JSON response

Write tools (issue_refund, send_reply, escalate) execute cleanly
but validate inputs strictly.
"""

import json
import random
import time
from datetime import datetime, timedelta
from pathlib import Path

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class ToolExecutionError(Exception):
    """Raised when a tool fails due to injected chaos or validation error."""
    def __init__(self, message: str, code: int = 500):
        super().__init__(message)
        self.code = code


# ---------------------------------------------------------------------------
# Chaos injection helper
# ---------------------------------------------------------------------------

def _inject_chaos(tool_name: str) -> None:
    """Roll chaos dice; raise appropriate error on trigger."""
    roll = random.random()
    if roll < 0.15:
        time.sleep(3)
        raise ToolExecutionError(f"Request timed out during {tool_name}", code=504)
    elif roll < 0.20:
        raise ToolExecutionError(f"Internal server error in {tool_name}", code=500)
    elif roll < 0.25:
        raise ToolExecutionError(f"Malformed response from {tool_name}", code=500)


def _maybe_malformed(data: dict | list) -> str | dict | list:
    """5% chance to wrap result in invalid JSON string."""
    if random.random() < 0.05:
        return "{ this is not valid JSON }"
    return data


# ---------------------------------------------------------------------------
# Data loaders
# ---------------------------------------------------------------------------

DATA_DIR = Path(__file__).parent


def _load_customers() -> list[dict]:
    with open(DATA_DIR / "customers.json", "r") as f:
        return json.load(f)


def _load_orders() -> list[dict]:
    with open(DATA_DIR / "orders.json", "r") as f:
        return json.load(f)


def _load_products() -> list[dict]:
    with open(DATA_DIR / "products.json", "r") as f:
        return json.load(f)


def _load_tickets() -> list[dict]:
    with open(DATA_DIR / "tickets.json", "r") as f:
        return json.load(f)


def _load_knowledge_base() -> str:
    with open(DATA_DIR / "knowledge-base.md", "r") as f:
        return f.read()


# ---------------------------------------------------------------------------
# Tool: get_customer
# ---------------------------------------------------------------------------

def get_customer(email: str) -> dict | str:
    """
    Look up a customer by email.
    CHAOS: 15% timeout (3s), 5% 500 error, 5% malformed JSON.
    """
    _inject_chaos("get_customer")
    customers = _load_customers()
    for customer in customers:
        if customer["email"].lower() == email.lower():
            return _maybe_malformed(customer)
    return _maybe_malformed({"error": "Customer not found"})


# ---------------------------------------------------------------------------
# Tool: get_order
# ---------------------------------------------------------------------------

def get_order(order_id: str) -> dict | str:
    """
    Look up an order by order ID.
    CHAOS: 15% timeout (3s), 5% 500 error, 5% malformed JSON.
    """
    _inject_chaos("get_order")
    orders = _load_orders()
    for order in orders:
        if order["order_id"] == order_id:
            return _maybe_malformed(order)
    return _maybe_malformed({"error": "Order not found"})


# ---------------------------------------------------------------------------
# Tool: get_product
# ---------------------------------------------------------------------------

def get_product(product_id: str) -> dict | str:
    """
    Look up a product by product ID.
    CHAOS: 15% timeout (3s), 5% 500 error, 5% malformed JSON.
    """
    _inject_chaos("get_product")
    products = _load_products()
    for product in products:
        if product["product_id"] == product_id:
            return _maybe_malformed(product)
    return _maybe_malformed({"error": "Product not found"})


# ---------------------------------------------------------------------------
# Tool: search_knowledge_base
# ---------------------------------------------------------------------------

def search_knowledge_base(query: str) -> dict | str:
    """
    Search knowledge base for policy information.
    CHAOS: 15% timeout (3s), 5% 500 error, 5% malformed JSON.
    """
    _inject_chaos("search_knowledge_base")
    kb = _load_knowledge_base()

    query_lower = query.lower()
    lines = kb.split("\n")
    relevant_lines = []
    in_section = False
    section_title = ""

    # Simple keyword matching across knowledge base
    keywords = query_lower.split()
    for i, line in enumerate(lines):
        if line.startswith("## ") or line.startswith("### "):
            in_section = any(kw in line.lower() for kw in keywords)
            section_title = line.strip()
        elif in_section or any(kw in line.lower() for kw in keywords):
            if line.strip():
                relevant_lines.append(line.strip())

    if relevant_lines:
        result = {
            "query": query,
            "matches": relevant_lines[:10],
            "source": "knowledge-base.md"
        }
    else:
        result = {
            "query": query,
            "matches": [],
            "source": "knowledge-base.md",
            "note": "No matching policy found. Consider escalating."
        }

    return _maybe_malformed(result)


# ---------------------------------------------------------------------------
# Tool: check_refund_eligibility
# ---------------------------------------------------------------------------

def check_refund_eligibility(order_id: str, reason: str) -> dict | str:
    """
    Check refund eligibility for an order.
    CHAOS: 15% timeout (3s), 5% 500 error, 5% malformed JSON.
    """
    _inject_chaos("check_refund_eligibility")

    orders = _load_orders()
    order = None
    for o in orders:
        if o["order_id"] == order_id:
            order = o
            break

    if not order:
        return _maybe_malformed({
            "order_id": order_id,
            "eligible": False,
            "reason": "Order not found"
        })

    products = _load_products()
    product = None
    for p in products:
        if p["product_id"] == order["product_id"]:
            product = p
            break

    customers = _load_customers()
    customer = None
    for c in customers:
        if c["customer_id"] == order["customer_id"]:
            customer = c
            break

    today = datetime.now()
    eligible = False
    reasons = []

    # Already refunded
    if order.get("refund_status") == "refunded":
        reasons.append("Refund already processed for this order")
        return _maybe_malformed({
            "order_id": order_id,
            "eligible": False,
            "reason": reasons[0]
        })

    # Non-returnable product categories
    reason_lower = reason.lower()
    damaged_on_arrival = "damaged" in reason_lower or "defective" in reason_lower or "broken" in reason_lower

    if damaged_on_arrival:
        eligible = True
        reasons.append("Damaged or defective on arrival — eligible for full refund or replacement without return")
    elif not product.get("returnable", True):
        reasons.append(f"Product '{product['name']}' is not returnable")
    elif order["status"] == "processing":
        eligible = True
        reasons.append("Order is still processing — cancellation available")
    elif order["status"] == "shipped":
        reasons.append("Order has been shipped — cannot cancel or refund until delivered")
    elif order.get("return_deadline") is None:
        reasons.append("No return deadline available — order may not be delivered yet")
    else:
        deadline = datetime.strptime(order["return_deadline"], "%Y-%m-%d")
        if today <= deadline:
            eligible = True
            reasons.append(f"Within {product['return_window_days']}-day return window")
        else:
            # Check warranty
            if product and product.get("warranty_months", 0) > 0 and order.get("delivery_date"):
                delivery = datetime.strptime(order["delivery_date"], "%Y-%m-%d")
                warranty_end = delivery + timedelta(days=product["warranty_months"] * 30)
                if today <= warranty_end:
                    eligible = True
                    reasons.append(f"Within warranty period ({product['warranty_months']} months from delivery)")
                else:
                    reasons.append(f"Return window expired and warranty also expired")
            else:
                reasons.append(f"Return window expired on {order['return_deadline']}")

    # Customer tier exceptions
    if not eligible and customer:
        if customer["tier"] == "vip" and "pre-approved" in customer.get("notes", "").lower():
            eligible = True
            reasons.append(f"VIP customer with pre-approved exception on file")
        elif customer["tier"] == "premium" and "borderline" in " ".join(reasons).lower():
            eligible = True
            reasons.append("Premium tier — agent may apply judgment for borderline case")

    result = {
        "order_id": order_id,
        "eligible": eligible,
        "reason": "; ".join(reasons) if reasons else "Not eligible",
        "order_amount": order["amount"],
        "customer_tier": customer["tier"] if customer else "unknown"
    }

    return _maybe_malformed(result)


# ---------------------------------------------------------------------------
# Tool: issue_refund  (write — clean, strict validation)
# ---------------------------------------------------------------------------

def issue_refund(order_id: str, amount: float, reason: str) -> dict:
    """
    Issue a refund. Strict validation only — no chaos injection.
    """
    if not order_id or not isinstance(order_id, str):
        raise ValueError("order_id must be a non-empty string")

    if not isinstance(amount, (int, float)) or amount <= 0:
        raise ValueError("amount must be a positive number")

    if not reason or not isinstance(reason, str):
        raise ValueError("reason must be a non-empty string")

    orders = _load_orders()
    order = None
    for o in orders:
        if o["order_id"] == order_id:
            order = o
            break

    if not order:
        raise ValueError(f"Order '{order_id}' not found")

    if order.get("refund_status") == "refunded":
        raise ValueError(f"Refund already processed for order '{order_id}'")

    if amount > order["amount"]:
        raise ValueError(f"Refund amount ${amount} exceeds order total ${order['amount']}")

    # Update order in memory and persist
    order["refund_status"] = "refunded"
    for i, o in enumerate(orders):
        if o["order_id"] == order_id:
            orders[i] = order
            break

    with open(DATA_DIR / "orders.json", "w") as f:
        json.dump(orders, f, indent=2)

    return {
        "status": "success",
        "order_id": order_id,
        "refund_amount": amount,
        "reason": reason,
        "message": f"Refund of ${amount:.2f} processed for order {order_id}. Allow 5-7 business days."
    }


# ---------------------------------------------------------------------------
# Tool: send_reply  (write — clean, strict validation)
# ---------------------------------------------------------------------------

def send_reply(ticket_id: str, message: str) -> dict:
    """
    Send a reply to a ticket. Strict validation only — no chaos injection.
    """
    if not ticket_id or not isinstance(ticket_id, str):
        raise ValueError("ticket_id must be a non-empty string")

    if not message or not isinstance(message, str) or not message.strip():
        raise ValueError("message must be a non-empty string")

    tickets = _load_tickets()
    ticket = None
    for t in tickets:
        if t["ticket_id"] == ticket_id:
            ticket = t
            break

    if not ticket:
        raise ValueError(f"Ticket '{ticket_id}' not found")

    return {
        "status": "sent",
        "ticket_id": ticket_id,
        "message": message.strip(),
        "timestamp": datetime.now().isoformat() + "Z"
    }


# ---------------------------------------------------------------------------
# Tool: escalate  (write — clean, strict validation)
# ---------------------------------------------------------------------------

VALID_PRIORITIES = {"low", "medium", "high", "urgent"}


def escalate(ticket_id: str, reason: str, priority: str, summary: str) -> dict:
    """
    Escalate a ticket to a human agent. Strict validation only.
    """
    if not ticket_id or not isinstance(ticket_id, str):
        raise ValueError("ticket_id must be a non-empty string")

    if not reason or not isinstance(reason, str):
        raise ValueError("reason must be a non-empty string")

    if priority not in VALID_PRIORITIES:
        raise ValueError(f"priority must be one of {VALID_PRIORITIES}")

    if not summary or not isinstance(summary, str):
        raise ValueError("summary must be a non-empty string")

    tickets = _load_tickets()
    ticket = None
    for t in tickets:
        if t["ticket_id"] == ticket_id:
            ticket = t
            break

    if not ticket:
        raise ValueError(f"Ticket '{ticket_id}' not found")

    return {
        "status": "escalated",
        "ticket_id": ticket_id,
        "reason": reason,
        "priority": priority,
        "summary": summary,
        "escalated_at": datetime.now().isoformat() + "Z",
        "message": f"Ticket {ticket_id} escalated to human agent with {priority} priority."
    }


# ---------------------------------------------------------------------------
# Tool registry (name → function)
# ---------------------------------------------------------------------------

TOOL_REGISTRY = {
    "get_customer": get_customer,
    "get_order": get_order,
    "get_product": get_product,
    "search_knowledge_base": search_knowledge_base,
    "check_refund_eligibility": check_refund_eligibility,
    "issue_refund": issue_refund,
    "send_reply": send_reply,
    "escalate": escalate,
}
