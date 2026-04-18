"""Shared OpenAI-compatible tool schemas for both Ollama and Gemini."""

TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "get_customer",
            "description": "Look up a customer by their registered email address. Returns customer details including tier, membership duration, order history, and any special notes.",
            "parameters": {
                "type": "object",
                "properties": {
                    "email": {
                        "type": "string",
                        "description": "The customer's registered email address"
                    }
                },
                "required": ["email"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_order",
            "description": "Look up an order by its order ID. Returns order details including product, amount, status, delivery date, return deadline, and refund status.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {
                        "type": "string",
                        "description": "The order ID (e.g., ORD-1001)"
                    }
                },
                "required": ["order_id"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_product",
            "description": "Look up a product by its product ID. Returns product details including name, category, price, warranty period, return window, and return eligibility.",
            "parameters": {
                "type": "object",
                "properties": {
                    "product_id": {
                        "type": "string",
                        "description": "The product ID (e.g., P001)"
                    }
                },
                "required": ["product_id"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "search_knowledge_base",
            "description": "Search the internal knowledge base for policy information. Use for questions about return windows, warranty coverage, refund policies, customer tier benefits, and escalation guidelines.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The search query to find relevant policy information"
                    }
                },
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "check_refund_eligibility",
            "description": "Check whether a refund can be issued for a given order. Evaluates order status, return window, product returnability, prior refund history, customer tier, and any special circumstances. Returns eligibility status with reasons.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {
                        "type": "string",
                        "description": "The order ID to check refund eligibility for"
                    },
                    "reason": {
                        "type": "string",
                        "description": "The reason for the refund request (e.g., 'defective', 'wrong_item', 'changed_mind')"
                    }
                },
                "required": ["order_id", "reason"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "issue_refund",
            "description": "Issue a refund for an eligible order. The refund goes to the original payment method. WARNING: This action cannot be undone.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {
                        "type": "string",
                        "description": "The order ID to issue a refund for"
                    },
                    "amount": {
                        "type": "number",
                        "description": "The refund amount (must not exceed the order total)"
                    },
                    "reason": {
                        "type": "string",
                        "description": "The reason for the refund"
                    }
                },
                "required": ["order_id", "amount", "reason"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "send_reply",
            "description": "Send a reply to a customer regarding their support ticket. The message will be added to the ticket thread.",
            "parameters": {
                "type": "object",
                "properties": {
                    "ticket_id": {
                        "type": "string",
                        "description": "The ticket ID to reply to"
                    },
                    "message": {
                        "type": "string",
                        "description": "The reply message to send to the customer"
                    }
                },
                "required": ["ticket_id", "message"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "escalate",
            "description": "Escalate a ticket to a human agent when the case requires supervisor judgment, exceeds policy limits, involves fraud indicators, or has low agent confidence. Include a clear summary and recommended resolution.",
            "parameters": {
                "type": "object",
                "properties": {
                    "ticket_id": {
                        "type": "string",
                        "description": "The ticket ID to escalate"
                    },
                    "reason": {
                        "type": "string",
                        "description": "The reason for escalation"
                    },
                    "priority": {
                        "type": "string",
                        "enum": ["low", "medium", "high", "urgent"],
                        "description": "Escalation priority level"
                    },
                    "summary": {
                        "type": "string",
                        "description": "A concise summary of the issue for the human agent"
                    }
                },
                "required": ["ticket_id", "reason", "priority", "summary"]
            }
        }
    }
]
