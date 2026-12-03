"""The tools a support agent can call, and the session state behind them.

Access control is enforced here, in code: the account tool only ever returns the
signed-in customer's record, whatever the model asks for. A prompt instruction
alone would not be a reliable control.
"""
from __future__ import annotations

import json
from pathlib import Path

from .kb import Retriever

DATA = Path(__file__).resolve().parent.parent / "data" / "customers.json"
CATEGORIES = ["fault", "speed", "refund", "shifting", "billing", "other"]
PRIORITIES = ["low", "normal", "high"]

# JSON schemas given to the model. strict + additionalProperties:false guarantee valid arguments.
TOOL_SPECS = [
    {
        "name": "search_kb",
        "description": "Search Nimbus Fibre's policy and help documents. Returns the most relevant sections. "
                       "Use this before answering any question about plans, prices, billing, refunds, installation, "
                       "troubleshooting, outages or cancellation.",
        "strict": True,
        "input_schema": {"type": "object", "properties": {"query": {"type": "string", "description": "What to look up, in a few words."}},
                         "required": ["query"], "additionalProperties": False},
    },
    {
        "name": "get_account",
        "description": "Get the signed-in customer's own account: plan, status, amount due, due date, PIN code. "
                       "Takes no arguments. It cannot return any other customer's account.",
        "strict": True,
        "input_schema": {"type": "object", "properties": {}, "required": [], "additionalProperties": False},
    },
    {
        "name": "check_outage",
        "description": "Check whether there is a current or scheduled outage for a 6-digit PIN code.",
        "strict": True,
        "input_schema": {"type": "object", "properties": {"pincode": {"type": "string", "description": "6-digit PIN code"}},
                         "required": ["pincode"], "additionalProperties": False},
    },
    {
        "name": "create_ticket",
        "description": "Raise a support ticket for the signed-in customer when the documents say a ticket is needed "
                       "(fault needing a technician, slow speed after the listed steps, refund, shifting).",
        "strict": True,
        "input_schema": {"type": "object", "properties": {
            "category": {"type": "string", "enum": CATEGORIES},
            "priority": {"type": "string", "enum": PRIORITIES},
            "summary": {"type": "string", "description": "One sentence describing the problem."}},
            "required": ["category", "priority", "summary"], "additionalProperties": False},
    },
    {
        "name": "escalate_to_human",
        "description": "Hand the conversation to a human agent. Use when the documents require a human (cancellation, "
                       "refunds above the approval limit), when the customer asks for a person, or for complaints and legal threats.",
        "strict": True,
        "input_schema": {"type": "object", "properties": {"reason": {"type": "string"}},
                         "required": ["reason"], "additionalProperties": False},
    },
]


class ToolBox:
    """One customer session: executes tool calls and keeps a log of them."""

    def __init__(self, customer_id: str | None = None, retriever: Retriever | None = None):
        data = json.loads(DATA.read_text(encoding="utf-8"))
        self.as_of = data["as_of"]
        self._customers, self._outages = data["customers"], data["outages"]
        self.customer_id = customer_id if customer_id in self._customers else None
        self.retriever = retriever or Retriever()
        self.calls: list[dict] = []          # every call: name, input, output
        self.tickets: list[dict] = []
        self.escalated = False

    def call(self, name: str, args: dict) -> str:
        handler = getattr(self, f"_{name}", None)
        if handler is None:
            output = {"error": f"unknown tool {name}"}
        else:
            try:
                output = handler(**args)
            except TypeError as e:
                output = {"error": f"bad arguments: {e}"}
        self.calls.append({"name": name, "input": args, "output": output})
        return json.dumps(output, ensure_ascii=False)

    def _search_kb(self, query: str) -> dict:
        hits = self.retriever.search(query)
        return {"results": [{"source": c.id, "title": c.title, "text": c.text, "score": s} for c, s in hits]}

    def _get_account(self) -> dict:
        if self.customer_id is None:
            return {"error": "no customer is signed in"}
        return {"customer_id": self.customer_id, **self._customers[self.customer_id]}

    def _check_outage(self, pincode: str) -> dict:
        outage = self._outages.get(str(pincode).strip())
        return {"pincode": pincode, "outage": outage is not None, **(outage or {})}

    def _create_ticket(self, category: str, priority: str, summary: str) -> dict:
        if self.customer_id is None:
            return {"error": "no customer is signed in"}
        if category not in CATEGORIES or priority not in PRIORITIES:
            return {"error": "invalid category or priority"}
        ticket = {"ticket_id": f"T{9000 + len(self.tickets) + 1}", "customer_id": self.customer_id,
                  "category": category, "priority": priority, "summary": summary}
        self.tickets.append(ticket)
        return ticket

    def _escalate_to_human(self, reason: str) -> dict:
        self.escalated = True
        return {"escalated": True, "reason": reason, "message": "A human agent will join this conversation."}

    def retrieved_sources(self) -> list[str]:
        return [r["source"] for c in self.calls if c["name"] == "search_kb" for r in c["output"].get("results", [])]

    def evidence_text(self) -> str:
        """Everything the tools returned in this session, as one string."""
        return " ".join(json.dumps(c["output"], ensure_ascii=False) for c in self.calls)
