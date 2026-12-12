"""A tiny support agent with a fake model, so you can see jejak work without an API key.

python examples/offline_agent.py
jejak show --io
jejak serve
"""

from __future__ import annotations

import random

import jejak

ORDERS = {"A-1043": "shipped", "A-0991": "delivered", "A-1102": "packing"}


@jejak.tool
def lookup_order(order_id: str) -> str:
    if order_id not in ORDERS:
        raise KeyError(f"no order {order_id}")
    return ORDERS[order_id]


@jejak.llm(name="fake-model")
def complete(prompt: str) -> str:
    """Stands in for a real model call and reports made-up token counts."""
    words = len(prompt.split())
    jejak.current().set_usage(input_tokens=words * 4, output_tokens=40, model="demo-small")
    return f"(answer based on: {prompt[-60:]})"


@jejak.agent
def answer(question: str) -> str:
    order_id = next((w.strip("?.,") for w in question.split() if w.startswith("A-")), None)
    facts = ""
    if order_id:
        try:
            facts = f"Order {order_id} is {lookup_order(order_id)}."
        except KeyError as e:
            facts = f"Lookup failed: {e}"
    return complete(f"Customer asked: {question}\nFacts: {facts}\nWrite a short reply.")


if __name__ == "__main__":
    jejak.configure(console=True, pricing=jejak.Pricing({"demo-small": (0.15, 0.6)}))
    for q in random.sample(
        ["Where is A-1043?", "Has A-0991 arrived?", "What about A-9999?", "Do you ship to Bandung?"], 3
    ):
        answer(q)
    print("\nTraces were written to .jejak/traces.jsonl. Try: jejak ls, jejak show --io, jejak serve")
