"""Writes made-up agent runs so you can try the viewer before wiring up your own code."""

from __future__ import annotations

import random
import time
from pathlib import Path

from .exporters import JsonlExporter
from .pricing import Pricing
from .tracer import Tracer

QUESTIONS = [
    ("Where is order A-1043?", "lookup_order"),
    ("Can I get a refund for A-0991?", "refund"),
    ("Do you ship to Bandung?", "shipping_zones"),
    ("Change my address on A-1102", "update_order"),
    ("Which plan includes API access?", "search_docs"),
]

PRICES = Pricing({"demo-large": (2.5, 10.0), "demo-small": (0.15, 0.6)})


class _Clock:
    def __init__(self, start: float) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def write_demo(path: str | Path, runs: int = 20, seed: int = 7, start: float | None = None) -> int:
    """Appends ``runs`` fake support-agent traces to ``path`` and returns how many spans it wrote.

    Runs are spread over the hours before ``start`` (default: now), so ``stats --since`` has something to cut.
    """
    rng = random.Random(seed)
    clock = _Clock((time.time() if start is None else start) - runs * 480)
    exporter = JsonlExporter(path)
    tracer = Tracer([exporter], pricing=PRICES, clock=clock)
    spans = 0

    def llm(name: str, model: str, prompt: str, reply: str, tin: int, tout: int, seconds: float) -> None:
        nonlocal spans
        with tracer.span(name, "llm", model=model, input=[{"role": "user", "content": prompt}]) as s:
            clock.advance(seconds)
            s.set_usage(tin, tout)
            s.set_output(reply)
        spans += 1

    for run in range(runs):
        question, tool = QUESTIONS[run % len(QUESTIONS)]
        clock.advance(rng.uniform(60, 900))
        with tracer.trace("support-agent", input={"question": question}) as root:
            spans += 1
            llm(
                "plan",
                "demo-small",
                question,
                f"call {tool}",
                rng.randint(300, 600),
                rng.randint(20, 60),
                rng.uniform(0.3, 0.9),
            )
            with tracer.span("retrieve-context", "retrieval", input={"query": question}) as r:
                clock.advance(rng.uniform(0.05, 0.25))
                r.set_output([{"doc": "faq.md", "score": round(rng.uniform(0.6, 0.95), 2)}])
            spans += 1
            failed = run % 7 == 3
            try:
                with tracer.span(tool, "tool", input={"question": question}) as t:
                    if failed:
                        clock.advance(2.0)
                        raise TimeoutError(f"{tool} did not answer within 2s")
                    clock.advance(rng.uniform(0.05, 1.8) if tool != "search_docs" else rng.uniform(0.4, 2.5))
                    t.set_output({"ok": True})
            except TimeoutError:
                pass
            finally:
                spans += 1
            if failed:
                llm(
                    "apologize",
                    "demo-small",
                    "tool failed",
                    "Sorry, I can't reach the order system right now.",
                    rng.randint(500, 800),
                    rng.randint(30, 80),
                    rng.uniform(0.3, 0.8),
                )
                root.record_error("tool failed: " + tool)
            else:
                llm(
                    "answer",
                    "demo-large",
                    question,
                    "Here's what I found…",
                    rng.randint(1200, 2600),
                    rng.randint(80, 300),
                    rng.uniform(0.8, 3.5),
                )
            root.set_output("done")
    return spans
