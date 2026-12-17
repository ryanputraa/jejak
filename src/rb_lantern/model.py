"""The data Lantern records: spans, and traces built from them."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

KINDS = ("agent", "llm", "tool", "retrieval", "chain", "custom")


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def total(self) -> int:
        return self.input_tokens + self.output_tokens

    def to_dict(self) -> dict[str, int]:
        return {"input_tokens": self.input_tokens, "output_tokens": self.output_tokens}


@dataclass
class Span:
    """One step of an agent run: an LLM call, a tool call, or any block you wrap."""

    trace_id: str
    span_id: str
    parent_id: str | None
    name: str
    kind: str = "custom"
    start: float = 0.0
    end: float | None = None
    status: str = "ok"
    error: dict[str, str] | None = None
    attributes: dict[str, Any] = field(default_factory=dict)
    input: Any = None
    output: Any = None
    model: str | None = None
    usage: Usage | None = None
    cost: float | None = None

    @property
    def duration(self) -> float:
        """Seconds; 0 while the span is still open."""
        return 0.0 if self.end is None else max(0.0, self.end - self.start)

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "trace_id": self.trace_id,
            "span_id": self.span_id,
            "parent_id": self.parent_id,
            "name": self.name,
            "kind": self.kind,
            "start": self.start,
            "end": self.end,
            "status": self.status,
        }
        if self.error:
            data["error"] = self.error
        if self.attributes:
            data["attributes"] = self.attributes
        if self.input is not None:
            data["input"] = self.input
        if self.output is not None:
            data["output"] = self.output
        if self.model:
            data["model"] = self.model
        if self.usage:
            data["usage"] = self.usage.to_dict()
        if self.cost is not None:
            data["cost"] = self.cost
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Span:
        """Reads a span back from :meth:`to_dict` output, tolerating fields of the wrong shape."""
        usage = data.get("usage")
        error = data.get("error")
        if error is not None and not isinstance(error, dict):
            error = {"type": "Error", "message": str(error)}
        attributes = data.get("attributes")
        cost = data.get("cost")
        return cls(
            trace_id=str(data["trace_id"]),
            span_id=str(data["span_id"]),
            parent_id=None if data.get("parent_id") is None else str(data["parent_id"]),
            name=str(data.get("name", "?")),
            kind=str(data.get("kind", "custom")),
            start=float(data.get("start", 0.0)),
            end=None if data.get("end") is None else float(data["end"]),
            status=str(data.get("status", "ok")),
            error=error,
            attributes=attributes if isinstance(attributes, dict) else {},
            input=data.get("input"),
            output=data.get("output"),
            model=None if data.get("model") is None else str(data["model"]),
            usage=(
                Usage(int(usage.get("input_tokens") or 0), int(usage.get("output_tokens") or 0))
                if isinstance(usage, dict)
                else None
            ),
            cost=float(cost) if isinstance(cost, int | float) and not isinstance(cost, bool) else None,
        )


@dataclass
class Trace:
    """All spans that share a trace id, arranged as a tree under the root."""

    trace_id: str
    spans: list[Span]
    root: Span
    children: dict[str | None, list[Span]]

    @property
    def start(self) -> float:
        return min(s.start for s in self.spans)

    @property
    def end(self) -> float:
        return max((s.end if s.end is not None else s.start) for s in self.spans)

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    @property
    def ok(self) -> bool:
        return all(s.status == "ok" for s in self.spans)

    @property
    def errors(self) -> list[Span]:
        return [s for s in self.spans if s.status == "error"]

    @property
    def usage(self) -> Usage:
        total = Usage()
        for s in self.spans:
            if s.usage:
                total.input_tokens += s.usage.input_tokens
                total.output_tokens += s.usage.output_tokens
        return total

    @property
    def cost(self) -> float | None:
        costs = [s.cost for s in self.spans if s.cost is not None]
        return sum(costs) if costs else None

    def count(self, kind: str) -> int:
        return sum(1 for s in self.spans if s.kind == kind)

    def walk(self) -> Iterator[tuple[Span, int]]:
        """Yields (span, depth) in tree order, children sorted by start time."""
        stack: list[tuple[Span, int]] = [(self.root, 0)]
        while stack:
            span, depth = stack.pop()
            yield span, depth
            kids = sorted(self.children.get(span.span_id, []), key=lambda s: s.start)
            for kid in reversed(kids):
                stack.append((kid, depth + 1))

    def summary(self) -> dict[str, Any]:
        usage = self.usage
        return {
            "trace_id": self.trace_id,
            "name": self.root.name,
            "kind": self.root.kind,
            "start": self.start,
            "duration": self.duration,
            "ok": self.ok,
            "spans": len(self.spans),
            "llm_calls": self.count("llm"),
            "tool_calls": self.count("tool"),
            "input_tokens": usage.input_tokens,
            "output_tokens": usage.output_tokens,
            "cost": self.cost,
            "error": self.errors[0].error if self.errors else None,
        }
