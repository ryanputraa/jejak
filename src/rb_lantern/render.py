"""Plain-text views of traces for the terminal."""

from __future__ import annotations

import json
import time
from typing import Any

from .model import Span, Trace

KIND_LABEL = {"agent": "agent", "llm": "llm", "tool": "tool", "retrieval": "retrieval", "chain": "chain"}


def fmt_duration(seconds: float) -> str:
    if seconds < 1:
        return f"{seconds * 1000:.0f}ms"
    if seconds < 60:
        return f"{seconds:.2f}s"
    minutes, secs = divmod(int(seconds), 60)
    return f"{minutes}m{secs:02d}s"


def fmt_cost(cost: float | None) -> str:
    if cost is None:
        return ""
    if cost == 0:
        return "$0"
    if cost < 0.0001:
        return "<$0.0001"
    if cost < 0.01:
        return f"${cost:.4f}"
    return f"${cost:.2f}"


def fmt_tokens(n: int) -> str:
    return f"{n:,} tok"


def _flat(text: str) -> str:
    return " ".join(text.split())


def _one_line(value: Any, width: int) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
    text = " ".join(text.split())
    return text if len(text) <= width else text[: width - 1] + "…"


def span_line(span: Span) -> str:
    mark = "✗" if span.status == "error" else "✓"
    parts = [f"{mark} {_flat(span.name)}"]
    label = KIND_LABEL.get(span.kind)
    if label:
        parts.append(label + (f" {span.model}" if span.model else ""))
    parts.append(fmt_duration(span.duration))
    if span.usage:
        parts.append(f"in {span.usage.input_tokens:,} / out {span.usage.output_tokens:,}")
    if span.cost is not None:
        parts.append(fmt_cost(span.cost))
    if span.error:
        message = " ".join(str(span.error.get("message", "")).split())
        parts.append(f"{span.error.get('type', 'Error')}: {message}")
    return "  ".join(parts)


def render_trace(trace: Trace, show_io: bool = False, width: int = 100) -> str:
    """The trace as a tree, one span per line, with totals on the first line."""
    usage = trace.usage
    header = [
        f"trace {trace.trace_id[:12]}",
        time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(trace.start)),
        fmt_duration(trace.duration),
        f"{len(trace.spans)} spans",
    ]
    if usage.total:
        header.append(fmt_tokens(usage.total))
    if trace.cost is not None:
        header.append(fmt_cost(trace.cost))
    lines = ["  ".join(header)]

    # Each stack entry carries the tree prefix its children continue: "│  " under a span with siblings
    # still to come, blank under a last child.
    stack: list[tuple[Span, str, str]] = [(trace.root, "", "")]
    while stack:
        span, branch, pad = stack.pop()
        lines.append(branch + span_line(span))
        if show_io:
            if span.input is not None:
                lines.append(pad + "in:  " + _one_line(span.input, width - len(pad)))
            if span.output is not None:
                lines.append(pad + "out: " + _one_line(span.output, width - len(pad)))
        kids = sorted(trace.children.get(span.span_id, []), key=lambda s: s.start)
        for index in range(len(kids) - 1, -1, -1):
            last = index == len(kids) - 1
            stack.append((kids[index], pad + ("└─ " if last else "├─ "), pad + ("   " if last else "│  ")))
    return "\n".join(lines)


def render_list(traces: list[Trace]) -> str:
    if not traces:
        return "No traces yet."
    rows = [("#", "when", "name", "time", "llm", "tools", "tokens", "cost", "")]
    for i, t in enumerate(traces, start=1):
        s = t.summary()
        rows.append(
            (
                str(i),
                time.strftime("%m-%d %H:%M:%S", time.localtime(t.start)),
                _flat(s["name"]),
                fmt_duration(t.duration),
                str(s["llm_calls"]),
                str(s["tool_calls"]),
                f"{s['input_tokens'] + s['output_tokens']:,}",
                fmt_cost(s["cost"]),
                "✗ " + (s["error"] or {}).get("type", "error") if not t.ok else "",
            )
        )
    widths = [max(len(r[c]) for r in rows) for c in range(len(rows[0]))]
    return "\n".join("  ".join(cell.ljust(widths[c]) for c, cell in enumerate(row)).rstrip() for row in rows)
