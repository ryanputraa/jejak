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
    if cost < 0.01:
        return f"${cost:.4f}"
    return f"${cost:.2f}"


def fmt_tokens(n: int) -> str:
    return f"{n:,} tok"


def _one_line(value: Any, width: int) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
    text = " ".join(text.split())
    return text if len(text) <= width else text[: width - 1] + "…"


def span_line(span: Span) -> str:
    mark = "✗" if span.status == "error" else "✓"
    parts = [f"{mark} {span.name}"]
    label = KIND_LABEL.get(span.kind)
    if label:
        parts.append(label + (f" {span.model}" if span.model else ""))
    parts.append(fmt_duration(span.duration))
    if span.usage:
        parts.append(f"in {span.usage.input_tokens:,} / out {span.usage.output_tokens:,}")
    if span.cost is not None:
        parts.append(fmt_cost(span.cost))
    if span.error:
        parts.append(f"{span.error.get('type', 'Error')}: {span.error.get('message', '')}")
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

    # Track, per depth, whether that ancestor still has siblings below it.
    open_levels: list[bool] = []
    entries = list(trace.walk())
    for index, (span, depth) in enumerate(entries):
        is_last = True
        for _, later_depth in entries[index + 1 :]:
            if later_depth < depth:
                break
            if later_depth == depth:
                is_last = False
                break
        if depth == 0:
            prefix = ""
            open_levels = []
        else:
            del open_levels[depth - 1 :]
            prefix = "".join("│  " if still_open else "   " for still_open in open_levels)
            prefix += "└─ " if is_last else "├─ "
            open_levels.append(not is_last)
        lines.append(prefix + span_line(span))
        if show_io:
            pad = "".join("│  " if o else "   " for o in open_levels)
            if span.input is not None:
                lines.append(pad + "in:  " + _one_line(span.input, width - len(pad)))
            if span.output is not None:
                lines.append(pad + "out: " + _one_line(span.output, width - len(pad)))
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
                s["name"],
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
