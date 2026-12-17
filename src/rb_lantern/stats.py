"""Aggregates across many traces: what models cost, which tools are slow or failing."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from .model import Trace


def percentile(values: list[float], pct: float) -> float:
    """Nearest-rank percentile; 0 for no values."""
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(1, min(len(ordered), math.ceil(pct / 100 * len(ordered))))
    return ordered[rank - 1]


@dataclass
class ModelStats:
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost: float | None = None
    durations: list[float] = field(default_factory=list)


@dataclass
class ToolStats:
    calls: int = 0
    errors: int = 0
    durations: list[float] = field(default_factory=list)


@dataclass
class Stats:
    traces: int = 0
    failed_traces: int = 0
    total_cost: float | None = None
    models: dict[str, ModelStats] = field(default_factory=dict)
    tools: dict[str, ToolStats] = field(default_factory=dict)
    trace_durations: list[float] = field(default_factory=list)


def compute(traces: list[Trace]) -> Stats:
    stats = Stats()
    for trace in traces:
        stats.traces += 1
        stats.trace_durations.append(trace.duration)
        if not trace.ok:
            stats.failed_traces += 1
        for span in trace.spans:
            if span.kind == "llm":
                m = stats.models.setdefault(span.model or "(unknown)", ModelStats())
                m.calls += 1
                m.durations.append(span.duration)
                if span.usage:
                    m.input_tokens += span.usage.input_tokens
                    m.output_tokens += span.usage.output_tokens
                if span.cost is not None:
                    m.cost = (m.cost or 0.0) + span.cost
            elif span.kind == "tool":
                t = stats.tools.setdefault(span.name, ToolStats())
                t.calls += 1
                t.durations.append(span.duration)
                if span.status == "error":
                    t.errors += 1
            if span.cost is not None:
                stats.total_cost = (stats.total_cost or 0.0) + span.cost
    return stats


def render(stats: Stats) -> str:
    from .render import fmt_cost, fmt_duration

    if stats.traces == 0:
        return "No traces yet."
    lines = [
        f"{stats.traces} traces, {stats.failed_traces} with errors"
        + (f", {fmt_cost(stats.total_cost)} total" if stats.total_cost is not None else ""),
        f"run time  p50 {fmt_duration(percentile(stats.trace_durations, 50))}"
        f"  p95 {fmt_duration(percentile(stats.trace_durations, 95))}",
    ]
    if stats.models:
        lines += ["", "models"]
        rows: list[tuple[str, ...]] = [("", "calls", "in tok", "out tok", "cost", "p50", "p95")]
        for name, m in sorted(stats.models.items(), key=lambda kv: -(kv[1].cost or 0) - kv[1].calls * 1e-9):
            rows.append(
                (
                    name,
                    str(m.calls),
                    f"{m.input_tokens:,}",
                    f"{m.output_tokens:,}",
                    fmt_cost(m.cost) or "–",
                    fmt_duration(percentile(m.durations, 50)),
                    fmt_duration(percentile(m.durations, 95)),
                )
            )
        lines += _table(rows)
    if stats.tools:
        lines += ["", "tools"]
        rows = [("", "calls", "errors", "p50", "p95")]
        for name, t in sorted(stats.tools.items(), key=lambda kv: (-kv[1].errors, -kv[1].calls)):
            rows.append(
                (
                    name,
                    str(t.calls),
                    f"{t.errors} ({t.errors / t.calls:.0%})" if t.errors else "0",
                    fmt_duration(percentile(t.durations, 50)),
                    fmt_duration(percentile(t.durations, 95)),
                )
            )
        lines += _table(rows)
    return "\n".join(lines)


def _table(rows: list[tuple[str, ...]]) -> list[str]:
    widths = [max(len(r[c]) for r in rows) for c in range(len(rows[0]))]
    out = []
    for row in rows:
        cells = [row[0].ljust(widths[0])] + [cell.rjust(widths[c]) for c, cell in enumerate(row) if c > 0]
        out.append("  " + "  ".join(cells).rstrip())
    return out
