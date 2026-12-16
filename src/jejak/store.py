"""Reading trace files back."""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path

from .model import Span, Trace


def load_spans(path: str | Path) -> list[Span]:
    """Reads a JSONL trace file, skipping lines that are cut off or not spans."""
    p = Path(path)
    if not p.exists():
        return []
    spans: list[Span] = []
    with p.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            span = parse_line(line)
            if span is not None:
                spans.append(span)
    return spans


def parse_line(line: str) -> Span | None:
    """One span from one line of a trace file, or None for a blank, cut-off or foreign line."""
    line = line.strip()
    if not line:
        return None
    try:
        data = json.loads(line)
        return Span.from_dict(data) if isinstance(data, dict) else None
    except (ValueError, KeyError, TypeError, AttributeError):
        return None


def build_traces(spans: Iterable[Span]) -> list[Trace]:
    """Groups spans into traces, newest first.

    A trace whose root never finished (the process died mid-run) still shows up: its earliest span
    stands in as the root, and spans whose parent is missing hang off it.
    """
    by_trace: dict[str, dict[str, Span]] = defaultdict(dict)
    for span in spans:
        # A span written twice (e.g. two exporters on one file) counts once; the last copy wins.
        by_trace[span.trace_id][span.span_id] = span

    traces = []
    for trace_id, by_id in by_trace.items():
        group = list(by_id.values())
        roots = [s for s in group if s.parent_id is None]
        root = min(roots or group, key=lambda s: s.start)
        children: dict[str | None, list[Span]] = defaultdict(list)
        parent_of: dict[str, str] = {}
        for s in group:
            if s is root:
                continue
            parent = s.parent_id if s.parent_id in by_id and s.parent_id != s.span_id else root.span_id
            parent_of[s.span_id] = parent
            children[parent].append(s)
        # Spans in a parent loop can't be reached from the root; hang them off it so none go missing.
        reachable = {root.span_id}
        frontier = [root.span_id]
        while frontier:
            for kid in children.get(frontier.pop(), []):
                if kid.span_id not in reachable:
                    reachable.add(kid.span_id)
                    frontier.append(kid.span_id)
        for s in group:
            if s.span_id not in reachable:
                children[parent_of[s.span_id]].remove(s)
                children[root.span_id].append(s)
        traces.append(Trace(trace_id, group, root, dict(children)))
    traces.sort(key=lambda t: t.start, reverse=True)
    return traces


def load_traces(path: str | Path) -> list[Trace]:
    return build_traces(load_spans(path))


def find_trace(traces: list[Trace], key: str) -> Trace | None:
    """Finds by trace id prefix, ``last`` for the newest, or a 1-based index into the newest-first list."""
    if not traces:
        return None
    if key in ("last", "latest"):
        return traces[0]
    if key.isdigit() and len(key) <= 4:
        index = int(key)
        return traces[index - 1] if 1 <= index <= len(traces) else None
    matches = [t for t in traces if t.trace_id.startswith(key)]
    return matches[0] if len(matches) == 1 else None
