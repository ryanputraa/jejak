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
    with p.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                spans.append(Span.from_dict(json.loads(line)))
            except (ValueError, KeyError, TypeError):
                continue
    return spans


def build_traces(spans: Iterable[Span]) -> list[Trace]:
    """Groups spans into traces, newest first.

    A trace whose root never finished (the process died mid-run) still shows up: its earliest span
    stands in as the root, and spans whose parent is missing hang off it.
    """
    by_trace: dict[str, list[Span]] = defaultdict(list)
    for span in spans:
        by_trace[span.trace_id].append(span)

    traces = []
    for trace_id, group in by_trace.items():
        ids = {s.span_id for s in group}
        roots = [s for s in group if s.parent_id is None]
        root = min(roots or group, key=lambda s: s.start)
        children: dict[str | None, list[Span]] = defaultdict(list)
        for s in group:
            if s is root:
                continue
            parent = s.parent_id if s.parent_id in ids else root.span_id
            children[parent].append(s)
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
