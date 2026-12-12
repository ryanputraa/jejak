"""Where finished spans go."""

from __future__ import annotations

import json
import sys
import threading
from collections import defaultdict
from pathlib import Path
from typing import Protocol, TextIO

from .model import Span


class Exporter(Protocol):
    def export(self, span: Span) -> None: ...


class JsonlExporter:
    """Appends one JSON line per span. Safe to share between threads; each line is written whole."""

    def __init__(self, path: str | Path = ".jejak/traces.jsonl") -> None:
        self.path = Path(path)
        self._lock = threading.Lock()

    def export(self, span: Span) -> None:
        line = json.dumps(span.to_dict(), ensure_ascii=False, default=str)
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(line + "\n")


class MemoryExporter:
    """Keeps spans in a list; handy in tests and notebooks."""

    def __init__(self) -> None:
        self.spans: list[Span] = []
        self._lock = threading.Lock()

    def export(self, span: Span) -> None:
        with self._lock:
            self.spans.append(span)

    def clear(self) -> None:
        with self._lock:
            self.spans.clear()


class ConsoleExporter:
    """Prints each trace as a tree once its root span ends."""

    def __init__(self, stream: TextIO | None = None, show_io: bool = False) -> None:
        self.stream = stream
        self.show_io = show_io
        self._pending: dict[str, list[Span]] = defaultdict(list)
        self._lock = threading.Lock()

    def export(self, span: Span) -> None:
        with self._lock:
            self._pending[span.trace_id].append(span)
            if span.parent_id is not None:
                return
            spans = self._pending.pop(span.trace_id)
        from .render import render_trace
        from .store import build_traces

        for trace in build_traces(spans):
            print(render_trace(trace, show_io=self.show_io), file=self.stream or sys.stderr)
