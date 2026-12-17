"""Where finished spans go."""

from __future__ import annotations

import json
import os
import sys
import threading
from collections import defaultdict
from pathlib import Path
from typing import Protocol, TextIO

from .model import Span

DEFAULT_FILE = ".lantern/traces.jsonl"


def default_path() -> str:
    """Where traces go when no file is named: ``$LANTERN_FILE``, or ``.lantern/traces.jsonl``."""
    return os.environ.get("LANTERN_FILE") or DEFAULT_FILE


class Exporter(Protocol):
    def export(self, span: Span) -> None: ...


class JsonlExporter:
    """Appends one JSON line per span.

    Each line goes to the file in a single append, so threads and processes sharing a file don't
    interleave half-lines. A line left unfinished by a crash is closed off before the next one.
    New files are readable by their owner only, because traces hold prompts and replies.
    """

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path if path is not None else default_path())
        self._lock = threading.Lock()
        self._checked_tail = False

    def export(self, span: Span) -> None:
        data = (json.dumps(span.to_dict(), ensure_ascii=False, default=str) + "\n").encode("utf-8")
        with self._lock:
            if not self._checked_tail:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                if self._ends_mid_line():
                    data = b"\n" + data
                self._checked_tail = True
            try:
                fd = os.open(self.path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
            except FileNotFoundError:
                # The folder was removed while the program ran (rm -rf .lantern); start it again.
                self.path.parent.mkdir(parents=True, exist_ok=True)
                fd = os.open(self.path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
            try:
                view = memoryview(data)
                while view:
                    view = view[os.write(fd, view) :]
            finally:
                os.close(fd)

    def _ends_mid_line(self) -> bool:
        try:
            with self.path.open("rb") as f:
                f.seek(0, os.SEEK_END)
                if f.tell() == 0:
                    return False
                f.seek(-1, os.SEEK_END)
                return f.read(1) != b"\n"
        except FileNotFoundError:
            return False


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
