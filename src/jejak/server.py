"""A local web viewer for trace files. Standard library only; binds to localhost by default."""

from __future__ import annotations

import json
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from .model import Trace
from .stats import compute, percentile
from .store import find_trace, load_traces


class TraceCache:
    """Re-reads the file only when it changed."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._key: tuple[float, int] | None = None
        self._traces: list[Trace] = []
        self._lock = threading.Lock()

    def get(self) -> list[Trace]:
        try:
            st = self.path.stat()
            key = (st.st_mtime, st.st_size)
        except FileNotFoundError:
            return []
        with self._lock:
            if key != self._key:
                self._traces = load_traces(self.path)
                self._key = key
            return self._traces


def stats_json(traces: list[Trace]) -> dict:
    s = compute(traces)
    return {
        "traces": s.traces,
        "failed_traces": s.failed_traces,
        "total_cost": s.total_cost,
        "p50": percentile(s.trace_durations, 50),
        "p95": percentile(s.trace_durations, 95),
        "models": {
            name: {
                "calls": m.calls,
                "input_tokens": m.input_tokens,
                "output_tokens": m.output_tokens,
                "cost": m.cost,
                "p50": percentile(m.durations, 50),
            }
            for name, m in s.models.items()
        },
        "tools": {
            name: {"calls": t.calls, "errors": t.errors, "p50": percentile(t.durations, 50)}
            for name, t in s.tools.items()
        },
    }


def make_handler(cache: TraceCache) -> type[BaseHTTPRequestHandler]:
    page = resources.files("jejak").joinpath("static/index.html").read_bytes()

    class Handler(BaseHTTPRequestHandler):
        server_version = "jejak"

        def log_message(self, format: str, *args) -> None:  # noqa: A002 - signature from the base class
            pass

        def _send(self, status: int, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, data, status: int = 200) -> None:
            self._send(status, json.dumps(data, default=str).encode(), "application/json")

        def do_GET(self) -> None:  # noqa: N802 - http.server naming
            url = urlparse(self.path)
            parts = [p for p in url.path.split("/") if p]
            if url.path in ("/", "/index.html"):
                self._send(200, page, "text/html; charset=utf-8")
            elif parts == ["api", "traces"]:
                query = parse_qs(url.query)
                traces = cache.get()
                if query.get("errors") == ["1"]:
                    traces = [t for t in traces if not t.ok]
                text = (query.get("q") or [""])[0].lower()
                if text:
                    traces = [t for t in traces if text in t.root.name.lower() or t.trace_id.startswith(text)]
                limit = int((query.get("limit") or ["500"])[0])
                self._json([t.summary() for t in traces[:limit]])
            elif len(parts) == 3 and parts[:2] == ["api", "traces"]:
                trace = find_trace(cache.get(), parts[2])
                if trace is None:
                    self._json({"error": "no such trace"}, HTTPStatus.NOT_FOUND)
                    return
                spans = [dict(s.to_dict(), depth=depth) for s, depth in trace.walk()]
                self._json({"summary": trace.summary(), "spans": spans})
            elif parts == ["api", "stats"]:
                self._json(stats_json(cache.get()))
            else:
                self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)

    return Handler


def serve(path: str | Path, host: str = "127.0.0.1", port: int = 7070) -> ThreadingHTTPServer:
    """Starts the viewer and returns the server (call ``serve_forever`` or ``shutdown`` on it)."""
    server = ThreadingHTTPServer((host, port), make_handler(TraceCache(Path(path))))
    return server
