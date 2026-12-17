"""A local web viewer for trace files. Standard library only; binds to localhost by default."""

from __future__ import annotations

import ipaddress
import json
import os
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from .export import trace_to_dict
from .model import Span, Trace
from .stats import compute, percentile
from .store import build_traces, find_trace, parse_line

LOOPBACK_NAMES = frozenset({"127.0.0.1", "localhost", "::1"})


class TraceCache:
    """Keeps the traces of a growing file, reading only what was appended since the last look.

    A file that shrank, was replaced or was rewritten in place is read again from the start.
    """

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()
        self._reset()

    def _reset(self) -> None:
        self._identity: tuple[int, int] | None = None
        self._mtime_ns = 0
        self._offset = 0
        self._spans: list[Span] = []
        self._traces: list[Trace] = []

    def get(self) -> list[Trace]:
        with self._lock:
            try:
                st = self.path.stat()
            except FileNotFoundError:
                self._reset()
                return []
            identity = (st.st_dev, st.st_ino)
            if identity != self._identity or st.st_size < self._offset:
                self._reset()
                self._identity = identity
            elif st.st_size == self._offset and st.st_mtime_ns == self._mtime_ns:
                return self._traces
            elif st.st_size == self._offset:
                # Same size but modified: rewritten in place.
                self._reset()
                self._identity = identity
            self._mtime_ns = st.st_mtime_ns
            self._read_new()
            return self._traces

    def _read_new(self) -> None:
        with self.path.open("rb") as f:
            f.seek(self._offset)
            data = f.read()
        complete, newline, tail = data.rpartition(b"\n")
        if newline:
            self._offset += len(complete) + 1
            for line in complete.decode("utf-8", errors="replace").splitlines():
                span = parse_line(line)
                if span is not None:
                    self._spans.append(span)
        # A last line without its newline is shown if it parses, but read again next time.
        pending = parse_line(tail.decode("utf-8", errors="replace"))
        self._traces = build_traces(self._spans + ([pending] if pending else []))


def stats_json(traces: list[Trace]) -> dict[str, Any]:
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


def _is_loopback(host: str) -> bool:
    """``localhost`` or any loopback address, such as 127.0.1.1, which some systems give the machine's name."""
    if host.lower() in LOOPBACK_NAMES:
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _hostname(host_header: str) -> str:
    if host_header.startswith("["):
        return host_header[1 : host_header.find("]")].lower()
    return host_header.rsplit(":", 1)[0].lower()


def make_handler(cache: TraceCache, allowed_hosts: frozenset[str] | None = None) -> type[BaseHTTPRequestHandler]:
    """The request handler. ``allowed_hosts`` limits the Host header, which stops DNS rebinding."""
    page = resources.files("rb_lantern").joinpath("static/index.html").read_bytes()

    class Handler(BaseHTTPRequestHandler):
        server_version = "Lantern"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 - signature from the base class
            pass

        def _send(self, status: int, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            if content_type.startswith("text/html"):
                self.send_header(
                    "Content-Security-Policy",
                    "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
                    "connect-src 'self'; img-src 'self' data:; base-uri 'none'; form-action 'none'",
                )
            self.end_headers()
            self.wfile.write(body)

        def _json(self, data: Any, status: int = HTTPStatus.OK) -> None:
            self._send(status, json.dumps(data, default=str).encode(), "application/json")

        def do_GET(self) -> None:  # noqa: N802 - http.server naming
            if allowed_hosts is not None and _hostname(self.headers.get("Host", "localhost")) not in allowed_hosts:
                self._json({"error": "unexpected Host header"}, HTTPStatus.FORBIDDEN)
                return
            try:
                self._route()
            except BrokenPipeError:
                pass
            except Exception as e:  # noqa: BLE001 - answer with an error instead of dropping the connection
                self._json({"error": f"{type(e).__name__}: {e}"}, HTTPStatus.INTERNAL_SERVER_ERROR)

        def _route(self) -> None:
            url = urlparse(self.path)
            parts = [p for p in url.path.split("/") if p]
            if url.path in ("/", "/index.html"):
                self._send(HTTPStatus.OK, page, "text/html; charset=utf-8")
            elif parts == ["api", "traces"]:
                query = parse_qs(url.query)
                try:
                    limit = int((query.get("limit") or ["500"])[0])
                except ValueError:
                    limit = -1
                if limit < 0:
                    self._json({"error": "limit must be a whole number, 0 or more"}, HTTPStatus.BAD_REQUEST)
                    return
                traces = cache.get()
                if query.get("errors") == ["1"]:
                    traces = [t for t in traces if not t.ok]
                text = (query.get("q") or [""])[0].lower()
                if text:
                    traces = [t for t in traces if text in t.root.name.lower() or t.trace_id.startswith(text)]
                self._json([t.summary() for t in traces[:limit]])
            elif len(parts) == 3 and parts[:2] == ["api", "traces"]:
                trace = find_trace(cache.get(), parts[2])
                if trace is None:
                    self._json({"error": "no such trace"}, HTTPStatus.NOT_FOUND)
                    return
                self._json(trace_to_dict(trace))
            elif parts == ["api", "stats"]:
                self._json(stats_json(cache.get()))
            else:
                self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)

    return Handler


def serve(path: str | Path, host: str = "127.0.0.1", port: int = 7070) -> ThreadingHTTPServer:
    """Starts the viewer and returns the server (call ``serve_forever`` or ``shutdown`` on it).

    On a loopback address, requests must name a loopback host, so a web page can't reach the viewer
    through DNS rebinding. Bound to any other address, the viewer answers whoever can reach it.
    """
    allowed = LOOPBACK_NAMES | {host.lower()} if _is_loopback(host) else None
    server = ThreadingHTTPServer((host, port), make_handler(TraceCache(Path(os.fspath(path))), allowed))
    return server
