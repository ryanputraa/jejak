"""Command line: list, show, summarize and browse traces."""

from __future__ import annotations

import argparse
import os
import sys
import webbrowser
from pathlib import Path

from . import __version__
from .render import render_list, render_trace
from .stats import compute
from .stats import render as render_stats
from .store import find_trace, load_traces


def default_file() -> str:
    return os.environ.get("JEJAK_FILE", ".jejak/traces.jsonl")


def _parse_window(text: str) -> float:
    """'30m', '24h', '7d' → seconds."""
    units = {"s": 1, "m": 60, "h": 3600, "d": 86400}
    if not text or text[-1] not in units:
        raise argparse.ArgumentTypeError("use a number and s, m, h or d, like 24h")
    try:
        return float(text[:-1]) * units[text[-1]]
    except ValueError as e:
        raise argparse.ArgumentTypeError("use a number and s, m, h or d, like 24h") from e


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="jejak", description="See what your AI agent did.")
    parser.add_argument("--version", action="version", version=f"jejak {__version__}")
    parser.add_argument("-f", "--file", default=default_file(), help="trace file (default: %(default)s)")
    sub = parser.add_subparsers(dest="command", required=True)

    ls = sub.add_parser("ls", help="list recent traces")
    ls.add_argument("-n", type=int, default=20, help="how many (default 20)")
    ls.add_argument("--errors", action="store_true", help="only traces with an error")

    show = sub.add_parser("show", help="print one trace as a tree")
    show.add_argument("trace", nargs="?", default="last", help="id prefix, list number, or 'last' (default)")
    show.add_argument("--io", action="store_true", help="include inputs and outputs")

    stats = sub.add_parser("stats", help="cost, tokens and latency by model and tool")
    stats.add_argument("--since", type=_parse_window, help="only traces from the last 30m, 24h, 7d…")

    serve = sub.add_parser("serve", help="open the web viewer")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=7070)
    serve.add_argument("--no-browser", action="store_true")

    demo = sub.add_parser("demo", help="write made-up traces to try the viewer")
    demo.add_argument("-n", type=int, default=20, help="number of runs (default 20)")

    args = parser.parse_args(argv)
    path = Path(args.file)

    if args.command == "demo":
        from .demo import write_demo

        count = write_demo(path, runs=args.n)
        print(f"Wrote {args.n} demo runs ({count} spans) to {path}. Try: jejak -f {path} serve")
        return 0

    if args.command == "serve":
        from .server import serve as start

        server = start(path, args.host, args.port)
        url = f"http://{args.host}:{server.server_address[1]}/"
        print(f"jejak viewer on {url} reading {path} (Ctrl+C to stop)")
        if not args.no_browser:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
        return 0

    if not path.exists():
        print(f"No trace file at {path}. Record some runs, or try `jejak demo`.", file=sys.stderr)
        return 1
    traces = load_traces(path)

    if args.command == "ls":
        if args.errors:
            traces = [t for t in traces if not t.ok]
        print(render_list(traces[: args.n]))
        return 0

    if args.command == "show":
        trace = find_trace(traces, args.trace)
        if trace is None:
            print(f"No single trace matches {args.trace!r}.", file=sys.stderr)
            return 1
        print(render_trace(trace, show_io=args.io))
        return 0

    if args.command == "stats":
        if args.since and traces:
            newest = max(t.end for t in traces)
            traces = [t for t in traces if t.start >= newest - args.since]
        print(render_stats(compute(traces)))
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
