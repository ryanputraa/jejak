"""Command line: list, show, summarize, export and browse traces."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
import webbrowser
from pathlib import Path

from . import __version__
from .exporters import default_path
from .model import Trace
from .render import render_list, render_trace
from .stats import compute
from .stats import render as render_stats
from .store import find_trace, load_traces

EPILOG = """\
examples:
  lantern demo                 write made-up runs to try everything with
  lantern ls --errors          recent runs that failed
  lantern show 3 --io          run number 3 from `ls`, with inputs and outputs
  lantern stats --since 24h    cost, tokens and latency of the last day
  lantern open last            the newest run in the web viewer
  lantern export last --otel   the newest run as OpenTelemetry JSON

The trace file is $LANTERN_FILE, or .lantern/traces.jsonl when that is not set.
"""


def _parse_window(text: str) -> float:
    """'30m', '24h', '7d' → seconds."""
    units = {"s": 1, "m": 60, "h": 3600, "d": 86400}
    try:
        seconds = float(text[:-1]) * units[text[-1]]
    except (ValueError, KeyError, IndexError):
        seconds = math.nan
    if not math.isfinite(seconds) or seconds <= 0:
        raise argparse.ArgumentTypeError("use a number and s, m, h or d, like 24h")
    return seconds


def _positive(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        value = 0
    if value < 1:
        raise argparse.ArgumentTypeError("use a whole number of 1 or more")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lantern",
        description="See what your AI agent did: list, inspect and compare recorded runs.",
        epilog=EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--version", action="version", version=f"lantern {__version__}")
    parser.add_argument("-f", "--file", default=default_path(), help="trace file (default: %(default)s)")
    sub = parser.add_subparsers(dest="command", metavar="COMMAND")

    run_help = "id prefix, number from `ls`, or 'last' (default)"

    ls = sub.add_parser("ls", help="list recent runs, newest first")
    ls.add_argument("-n", type=_positive, default=20, metavar="N", help="how many (default 20)")
    ls.add_argument("--errors", action="store_true", help="only runs with an error")
    ls.add_argument("--name", metavar="TEXT", help="only runs whose name contains TEXT")
    ls.add_argument("--json", action="store_true", help="one JSON summary per line instead of a table")

    show = sub.add_parser("show", help="print one run as a tree")
    show.add_argument("trace", nargs="?", default="last", help=run_help)
    show.add_argument("--io", action="store_true", help="include inputs and outputs")

    stats = sub.add_parser("stats", help="cost, tokens and latency by model and tool")
    stats.add_argument("--since", type=_parse_window, metavar="AGE", help="only runs from the last 30m, 24h, 7d…")

    export = sub.add_parser("export", help="write runs as JSON or OpenTelemetry (OTLP/JSON)")
    export.add_argument("trace", nargs="?", default="last", help=run_help + "; 'all' for every run")
    export.add_argument("--otel", action="store_true", help="OTLP/JSON, for an OpenTelemetry collector")
    export.add_argument("-o", "--output", metavar="FILE", help="write to FILE instead of stdout")

    serve = sub.add_parser("serve", help="start the web viewer")
    open_ = sub.add_parser("open", help="start the web viewer on one run")
    open_.add_argument("trace", nargs="?", default="last", help=run_help)
    for p in (serve, open_):
        p.add_argument("--host", default="127.0.0.1", help="address to listen on (default: %(default)s)")
        p.add_argument("--port", type=int, default=7070, help="port; 0 picks a free one (default: %(default)s)")
        p.add_argument("--no-browser", action="store_true", help="don't open a browser")

    demo = sub.add_parser("demo", help="write made-up runs to try the CLI and viewer")
    demo.add_argument("-n", type=_positive, default=20, metavar="N", help="number of runs (default 20)")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    path = Path(args.file)

    if args.command is None:
        parser.print_help()
        return 2

    if args.command == "demo":
        from .demo import write_demo

        count = write_demo(path, runs=args.n)
        hint = "lantern serve" if args.file == default_path() else f"lantern -f {path} serve"
        print(f"Wrote {args.n} demo runs ({count} spans) to {path}. Try: lantern ls, then {hint}")
        return 0

    if args.command == "serve":
        return _serve(path, args.host, args.port, not args.no_browser)

    if not path.exists():
        print(f"No trace file at {path}. Record some runs, or try `lantern demo`.", file=sys.stderr)
        return 1
    traces = load_traces(path)

    if args.command == "ls":
        if args.errors:
            traces = [t for t in traces if not t.ok]
        if args.name:
            traces = [t for t in traces if args.name.lower() in t.root.name.lower()]
        if args.json:
            for t in traces[: args.n]:
                print(json.dumps(t.summary(), ensure_ascii=False))
        else:
            print(render_list(traces[: args.n]))
        return 0

    if args.command == "stats":
        if args.since:
            cutoff = time.time() - args.since
            traces = [t for t in traces if t.start >= cutoff]
        print(render_stats(compute(traces)))
        return 0

    if args.command == "export" and args.trace == "all":
        chosen = traces
    else:
        trace = find_trace(traces, args.trace)
        if trace is None:
            print(f"No single run matches {args.trace!r}. See `lantern ls`.", file=sys.stderr)
            return 1
        chosen = [trace]

    if args.command == "show":
        print(render_trace(chosen[0], show_io=args.io))
        return 0
    if args.command == "export":
        return _export(chosen, args.otel, args.output, every=args.trace == "all")
    if args.command == "open":
        return _serve(path, args.host, args.port, not args.no_browser, chosen[0].trace_id)
    return 2


def _export(traces: list[Trace], otel: bool, output: str | None, every: bool = False) -> int:
    from .export import trace_to_dict, traces_to_otlp

    if otel:
        data: object = traces_to_otlp(traces)
    else:
        # 'all' is always a list, however many runs the file holds; one chosen run is an object.
        data = [trace_to_dict(t) for t in traces] if every else trace_to_dict(traces[0])
    text = json.dumps(data, ensure_ascii=False, indent=2, default=str)
    if output:
        Path(output).write_text(text + "\n", encoding="utf-8")
        print(f"Wrote {len(traces)} run{'s' if len(traces) != 1 else ''} to {output}", file=sys.stderr)
    else:
        print(text)
    return 0


def _serve(path: Path, host: str, port: int, open_browser: bool, trace_id: str | None = None) -> int:
    from .server import serve

    try:
        server = serve(path, host, port)
    except OSError as e:
        print(f"Can't listen on {host}:{port}: {e.strerror or e}. Try another --port, or --port 0.", file=sys.stderr)
        return 1
    url = f"http://{host}:{server.server_address[1]}/" + (f"#{trace_id}" if trace_id else "")
    print(f"Lantern viewer on {url} reading {path} (Ctrl+C to stop)")
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
