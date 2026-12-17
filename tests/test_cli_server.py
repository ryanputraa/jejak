import io
import json
import threading
import time
import urllib.error
import urllib.request

import pytest

from rb_lantern import ConsoleExporter, Tracer
from rb_lantern.cli import main
from rb_lantern.demo import write_demo
from rb_lantern.server import serve
from rb_lantern.store import load_traces


@pytest.fixture
def demo_file(tmp_path):
    path = tmp_path / "traces.jsonl"
    write_demo(path, runs=8, start=time.time())
    return path


def test_demo_writes_traces(tmp_path, capsys):
    path = tmp_path / "d.jsonl"
    assert main(["-f", str(path), "demo", "-n", "3"]) == 0
    assert "Wrote 3 demo runs (15 spans)" in capsys.readouterr().out
    assert len(path.read_text().splitlines()) == 15


def test_ls_show_and_stats(demo_file, capsys):
    assert main(["-f", str(demo_file), "ls", "-n", "3"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert len(out) == 4 and out[1].startswith("1 ")

    assert main(["-f", str(demo_file), "ls", "--errors"]) == 0
    errors = capsys.readouterr().out.splitlines()
    assert len(errors) == 2 and "✗ TimeoutError" in errors[1]

    assert main(["-f", str(demo_file), "show", "--io"]) == 0
    tree = capsys.readouterr().out
    assert "support-agent  agent" in tree and "in:  " in tree

    assert main(["-f", str(demo_file), "stats"]) == 0
    stats = capsys.readouterr().out
    assert stats.startswith("8 traces, 1 with errors")
    assert "demo-large" in stats and "update_order" in stats


def test_stats_since_cuts_old_runs(demo_file, capsys):
    assert main(["-f", str(demo_file), "stats", "--since", "35m"]) == 0
    first = capsys.readouterr().out.splitlines()[0]
    assert 0 < int(first.split()[0]) < 8


def test_friendly_errors(tmp_path, demo_file, capsys):
    assert main(["-f", str(tmp_path / "none.jsonl"), "ls"]) == 1
    assert "try `lantern demo`" in capsys.readouterr().err
    assert main(["-f", str(demo_file), "show", "zzz"]) == 1
    assert "No single run" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        main(["-f", str(demo_file), "stats", "--since", "yesterday"])


def test_console_exporter_prints_whole_traces():
    out = io.StringIO()
    tracer = Tracer([ConsoleExporter(stream=out)])
    with tracer.trace("run"):
        with tracer.span("child", "tool"):
            pass
        assert out.getvalue() == ""  # nothing until the root ends
    text = out.getvalue()
    assert "✓ run  agent" in text and "└─ ✓ child  tool" in text


def get(url):
    with urllib.request.urlopen(url, timeout=5) as r:
        return r.status, r.headers.get("Content-Type"), r.read()


def test_server_endpoints(demo_file):
    server = serve(demo_file, port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        status, ctype, body = get(base + "/")
        assert status == 200 and ctype.startswith("text/html") and b"<title>Lantern</title>" in body

        _, ctype, body = get(base + "/api/traces")
        traces = json.loads(body)
        assert ctype == "application/json" and len(traces) == 8
        assert {"trace_id", "name", "cost", "llm_calls"} <= traces[0].keys()

        assert len(json.loads(get(base + "/api/traces?errors=1")[2])) == 1
        assert len(json.loads(get(base + "/api/traces?q=nomatch")[2])) == 0
        assert len(json.loads(get(base + "/api/traces?limit=2")[2])) == 2

        detail = json.loads(get(base + "/api/traces/" + traces[0]["trace_id"][:10])[2])
        assert detail["spans"][0]["depth"] == 0 and detail["spans"][1]["depth"] == 1
        assert detail["summary"]["trace_id"] == traces[0]["trace_id"]

        stats = json.loads(get(base + "/api/stats")[2])
        assert stats["traces"] == 8 and "demo-small" in stats["models"]

        for path in ("/api/traces/nope", "/elsewhere"):
            with pytest.raises(urllib.error.HTTPError) as e:
                get(base + path)
            assert e.value.code == 404

        # New spans show up without restarting.
        write_demo(demo_file, runs=1, start=time.time() + 10_000)
        assert len(json.loads(get(base + "/api/traces")[2])) == 9
    finally:
        server.shutdown()
        server.server_close()


def test_stats_since_is_measured_from_now(tmp_path, capsys):
    # Regression: --since counted back from the newest run, so week-old runs passed a 24h filter.
    path = tmp_path / "old.jsonl"
    write_demo(path, runs=3, start=time.time() - 7 * 86400)
    assert main(["-f", str(path), "stats", "--since", "24h"]) == 0
    assert capsys.readouterr().out.strip() == "No traces yet."


def test_ls_filters_and_json(demo_file, capsys):
    assert main(["-f", str(demo_file), "ls", "--name", "SUPPORT", "-n", "2", "--json"]) == 0
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert len(rows) == 2 and rows[0]["name"] == "support-agent"
    assert main(["-f", str(demo_file), "ls", "--name", "nothing-like-this"]) == 0
    assert capsys.readouterr().out.strip() == "No traces yet."


@pytest.mark.parametrize(
    "argv",
    [
        ["ls", "-n", "0"],
        ["ls", "-n", "x"],
        ["demo", "-n", "-1"],
        ["stats", "--since", "-1h"],
        ["stats", "--since", "h"],
    ],
)
def test_bad_arguments_are_rejected(demo_file, argv, capsys):
    with pytest.raises(SystemExit) as e:
        main(["-f", str(demo_file), *argv])
    assert e.value.code == 2
    assert "error:" in capsys.readouterr().err


def test_no_command_prints_help(capsys):
    assert main([]) == 2
    out = capsys.readouterr().out
    assert "examples:" in out and "export" in out


def test_export_json_and_otel(demo_file, tmp_path, capsys):
    assert main(["-f", str(demo_file), "export", "2"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["summary"]["name"] == "support-agent" and data["spans"][0]["depth"] == 0

    out = tmp_path / "otel.json"
    assert main(["-f", str(demo_file), "export", "all", "--otel", "-o", str(out)]) == 0
    assert "Wrote 8 runs" in capsys.readouterr().err
    otel = json.loads(out.read_text())
    spans = otel["resourceSpans"][0]["scopeSpans"][0]["spans"]
    assert len(spans) == 8 * 5
    llm = next(s for s in spans if any(a["key"] == "gen_ai.usage.input_tokens" for a in s["attributes"]))
    assert len(llm["traceId"]) == 32 and len(llm["spanId"]) == 16 and "parentSpanId" in llm
    assert int(llm["endTimeUnixNano"]) > int(llm["startTimeUnixNano"])
    failed = [s for s in spans if s["status"]["code"] == 2]
    assert failed and failed[0]["events"][0]["name"] == "exception"

    assert main(["-f", str(demo_file), "export", "zzz"]) == 1


def test_export_all_is_a_list_even_for_one_run(tmp_path, capsys):
    # Regression: with a single run in the file, `export all` wrote an object instead of a list.
    path = tmp_path / "one.jsonl"
    write_demo(path, runs=1)
    assert main(["-f", str(path), "export", "all"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert isinstance(data, list) and data[0]["summary"]["name"] == "support-agent"
    assert main(["-f", str(path), "export", "last"]) == 0
    assert json.loads(capsys.readouterr().out)["summary"]["name"] == "support-agent"


def test_open_serves_the_chosen_run(demo_file, monkeypatch, capsys):
    import rb_lantern.server

    started = {}

    class FakeServer:
        server_address = ("127.0.0.1", 4321)

        def serve_forever(self):
            raise KeyboardInterrupt

        def server_close(self):
            started["closed"] = True

    monkeypatch.setattr(rb_lantern.server, "serve", lambda path, host, port: FakeServer())
    monkeypatch.setattr("webbrowser.open", lambda url: started.setdefault("url", url))
    assert main(["-f", str(demo_file), "open", "1"]) == 0
    assert started["url"] == f"http://127.0.0.1:4321/#{load_traces(demo_file)[0].trace_id}"
    assert started["closed"]


def test_serve_reports_a_busy_port(demo_file, capsys):
    import socket

    with socket.socket() as busy:
        busy.bind(("127.0.0.1", 0))
        busy.listen()
        port = busy.getsockname()[1]
        assert main(["-f", str(demo_file), "serve", "--port", str(port), "--no-browser"]) == 1
    assert "Try another --port" in capsys.readouterr().err


def run_server(path):
    server = serve(path, port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}"


def test_server_rejects_bad_limits(demo_file):
    # Regression: ?limit=abc raised inside the handler and the connection was dropped without a reply.
    server, base = run_server(demo_file)
    try:
        for bad in ("abc", "-1"):
            with pytest.raises(urllib.error.HTTPError) as e:
                get(base + f"/api/traces?limit={bad}")
            assert e.value.code == 400
    finally:
        server.shutdown()
        server.server_close()


def test_server_refuses_foreign_host_headers(demo_file):
    # DNS rebinding: a page on evil.example resolving to 127.0.0.1 must not read the traces.
    server, base = run_server(demo_file)
    try:
        request = urllib.request.Request(base + "/api/traces", headers={"Host": "evil.example:7070"})
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(request, timeout=5)
        assert e.value.code == 403
        for host in ("localhost:7070", "127.0.0.1", "[::1]:7070"):
            request = urllib.request.Request(base + "/api/traces", headers={"Host": host})
            with urllib.request.urlopen(request, timeout=5) as r:
                assert r.status == 200
        _, _, page = get(base + "/")
        assert b"textContent" in page and b"innerHTML" not in page
    finally:
        server.shutdown()
        server.server_close()


def test_server_on_any_loopback_address_refuses_foreign_host_headers(demo_file):
    # Regression: only 127.0.0.1 was protected; 127.0.0.2 or 127.0.1.1 answered any Host header.
    try:
        server = serve(demo_file, host="127.0.0.2", port=0)
    except OSError:
        pytest.skip("127.0.0.2 is not configured on this machine")
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.2:{server.server_address[1]}"
    try:
        request = urllib.request.Request(base + "/api/traces", headers={"Host": "evil.example"})
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(request, timeout=5)
        assert e.value.code == 403
        with urllib.request.urlopen(base + "/api/traces", timeout=5) as r:
            assert r.status == 200
    finally:
        server.shutdown()
        server.server_close()


def test_trace_cache_reads_only_what_was_appended(tmp_path):
    from rb_lantern import JsonlExporter
    from rb_lantern.server import TraceCache

    path = tmp_path / "t.jsonl"
    cache = TraceCache(path)
    assert cache.get() == []
    tracer = Tracer([JsonlExporter(path)])
    with tracer.trace("one"):
        pass
    assert [t.root.name for t in cache.get()] == ["one"]
    with path.open("a") as f:
        f.write('{"trace_id": "t2", "span_id": "s", "name": "half"')  # still being written
    assert sorted(t.root.name for t in cache.get()) == ["one"]
    with path.open("a") as f:
        f.write(', "start": 1}\n')
    assert sorted(t.root.name for t in cache.get()) == ["half", "one"]
    assert cache.get() is cache.get()  # unchanged file: nothing re-read

    path.unlink()
    with tracer.trace("fresh"):
        pass
    assert [t.root.name for t in cache.get()] == ["fresh"]
