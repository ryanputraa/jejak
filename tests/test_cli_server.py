import io
import json
import threading
import time
import urllib.error
import urllib.request

import pytest

from jejak import ConsoleExporter, Tracer
from jejak.cli import main
from jejak.demo import write_demo
from jejak.server import serve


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
    assert main(["-f", str(demo_file), "stats", "--since", "20m"]) == 0
    first = capsys.readouterr().out.splitlines()[0]
    assert 0 < int(first.split()[0]) < 8


def test_friendly_errors(tmp_path, demo_file, capsys):
    assert main(["-f", str(tmp_path / "none.jsonl"), "ls"]) == 1
    assert "try `jejak demo`" in capsys.readouterr().err
    assert main(["-f", str(demo_file), "show", "zzz"]) == 1
    assert "No single trace" in capsys.readouterr().err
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
        assert status == 200 and ctype.startswith("text/html") and b"<title>jejak</title>" in body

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
