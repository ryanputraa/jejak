import json

from rb_lantern.model import Span, Usage
from rb_lantern.render import fmt_cost, fmt_duration, render_list, render_trace
from rb_lantern.stats import compute, percentile
from rb_lantern.stats import render as render_stats
from rb_lantern.store import build_traces, find_trace, load_spans


def span(name, sid, parent=None, trace="t1", start=0.0, end=1.0, kind="custom", **kw):
    return Span(trace_id=trace, span_id=sid, parent_id=parent, name=name, kind=kind, start=start, end=end, **kw)


def sample():
    return [
        span("plan", "b", "a", start=0.1, end=0.5, kind="llm", model="m", usage=Usage(100, 20), cost=0.002),
        span("search", "c", "a", start=0.6, end=0.9, kind="tool"),
        span("detail", "d", "c", start=0.65, end=0.7),
        span("answer", "e", "a", start=1.0, end=2.0, kind="llm", model="m", usage=Usage(300, 50), cost=0.004),
        span("run", "a", None, start=0.0, end=2.0, kind="agent"),
    ]


def test_build_traces_makes_a_tree():
    (trace,) = build_traces(sample())
    assert trace.root.name == "run"
    assert [(s.name, d) for s, d in trace.walk()] == [
        ("run", 0),
        ("plan", 1),
        ("search", 1),
        ("detail", 2),
        ("answer", 1),
    ]
    assert trace.usage.total == 470
    assert trace.cost == 0.006
    assert trace.count("llm") == 2
    assert trace.ok
    summary = trace.summary()
    assert summary["tool_calls"] == 1 and summary["spans"] == 5 and summary["duration"] == 2.0


def test_unfinished_trace_uses_earliest_span_as_root():
    spans = [span("late", "x", "missing", start=5), span("early", "y", "missing", start=1)]
    (trace,) = build_traces(spans)
    assert trace.root.name == "early"
    assert [s.name for s, _ in trace.walk()] == ["early", "late"]


def test_newest_trace_comes_first_and_can_be_found():
    traces = build_traces([span("old", "a", trace="t-old", start=1), span("new", "b", trace="t-new", start=9)])
    assert [t.root.name for t in traces] == ["new", "old"]
    assert find_trace(traces, "last").root.name == "new"
    assert find_trace(traces, "2").root.name == "old"
    assert find_trace(traces, "t-o").root.name == "old"
    assert find_trace(traces, "t-") is None  # ambiguous
    assert find_trace(traces, "9") is None
    assert find_trace([], "last") is None


def test_load_skips_broken_lines(tmp_path):
    path = tmp_path / "t.jsonl"
    good = json.dumps(span("ok", "a").to_dict())
    path.write_text(f'{good}\n\nnot json\n{{"no": "ids"}}\n{good[:20]}')
    assert [s.name for s in load_spans(path)] == ["ok"]
    assert load_spans(tmp_path / "missing.jsonl") == []


def test_round_trip_through_dict():
    s = span(
        "x",
        "a",
        kind="llm",
        model="m",
        usage=Usage(1, 2),
        cost=0.5,
        error={"type": "E", "message": "m"},
        status="error",
        input={"q": 1},
        output="y",
        attributes={"k": "v"},
    )
    assert Span.from_dict(json.loads(json.dumps(s.to_dict()))) == s


def test_render_trace_draws_the_tree():
    (trace,) = build_traces(sample())
    lines = render_trace(trace).splitlines()
    assert lines[0].split("  ")[2:] == ["2.00s", "5 spans", "470 tok", "$0.0060"]
    assert lines[1] == "✓ run  agent  2.00s"
    assert lines[2].startswith("├─ ✓ plan  llm m  400ms  in 100 / out 20  $0.0020")
    assert lines[3].startswith("├─ ✓ search  tool  300ms")
    assert lines[4].startswith("│  └─ ✓ detail  50ms")
    assert lines[5].startswith("└─ ✓ answer  llm m  1.00s")


def test_render_trace_with_io_and_errors():
    spans = [
        span("run", "a", input={"q": "hi"}, output="done"),
        span("tool", "b", "a", kind="tool", status="error", error={"type": "TimeoutError", "message": "slow"}),
    ]
    text = render_trace(build_traces(spans)[0], show_io=True)
    assert 'in:  {"q": "hi"}' in text
    assert "out: done" in text
    assert "└─ ✗ tool  tool  1.00s  TimeoutError: slow" in text


def test_render_list_marks_failures():
    spans = sample() + [span("bad", "z", trace="t2", start=5, status="error", error={"type": "KeyError"})]
    text = render_list(build_traces(spans))
    assert text.splitlines()[0].split() == ["#", "when", "name", "time", "llm", "tools", "tokens", "cost"]
    assert "✗ KeyError" in text.splitlines()[1]
    assert render_list([]) == "No traces yet."


def test_formatting_helpers():
    assert fmt_duration(0.0123) == "12ms"
    assert fmt_duration(12.345) == "12.35s"
    assert fmt_duration(125) == "2m05s"
    assert fmt_cost(None) == "" and fmt_cost(0) == "$0" and fmt_cost(0.0012) == "$0.0012" and fmt_cost(1.5) == "$1.50"
    # Regression: tiny costs printed as "$0.0000", which reads as free.
    assert fmt_cost(0.000004) == "<$0.0001"


def test_percentile_is_nearest_rank():
    assert percentile([], 50) == 0
    assert percentile([5], 95) == 5
    values = list(range(1, 101))
    assert percentile(values, 50) == 50
    assert percentile(values, 95) == 95
    assert percentile([1, 2, 3, 4], 50) == 2


def test_stats_group_by_model_and_tool():
    spans = sample() + [
        span("run2", "r", trace="t2", start=10, end=11, kind="agent"),
        span(
            "search",
            "s",
            "r",
            trace="t2",
            start=10,
            end=10.5,
            kind="tool",
            status="error",
            error={"type": "E", "message": "x"},
        ),
    ]
    stats = compute(build_traces(spans))
    assert stats.traces == 2 and stats.failed_traces == 1
    assert stats.models["m"].calls == 2 and stats.models["m"].input_tokens == 400
    assert stats.tools["search"].calls == 2 and stats.tools["search"].errors == 1
    assert round(stats.total_cost, 6) == 0.006
    text = render_stats(stats)
    assert text.startswith("2 traces, 1 with errors, $0.0060 total")
    assert "1 (50%)" in text
    assert render_stats(compute([])) == "No traces yet."


def test_load_survives_wrong_shapes_and_bad_bytes(tmp_path):
    # Regression: a non-dict "usage" raised AttributeError, and a cut multi-byte character
    # raised UnicodeDecodeError; either one made the whole file unreadable.
    path = tmp_path / "t.jsonl"
    good = json.dumps(span("ok", "a").to_dict()).encode()
    odd = json.dumps({"trace_id": "t2", "span_id": "z", "usage": 5, "error": "boom", "attributes": [1], "cost": "x"})
    path.write_bytes(good + b"\n" + odd.encode() + b"\n[1, 2]\n" + '{"name": "café'.encode()[:-1])
    spans = load_spans(path)
    assert [s.name for s in spans] == ["ok", "?"]
    odd_span = spans[1]
    assert odd_span.usage is None and odd_span.cost is None and odd_span.attributes == {}
    assert odd_span.error == {"type": "Error", "message": "boom"}


def test_duplicate_spans_count_once():
    spans = sample()
    [trace] = build_traces(spans + [spans[0]])
    assert len(trace.spans) == 5
    assert [s.name for s, _ in trace.walk()] == ["run", "plan", "search", "detail", "answer"]


def test_spans_in_a_parent_loop_still_show():
    # Regression: spans whose parents point at each other were never reached from the root.
    spans = [span("run", "a"), span("x", "b", "c", start=0.2), span("y", "c", "b", start=0.3), span("me", "d", "d")]
    [trace] = build_traces(spans)
    assert sorted(s.name for s, _ in trace.walk()) == ["me", "run", "x", "y"]


def test_jsonl_writes_whole_lines_and_closes_cut_ones(tmp_path):
    from rb_lantern import JsonlExporter

    path = tmp_path / "t.jsonl"
    path.write_text(json.dumps(span("old", "a").to_dict())[:30])  # a crash mid-line
    exporter = JsonlExporter(path)
    exporter.export(span("new", "b"))
    exporter.export(span("newer", "c"))
    assert [s.name for s in load_spans(path)] == ["new", "newer"]
    assert path.read_text().endswith("}\n")


def test_jsonl_writes_again_after_its_folder_is_removed(tmp_path):
    # Regression: once .lantern/ was deleted, every later span was silently dropped.
    import shutil

    from rb_lantern import JsonlExporter

    path = tmp_path / ".lantern" / "traces.jsonl"
    exporter = JsonlExporter(path)
    exporter.export(span("before", "a"))
    shutil.rmtree(path.parent)
    exporter.export(span("after", "b"))
    assert [s.name for s in load_spans(path)] == ["after"]


def test_jsonl_lines_from_many_threads_stay_whole(tmp_path):
    import threading

    from rb_lantern import JsonlExporter

    path = tmp_path / "t.jsonl"
    big = "x" * 20_000  # bigger than one write buffer
    exporters = [JsonlExporter(path), JsonlExporter(path)]

    def write(n):
        for i in range(25):
            exporters[n % 2].export(span("s", f"{n}-{i}", output=big))

    threads = [threading.Thread(target=write, args=(n,)) for n in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(load_spans(path)) == 200


def test_render_trace_io_lines_follow_the_tree():
    spans = [
        span("run", "a", input="q", output="done"),
        span("first", "b", "a", start=0.0, input="x"),
        span("second", "c", "a", start=0.0, end=1.0001, output="y"),
    ]
    assert render_trace(build_traces(spans)[0], show_io=True).splitlines()[1:] == [
        "✓ run  1.00s",
        "in:  q",
        "out: done",
        "├─ ✓ first  1.00s",
        "│  in:  x",
        "└─ ✓ second  1.00s",
        "   out: y",
    ]


def test_render_keeps_one_span_per_line():
    spans = [span("multi\nline", "a", status="error", error={"type": "E", "message": "first\n  second"})]
    text = render_trace(build_traces(spans)[0])
    assert text.splitlines()[1] == "✗ multi line  1.00s  E: first second"
    assert "multi line" in render_list(build_traces(spans))
