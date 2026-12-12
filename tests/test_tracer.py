import asyncio
import threading

import pytest

import jejak
from jejak import MemoryExporter, Pricing, Tracer, current_span


def by_name(memory):
    return {s.name: s for s in memory.spans}


def test_spans_nest_and_share_a_trace(tracer, memory, clock):
    with tracer.trace("run", input="hi") as root:
        clock.tick(1)
        with tracer.span("step", "tool") as step:
            clock.tick(0.5)
            step.set_output({"ok": True})
        assert current_span() is root.span
    assert current_span() is None

    spans = by_name(memory)
    assert spans["run"].parent_id is None
    assert spans["run"].kind == "agent"
    assert spans["step"].parent_id == spans["run"].span_id
    assert spans["step"].trace_id == spans["run"].trace_id
    assert spans["step"].duration == pytest.approx(0.5)
    assert spans["run"].duration == pytest.approx(1.5)
    assert spans["run"].input == "hi"
    # Children finish (and are exported) before their parent.
    assert [s.name for s in memory.spans] == ["step", "run"]


def test_span_without_parent_starts_its_own_trace(tracer, memory):
    with tracer.span("a"):
        pass
    with tracer.span("b"):
        pass
    a, b = memory.spans
    assert a.trace_id != b.trace_id
    assert len(a.trace_id) == 32 and len(a.span_id) == 16


def test_trace_always_starts_fresh(tracer, memory):
    with tracer.trace("outer"), tracer.trace("inner"):
        pass
    spans = by_name(memory)
    assert spans["inner"].parent_id is None
    assert spans["inner"].trace_id != spans["outer"].trace_id


def test_errors_are_recorded_and_reraised(tracer, memory):
    with pytest.raises(ValueError), tracer.span("risky"):
        raise ValueError("bad amount")
    span = memory.spans[0]
    assert span.status == "error"
    assert span.error == {"type": "ValueError", "message": "bad amount"}
    assert span.end is not None


def test_record_error_without_an_exception(tracer, memory):
    with tracer.span("run") as s:
        s.record_error("gave up after 3 tries")
    assert memory.spans[0].error == {"type": "Error", "message": "gave up after 3 tries"}


def test_usage_fills_in_cost_from_pricing(memory, clock):
    tracer = Tracer([memory], clock=clock, pricing=Pricing({"model-x": (1.0, 4.0)}))
    with tracer.span("chat", "llm") as s:
        s.set_usage(1000, 500, model="model-x-2026-01")
    span = memory.spans[0]
    assert span.model == "model-x-2026-01"
    assert span.usage.total == 1500
    assert span.cost == pytest.approx((1000 * 1.0 + 500 * 4.0) / 1e6)


def test_unknown_model_has_no_cost(tracer, memory):
    with tracer.span("chat", "llm") as s:
        s.set_usage(10, 10, model="mystery")
    assert memory.spans[0].cost is None


def test_inputs_are_redacted_and_cut(memory):
    tracer = Tracer([memory], max_chars=10)
    with tracer.span("call", input={"api_key": "sk-123", "prompt": "x" * 50}) as s:
        s.set_attribute("headers", {"Authorization": "Bearer abc"})
    span = memory.spans[0]
    assert span.input["api_key"] == "[redacted]"
    assert span.input["prompt"].startswith("xxxxxxxxxx…[+40 chars]")
    assert span.attributes["headers"]["Authorization"] == "[redacted]"


def test_wrap_records_arguments_and_result(tracer, memory):
    class Shop:
        @tracer.wrap(kind="tool")
        def price(self, sku: str, qty: int = 1) -> float:
            return 2.5 * qty

    assert Shop().price("A-1", qty=3) == 7.5
    span = memory.spans[0]
    assert span.name == "test_wrap_records_arguments_and_result.<locals>.Shop.price"
    assert span.kind == "tool"
    assert span.input == {"sku": "A-1", "qty": 3}
    assert span.output == 7.5


def test_wrap_can_skip_input_and_output(tracer, memory):
    @tracer.wrap(name="secret-step", capture_input=False, capture_output=False)
    def step(password):
        return password

    step("hunter2")
    span = memory.spans[0]
    assert span.name == "secret-step"
    assert span.input is None and span.output is None


async def test_async_spans_nest_per_task(tracer, memory, clock):
    @tracer.wrap(kind="tool")
    async def fetch(n: int) -> int:
        await asyncio.sleep(0)
        with tracer.span(f"inner-{n}"):
            await asyncio.sleep(0)
        return n * 2

    async with tracer.trace("run"):
        results = await asyncio.gather(fetch(1), fetch(2))
    assert results == [2, 4]
    spans = by_name(memory)
    fetches = [s for s in memory.spans if s.name.endswith("fetch")]
    assert len(fetches) == 2
    assert all(f.parent_id == spans["run"].span_id for f in fetches)
    parent_of = {spans["inner-1"].parent_id, spans["inner-2"].parent_id}
    assert parent_of == {f.span_id for f in fetches}


def test_threads_get_their_own_traces(tracer, memory):
    def work(i):
        with tracer.trace(f"t{i}"), tracer.span("child"):
            pass

    threads = [threading.Thread(target=work, args=(i,)) for i in range(5)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    roots = [s for s in memory.spans if s.parent_id is None]
    children = [s for s in memory.spans if s.name == "child"]
    assert len({r.trace_id for r in roots}) == 5
    assert {c.trace_id for c in children} == {r.trace_id for r in roots}


def test_a_broken_exporter_never_breaks_the_program(memory):
    class Broken:
        def export(self, span):
            raise OSError("disk full")

    tracer = Tracer([Broken(), memory])
    with tracer.span("still-works"):
        pass
    assert memory.spans[0].name == "still-works"


def test_disabled_tracer_runs_code_but_records_nothing(memory):
    tracer = Tracer([memory], enabled=False)

    @tracer.wrap
    def add(a, b):
        return a + b

    assert add(1, 2) == 3
    assert memory.spans == []


def test_module_helpers_follow_configure(tmp_path):
    memory = MemoryExporter()

    @jejak.tool
    def lookup(order_id: str) -> dict:
        return {"id": order_id, "status": "shipped"}

    @jejak.llm(name="draft-reply")
    async def draft(text: str) -> str:
        return text.upper()

    # configure() after decorating still applies, because the tracer is looked up per call.
    jejak.configure(exporters=[memory])
    try:
        with jejak.trace("support"):
            lookup("A-1")
        spans = {s.name: s for s in memory.spans}
        assert spans["test_module_helpers_follow_configure.<locals>.lookup"].kind == "tool"
        assert spans["support"].kind == "agent"
        assert asyncio.run(draft("ok")) == "OK"
        assert memory.spans[-1].name == "draft-reply"
        assert memory.spans[-1].kind == "llm"
    finally:
        jejak.configure(file=str(tmp_path / "t.jsonl"))


def test_decorator_rejects_non_callables():
    with pytest.raises(TypeError):
        jejak.tool("oops")


def test_current_handle_adds_usage_inside_decorated_function(tmp_path):
    import jejak
    from jejak import MemoryExporter, Pricing

    memory = MemoryExporter()
    jejak.configure(exporters=[memory], pricing=Pricing({"m": (1.0, 2.0)}))
    try:
        assert jejak.current() is None

        @jejak.llm
        def ask(prompt: str) -> str:
            jejak.current().set_usage(1000, 500, model="m").set_attribute("temperature", 0)
            return "hi"

        with jejak.trace("run"):
            ask("hello")
    finally:
        jejak.configure(file=str(tmp_path / "t.jsonl"))
    llm_span = next(s for s in memory.spans if s.kind == "llm")
    assert llm_span.model == "m" and llm_span.usage.input_tokens == 1000
    assert llm_span.cost == pytest.approx(0.002)
    assert llm_span.attributes == {"temperature": 0}
