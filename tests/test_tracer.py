import asyncio
import contextvars
import threading

import pytest

import rb_lantern as lantern
from rb_lantern import MemoryExporter, Pricing, Tracer, current_span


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

    @lantern.tool
    def lookup(order_id: str) -> dict:
        return {"id": order_id, "status": "shipped"}

    @lantern.llm(name="draft-reply")
    async def draft(text: str) -> str:
        return text.upper()

    # configure() after decorating still applies, because the tracer is looked up per call.
    lantern.configure(exporters=[memory])
    try:
        with lantern.trace("support"):
            lookup("A-1")
        spans = {s.name: s for s in memory.spans}
        assert spans["test_module_helpers_follow_configure.<locals>.lookup"].kind == "tool"
        assert spans["support"].kind == "agent"
        assert asyncio.run(draft("ok")) == "OK"
        assert memory.spans[-1].name == "draft-reply"
        assert memory.spans[-1].kind == "llm"
    finally:
        lantern.configure(file=str(tmp_path / "t.jsonl"))


def test_decorator_rejects_non_callables():
    with pytest.raises(TypeError):
        lantern.tool("oops")


def test_current_handle_adds_usage_inside_decorated_function(tmp_path):
    import rb_lantern as lantern
    from rb_lantern import MemoryExporter, Pricing

    memory = MemoryExporter()
    lantern.configure(exporters=[memory], pricing=Pricing({"m": (1.0, 2.0)}))
    try:
        assert lantern.current() is None

        @lantern.llm
        def ask(prompt: str) -> str:
            lantern.current().set_usage(1000, 500, model="m").set_attribute("temperature", 0)
            return "hi"

        with lantern.trace("run"):
            ask("hello")
    finally:
        lantern.configure(file=str(tmp_path / "t.jsonl"))
    llm_span = next(s for s in memory.spans if s.kind == "llm")
    assert llm_span.model == "m" and llm_span.usage.input_tokens == 1000
    assert llm_span.cost == pytest.approx(0.002)
    assert llm_span.attributes == {"temperature": 0}


def test_current_uses_the_tracer_that_opened_the_span(memory, tmp_path):
    # Regression: lantern.current() used the default tracer, so a custom tracer's redaction was skipped.
    custom = Tracer([memory], redact={"ssn"})
    lantern.configure(file=str(tmp_path / "default.jsonl"))
    with custom.span("lookup"):
        lantern.current().set_output({"ssn": "123-45-6789"}).set_attribute("ssn", "123-45-6789")
    span = memory.spans[0]
    assert span.output == {"ssn": "[redacted]"}
    assert span.attributes == {"ssn": "[redacted]"}
    assert not (tmp_path / "default.jsonl").exists()


def test_attribute_keys_are_redacted(tracer, memory):
    # Regression: set_attribute("api_key", ...) stored the value as is.
    with tracer.span("call", attributes={"OPENAI_API_KEY": "abc"}) as s:
        s.set_attribute("refresh_token", "abc").set_attribute("max_tokens", 100)
    assert memory.spans[0].attributes == {
        "OPENAI_API_KEY": "[redacted]",
        "refresh_token": "[redacted]",
        "max_tokens": 100,
    }


def test_error_messages_are_scrubbed(tracer, memory):
    with pytest.raises(PermissionError), tracer.span("call"):
        raise PermissionError("Incorrect API key provided: sk-proj-abcdefghijklmnopqrstuvwxyz")
    assert memory.spans[0].error == {"type": "PermissionError", "message": "Incorrect API key provided: [redacted]"}


def test_ending_twice_exports_once(tracer, memory):
    # Regression: end() after the with-block (or twice) wrote the span twice.
    with tracer.span("run") as s:
        pass
    s.end()
    s.end(RuntimeError("late"))
    assert len(memory.spans) == 1
    assert memory.spans[0].status == "ok"


def test_exit_in_another_context_keeps_that_contexts_span(tracer):
    # Regression: leaving a span in a different context cleared whatever span was current there.
    inner = tracer.span("inner")
    with tracer.span("outer") as outer:
        contextvars.copy_context().run(inner.__enter__)
        inner.__exit__(None, None, None)
        assert lantern.current_span() is outer.span


def test_sync_generators_stay_open_while_iterated(tracer, memory, clock):
    @tracer.wrap(kind="retrieval")
    def pages(n: int):
        for i in range(n):
            assert current_span().name.endswith("pages")
            with tracer.span(f"fetch-{i}"):
                clock.tick(1)
            yield i
        return "done"

    with tracer.trace("run"):
        seen = []
        for page in pages(3):
            # Between items the caller's own span is current, not the generator's.
            assert current_span().name == "run"
            seen.append(page)
    assert seen == [0, 1, 2]
    spans = {s.name.rsplit(".", 1)[-1]: s for s in memory.spans}
    gen = spans["pages"]
    assert gen.duration == 3 and gen.output == "done" and gen.attributes["yielded"] == 3
    assert spans["fetch-0"].parent_id == gen.span_id
    assert gen.parent_id == spans["run"].span_id


def test_generator_closed_early_and_failing_generators(tracer, memory):
    @tracer.wrap
    def numbers():
        yield 1
        yield 2
        raise ValueError("boom")

    gen = numbers()
    assert next(gen) == 1
    gen.close()
    assert memory.spans[-1].status == "ok" and memory.spans[-1].output == [1]

    with pytest.raises(ValueError):
        list(numbers())
    assert memory.spans[-1].status == "error" and memory.spans[-1].output == [1, 2]


def test_generator_send_and_throw_pass_through(tracer, memory):
    @tracer.wrap
    def echo():
        received = []
        while True:
            try:
                value = yield len(received)
            except KeyError:
                received.append("caught")
                continue
            if value is None:
                return received
            received.append(value)

    gen = echo()
    assert next(gen) == 0
    assert gen.send("a") == 1
    assert gen.throw(KeyError()) == 2
    with pytest.raises(StopIteration) as stop:
        gen.send(None)
    assert stop.value.value == ["a", "caught"]
    assert memory.spans[-1].output == ["a", "caught"]


async def test_async_generators_stay_open_while_iterated(tracer, memory):
    @tracer.wrap(kind="llm")
    async def stream_tokens(prompt: str):
        for word in prompt.split():
            await asyncio.sleep(0)
            assert current_span().name.endswith("stream_tokens")
            yield word

    with tracer.trace("run"):
        words = [w async for w in stream_tokens("a b c")]
        assert current_span().name == "run"
    assert words == ["a", "b", "c"]
    gen = next(s for s in memory.spans if s.kind == "llm")
    assert gen.output == ["a", "b", "c"] and gen.status == "ok"

    agen = stream_tokens("x y")
    assert await agen.__anext__() == "x"
    await agen.aclose()
    assert memory.spans[-1].output == ["x"]


async def test_failing_async_generator_is_an_error(tracer, memory):
    @tracer.wrap
    async def broken():
        yield 1
        raise RuntimeError("stream died")

    with pytest.raises(RuntimeError):
        async for _ in broken():
            pass
    assert memory.spans[-1].error["type"] == "RuntimeError"


def test_thread_pools_follow_with_a_copied_context(tracer, memory):
    from concurrent.futures import ThreadPoolExecutor

    @tracer.wrap(kind="tool")
    def work(i: int) -> int:
        return i * 2

    with tracer.trace("run") as run, ThreadPoolExecutor(2) as pool:
        futures = [pool.submit(contextvars.copy_context().run, work, i) for i in range(3)]
        assert [f.result() for f in futures] == [0, 2, 4]
    assert all(s.trace_id == run.trace_id for s in memory.spans)


def test_configure_without_a_file_uses_lantern_file(tmp_path, monkeypatch):
    # Regression: configure() ignored $LANTERN_FILE and always wrote to .lantern/traces.jsonl.
    target = tmp_path / "env.jsonl"
    monkeypatch.setenv("LANTERN_FILE", str(target))
    tracer = lantern.configure()
    try:
        with lantern.trace("run"):
            pass
        assert tracer.exporters[0].path == target
        assert target.exists()
    finally:
        lantern.configure(file=str(tmp_path / "t.jsonl"))


def test_configure_with_console_and_a_price_file(tmp_path, capsys):
    prices = tmp_path / "prices.toml"
    prices.write_text("[models.m]\ninput = 1\noutput = 2\n")
    tracer = lantern.configure(file=str(tmp_path / "t.jsonl"), console=True, pricing=str(prices))
    with lantern.trace("run"), lantern.span("ask", "llm") as s:
        s.set_usage(1000, 1000, model="m")
    assert tracer.pricing.lookup("m") is not None
    assert "└─ ✓ ask  llm m" in capsys.readouterr().err
    lantern.configure(file=str(tmp_path / "t.jsonl"))


def test_python_dash_m_runs_the_cli():
    import subprocess
    import sys

    result = subprocess.run(
        [sys.executable, "-m", "rb_lantern", "--version"], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == f"lantern {lantern.__version__}"
