import json

import httpx
import openai
import pytest

from rb_lantern.integrations.openai import instrument


def completion(content=None, tool_calls=None, model="model-x-2026", prompt=12, completion_tokens=5):
    message = {"role": "assistant", "content": content}
    if tool_calls:
        message["tool_calls"] = tool_calls
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 0,
        "model": model,
        "choices": [{"index": 0, "message": message, "finish_reason": "tool_calls" if tool_calls else "stop"}],
        "usage": {"prompt_tokens": prompt, "completion_tokens": completion_tokens, "total_tokens": prompt + 5},
    }


def sse(chunks):
    body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
    return httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})


def chunk(delta=None, finish=None, usage=None):
    c = {"id": "c", "object": "chat.completion.chunk", "created": 0, "model": "model-x", "choices": []}
    if delta is not None or finish is not None:
        c["choices"] = [{"index": 0, "delta": delta or {}, "finish_reason": finish}]
    if usage:
        c["usage"] = usage
    return c


STREAM = [
    chunk({"role": "assistant", "content": ""}),
    chunk({"content": "Hel"}),
    chunk({"content": "lo"}),
    chunk(finish="stop"),
    chunk(usage={"prompt_tokens": 7, "completion_tokens": 2, "total_tokens": 9}),
]


def make_client(handler, cls=openai.OpenAI):
    if cls is openai.OpenAI:
        http = httpx.Client(transport=httpx.MockTransport(handler))
    else:
        http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return cls(api_key="sk-test", base_url="http://llm.test/v1", http_client=http, max_retries=0)


MESSAGES = [{"role": "user", "content": "hi"}]


def test_records_a_completion(tracer, memory):
    client = instrument(make_client(lambda req: httpx.Response(200, json=completion("Hello!"))), tracer)
    with tracer.trace("run"):
        reply = client.chat.completions.create(model="model-x", messages=MESSAGES, temperature=0.2)
    assert reply.choices[0].message.content == "Hello!"
    llm = memory.spans[0]
    assert llm.kind == "llm" and llm.name == "chat"
    assert llm.model == "model-x-2026"
    assert llm.input == MESSAGES
    assert llm.output == "Hello!"
    assert llm.attributes == {"temperature": 0.2, "finish_reason": "stop"}
    assert (llm.usage.input_tokens, llm.usage.output_tokens) == (12, 5)
    assert llm.parent_id == memory.spans[1].span_id


def test_left_out_parameters_are_not_recorded(tracer, memory):
    # Regression: NOT_GIVEN and omit were recorded as the strings "NOT_GIVEN" and "<openai.Omit object ...>".
    client = instrument(make_client(lambda req: httpx.Response(200, json=completion("Hello!"))), tracer)
    client.chat.completions.create(
        model="model-x", messages=MESSAGES, temperature=openai.NOT_GIVEN, seed=openai.omit, top_p=0.5
    )
    assert memory.spans[0].attributes == {"top_p": 0.5, "finish_reason": "stop"}


def test_records_tool_calls(tracer, memory):
    calls = [{"id": "call_1", "type": "function", "function": {"name": "lookup_order", "arguments": '{"id":"A-1"}'}}]
    client = instrument(make_client(lambda req: httpx.Response(200, json=completion(tool_calls=calls))), tracer)
    tools = [{"type": "function", "function": {"name": "lookup_order", "parameters": {"type": "object"}}}]
    client.chat.completions.create(model="model-x", messages=MESSAGES, tools=tools)
    llm = memory.spans[0]
    assert llm.output == {"tool_calls": [{"name": "lookup_order", "arguments": '{"id":"A-1"}'}]}
    assert llm.attributes["tools"] == ["lookup_order"]
    assert llm.attributes["finish_reason"] == "tool_calls"


def test_failed_calls_are_errors(tracer, memory):
    client = instrument(make_client(lambda req: httpx.Response(500, json={"error": {"message": "overloaded"}})), tracer)
    with pytest.raises(openai.InternalServerError):
        client.chat.completions.create(model="model-x", messages=MESSAGES)
    llm = memory.spans[0]
    assert llm.status == "error"
    assert llm.error["type"] == "InternalServerError"


def test_api_key_never_lands_in_the_trace(tracer, memory):
    client = instrument(make_client(lambda req: httpx.Response(200, json=completion("ok"))), tracer)
    client.chat.completions.create(model="model-x", messages=MESSAGES)
    assert "sk-test" not in json.dumps(memory.spans[0].to_dict())


def test_streams_are_reassembled(tracer, memory):
    client = instrument(make_client(lambda req: sse(STREAM)), tracer)
    stream = client.chat.completions.create(model="model-x", messages=MESSAGES, stream=True)
    assert memory.spans == []  # still open while the caller reads
    text = "".join(c.choices[0].delta.content or "" for c in stream if c.choices)
    assert text == "Hello"
    llm = memory.spans[0]
    assert llm.output == "Hello"
    assert llm.attributes["stream"] is True
    assert (llm.usage.input_tokens, llm.usage.output_tokens) == (7, 2)


def test_stream_closed_early_still_finishes(tracer, memory):
    client = instrument(make_client(lambda req: sse(STREAM)), tracer)
    stream = client.chat.completions.create(model="model-x", messages=MESSAGES, stream=True)
    for i, _ in enumerate(stream):
        if i == 1:
            break
    stream.close()
    assert len(memory.spans) == 1
    assert memory.spans[0].status == "ok"
    assert memory.spans[0].output == "Hel"


REFUND_START = {"name": "refund", "arguments": ""}


def test_streamed_tool_calls(tracer, memory):
    chunks = [
        chunk({"tool_calls": [{"index": 0, "id": "c1", "type": "function", "function": REFUND_START}]}),
        chunk({"tool_calls": [{"index": 0, "function": {"arguments": '{"amount":'}}]}),
        chunk({"tool_calls": [{"index": 0, "function": {"arguments": " 10}"}}]}),
        chunk(finish="tool_calls"),
    ]
    client = instrument(make_client(lambda req: sse(chunks)), tracer)
    list(client.chat.completions.create(model="model-x", messages=MESSAGES, stream=True))
    assert memory.spans[0].output == {"tool_calls": [{"name": "refund", "arguments": '{"amount": 10}'}]}


def test_stream_with_several_choices_records_the_first(tracer, memory):
    # Regression: with n=2 the two choices' text was run together into one output.
    def choice(index, content=None, finish=None):
        c = chunk()
        c["choices"] = [{"index": index, "delta": {"content": content} if content else {}, "finish_reason": finish}]
        return c

    chunks = [choice(0, "Hel"), choice(1, "Bon"), choice(0, "lo"), choice(1, "jour"), choice(0, finish="stop")]
    chunks.append(choice(1, finish="length"))
    client = instrument(make_client(lambda req: sse(chunks)), tracer)
    list(client.chat.completions.create(model="model-x", messages=MESSAGES, stream=True, n=2))
    assert memory.spans[0].output == "Hello"
    assert memory.spans[0].attributes["finish_reason"] == "stop"


async def test_async_client(tracer, memory):
    client = instrument(
        make_client(lambda req: httpx.Response(200, json=completion("async hi")), openai.AsyncOpenAI), tracer
    )
    reply = await client.chat.completions.create(model="model-x", messages=MESSAGES)
    assert reply.choices[0].message.content == "async hi"
    assert memory.spans[0].output == "async hi"


async def test_async_stream(tracer, memory):
    client = instrument(make_client(lambda req: sse(STREAM), openai.AsyncOpenAI), tracer)
    stream = await client.chat.completions.create(model="model-x", messages=MESSAGES, stream=True)
    parts = [c.choices[0].delta.content async for c in stream if c.choices]
    assert "".join(p or "" for p in parts) == "Hello"
    assert memory.spans[0].output == "Hello"


def test_raw_responses_pass_through_unrecorded(tracer, memory):
    # Regression: with_raw_response left an empty span, and a raw stream response came back wrapped.
    client = instrument(make_client(lambda req: httpx.Response(200, json=completion("Hello!"))), tracer)
    raw = client.chat.completions.with_raw_response.create(model="model-x", messages=MESSAGES)
    assert isinstance(raw, openai._legacy_response.LegacyAPIResponse)
    assert raw.parse().choices[0].message.content == "Hello!"

    client = instrument(make_client(lambda req: sse(STREAM)), tracer)
    raw = client.chat.completions.with_raw_response.create(model="model-x", messages=MESSAGES, stream=True)
    assert isinstance(raw, openai._legacy_response.LegacyAPIResponse)
    assert isinstance(raw.parse(), openai.Stream)
    with client.chat.completions.with_streaming_response.create(model="model-x", messages=MESSAGES) as response:
        assert isinstance(response, openai._response.APIResponse)
    assert memory.spans == []


def test_instrumenting_twice_records_once(tracer, memory):
    client = make_client(lambda req: httpx.Response(200, json=completion("x")))
    instrument(instrument(client, tracer), tracer)
    client.chat.completions.create(model="model-x", messages=MESSAGES)
    assert len(memory.spans) == 1


def test_stream_read_with_next(tracer, memory):
    # Regression: the wrapper had no __next__, so next(stream) raised TypeError.
    client = instrument(make_client(lambda req: sse(STREAM)), tracer)
    stream = client.chat.completions.create(model="model-x", messages=MESSAGES, stream=True)
    first = next(stream)
    assert first.choices[0].delta.role == "assistant"
    rest = list(stream)
    assert len(rest) == len(STREAM) - 1
    assert memory.spans[0].output == "Hello"
    assert memory.spans[0].attributes["finish_reason"] == "stop"


def test_stream_dropped_half_read_is_finished_and_marked(tracer, memory):
    import gc

    client = instrument(make_client(lambda req: sse(STREAM)), tracer)
    stream = client.chat.completions.create(model="model-x", messages=MESSAGES, stream=True)
    next(stream)
    next(stream)
    del stream
    gc.collect()
    assert len(memory.spans) == 1
    assert memory.spans[0].output == "Hel"
    assert memory.spans[0].attributes["incomplete"] is True


def test_break_ends_the_span_right_away(tracer, memory):
    client = instrument(make_client(lambda req: sse(STREAM)), tracer)
    stream = client.chat.completions.create(model="model-x", messages=MESSAGES, stream=True)
    for _ in stream:
        break
    assert len(memory.spans) == 1 and memory.spans[0].attributes["incomplete"] is True


def test_error_mid_stream_is_recorded(tracer, memory):
    def handler(req):
        body = f"data: {json.dumps(STREAM[1])}\n\n" + 'data: {"error": {"message": "overloaded"}}\n\n'
        return httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})

    client = instrument(make_client(handler), tracer)
    stream = client.chat.completions.create(model="model-x", messages=MESSAGES, stream=True)
    with pytest.raises(openai.APIError):
        for _ in stream:
            pass
    span = memory.spans[0]
    assert span.status == "error" and span.output == "Hel"
    assert "incomplete" not in span.attributes


def test_stream_as_context_manager(tracer, memory):
    client = instrument(make_client(lambda req: sse(STREAM)), tracer)
    with client.chat.completions.create(model="model-x", messages=MESSAGES, stream=True) as stream:
        next(stream)
    assert len(memory.spans) == 1 and memory.spans[0].status == "ok"


async def test_async_stream_anext_and_close(tracer, memory):
    client = instrument(make_client(lambda req: sse(STREAM), openai.AsyncOpenAI), tracer)
    stream = await client.chat.completions.create(model="model-x", messages=MESSAGES, stream=True)
    await anext(stream)
    await anext(stream)
    async with stream:
        pass
    assert memory.spans[0].output == "Hel" and memory.spans[0].attributes["incomplete"] is True


async def test_async_failure_before_any_chunk(tracer, memory):
    client = instrument(
        make_client(lambda req: httpx.Response(500, json={"error": {"message": "down"}}), openai.AsyncOpenAI), tracer
    )
    with pytest.raises(openai.InternalServerError):
        await client.chat.completions.create(model="model-x", messages=MESSAGES)
    assert memory.spans[0].status == "error"


def test_usage_only_chunk_and_pricing(memory, clock):
    from rb_lantern import Pricing, Tracer

    tracer = Tracer([memory], clock=clock, pricing=Pricing({"model-x": (1.0, 2.0)}))
    client = instrument(make_client(lambda req: sse(STREAM)), tracer)
    list(client.chat.completions.create(model="model-x", messages=MESSAGES, stream=True))
    assert memory.spans[0].cost == pytest.approx((7 * 1.0 + 2 * 2.0) / 1e6)


def test_instrument_uses_the_default_or_a_factory(tmp_path):
    import rb_lantern as lantern
    from rb_lantern import MemoryExporter

    memory = MemoryExporter()
    lantern.configure(exporters=[memory])
    try:
        client = instrument(make_client(lambda req: httpx.Response(200, json=completion("hi"))))
        client.chat.completions.create(model="model-x", messages=MESSAGES)
        other = MemoryExporter()
        factory_client = instrument(
            make_client(lambda req: httpx.Response(200, json=completion("hi"))), lambda: lantern.Tracer([other])
        )
        factory_client.chat.completions.create(
            model="model-x", messages=MESSAGES, tools=[{"type": "function", "function": {"name": "refund"}}], seed=1
        )
    finally:
        lantern.configure(file=str(tmp_path / "t.jsonl"))
    assert len(memory.spans) == 1 and len(other.spans) == 1
    assert other.spans[0].attributes == {"tools": ["refund"], "seed": 1, "finish_reason": "stop"}
