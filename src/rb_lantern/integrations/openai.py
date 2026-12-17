"""Records chat completion calls made with the ``openai`` client (or any OpenAI-compatible server).

from openai import OpenAI
from rb_lantern.integrations.openai import instrument

client = instrument(OpenAI())
"""

from __future__ import annotations

import contextlib
import functools
import inspect
from collections.abc import AsyncIterator, Callable, Iterator
from typing import Any

from ..tracer import SpanHandle, Tracer

_MARK = "__lantern_instrumented__"
# Set by the client's with_raw_response and with_streaming_response, which return the HTTP response.
_RAW_RESPONSE_HEADER = "x-stainless-raw-response"
_PARAMS = ("temperature", "top_p", "max_tokens", "max_completion_tokens", "seed", "tool_choice", "reasoning_effort")


def instrument(client: Any, tracer: Tracer | Callable[[], Tracer] | None = None, name: str = "chat") -> Any:
    """Wraps ``client.chat.completions.create`` in place and returns the client. Safe to call twice."""
    if tracer is None:
        from .. import get_tracer

        get = get_tracer
    elif isinstance(tracer, Tracer):

        def get() -> Tracer:
            return tracer
    else:
        get = tracer

    completions = client.chat.completions
    original = completions.create
    if getattr(original, _MARK, False):
        return client

    # AsyncOpenAI's create() is a plain function that returns a coroutine, so look at what comes back
    # rather than at the function.
    @functools.wraps(original)
    def create(*args: Any, **kwargs: Any) -> Any:
        if _wants_raw_response(kwargs):
            # Not recorded: the caller gets an HTTP response to parse, and must get it unwrapped.
            return original(*args, **kwargs)
        handle = _open(get(), name, kwargs)
        try:
            result = original(*args, **kwargs)
        except BaseException as e:
            handle.end(e)
            raise
        if inspect.isawaitable(result):

            async def finish() -> Any:
                try:
                    value = await result
                except BaseException as e:
                    handle.end(e)
                    raise
                return _complete(handle, value, kwargs)

            return finish()
        return _complete(handle, result, kwargs)

    setattr(create, _MARK, True)
    completions.create = create
    return client


def _wants_raw_response(kwargs: dict[str, Any]) -> bool:
    headers = kwargs.get("extra_headers")
    return isinstance(headers, dict) and any(str(k).lower() == _RAW_RESPONSE_HEADER for k in headers)


def _omitted(value: Any) -> bool:
    """openai's ``NOT_GIVEN`` and ``omit`` stand in for a parameter that was left out."""
    kind = type(value)
    return kind.__name__ in ("NotGiven", "Omit") and kind.__module__.startswith("openai")


def _open(tracer: Tracer, name: str, kwargs: dict[str, Any]) -> SpanHandle:
    # The span is not made "current": nothing runs inside an HTTP call, and a stream outlives this frame.
    params: dict[str, Any] = {k: kwargs[k] for k in _PARAMS if k in kwargs and not _omitted(kwargs[k])}
    tools = kwargs.get("tools")
    if tools:
        params["tools"] = [t.get("function", {}).get("name", "?") if isinstance(t, dict) else str(t) for t in tools]
    if kwargs.get("stream"):
        params["stream"] = True
    return tracer.span(name, "llm", input=kwargs.get("messages"), attributes=params, model=kwargs.get("model"))


def _complete(handle: SpanHandle, result: Any, kwargs: dict[str, Any]) -> Any:
    if kwargs.get("stream"):
        return _AsyncStream(result, handle) if hasattr(result, "__aiter__") else _Stream(result, handle)
    _record(handle, result)
    handle.end()
    return result


def _get(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _message_output(message: Any) -> Any:
    content = _get(message, "content")
    calls = _get(message, "tool_calls") or []
    if not calls:
        return content
    out: dict[str, Any] = {"tool_calls": []}
    if content:
        out["content"] = content
    for call in calls:
        fn = _get(call, "function")
        out["tool_calls"].append({"name": _get(fn, "name"), "arguments": _get(fn, "arguments")})
    return out


def _record(handle: SpanHandle, response: Any) -> None:
    handle.set_model(_get(response, "model"))
    choices = _get(response, "choices") or []
    if choices:
        first = choices[0]
        handle.set_output(_message_output(_get(first, "message")))
        reason = _get(first, "finish_reason")
        if reason:
            handle.set_attribute("finish_reason", reason)
    usage = _get(response, "usage")
    if usage is not None:
        handle.set_usage(_get(usage, "prompt_tokens", 0), _get(usage, "completion_tokens", 0))


class _Accumulator:
    """Rebuilds the message from stream chunks so the span shows the whole reply."""

    def __init__(self, handle: SpanHandle) -> None:
        self.handle = handle
        self.text: list[str] = []
        self.tool_calls: dict[int, dict[str, str]] = {}
        self.finish_reason: str | None = None
        self.done = False

    def add(self, chunk: Any) -> None:
        self.handle.set_model(_get(chunk, "model"))
        usage = _get(chunk, "usage")
        if usage is not None:
            self.handle.set_usage(_get(usage, "prompt_tokens", 0), _get(usage, "completion_tokens", 0))
        for choice in _get(chunk, "choices") or []:
            # With n > 1 the choices arrive interleaved; record the first, as for a call without stream.
            if (_get(choice, "index") or 0) != 0:
                continue
            delta = _get(choice, "delta")
            if delta is not None:
                piece = _get(delta, "content")
                if piece:
                    self.text.append(piece)
                for call in _get(delta, "tool_calls") or []:
                    index = _get(call, "index", 0)
                    entry = self.tool_calls.setdefault(index, {"name": "", "arguments": ""})
                    fn = _get(call, "function")
                    if fn is not None:
                        entry["name"] += _get(fn, "name") or ""
                        entry["arguments"] += _get(fn, "arguments") or ""
            reason = _get(choice, "finish_reason")
            if reason:
                self.finish_reason = reason

    def finish(self, error: BaseException | None = None) -> None:
        if self.done:
            return
        self.done = True
        text = "".join(self.text)
        output: Any
        if self.tool_calls:
            output = {"tool_calls": [self.tool_calls[i] for i in sorted(self.tool_calls)]}
            if text:
                output["content"] = text
        else:
            output = text
        self.handle.set_output(output)
        if self.finish_reason:
            self.handle.set_attribute("finish_reason", self.finish_reason)
        elif error is None:
            # The caller stopped reading (or dropped the stream) before the model finished.
            self.handle.set_attribute("incomplete", True)
        self.handle.end(error)


class _Stream:
    """Passes chunks through unchanged and ends the span when the stream is used up, fails or closes.

    Supports ``for``, ``next()`` and ``with``. A stream dropped half-read is finished when it is
    garbage collected, marked ``incomplete``.
    """

    def __init__(self, inner: Any, handle: SpanHandle) -> None:
        self._inner = inner
        self._iterator: Iterator[Any] | None = None
        self._acc = _Accumulator(handle)

    def __next__(self) -> Any:
        try:
            if self._iterator is None:
                self._iterator = iter(self._inner)
            chunk = next(self._iterator)
        except StopIteration:
            self._acc.finish()
            raise
        except BaseException as e:
            self._acc.finish(e)
            raise
        self._acc.add(chunk)
        return chunk

    def __iter__(self) -> Iterator[Any]:
        # A generator, so that breaking out of a for loop closes it right away and ends the span.
        try:
            while True:
                try:
                    chunk = self.__next__()
                except StopIteration:
                    return
                yield chunk
        except GeneratorExit:
            self._acc.finish()
            raise

    def __enter__(self) -> _Stream:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        try:
            close = getattr(self._inner, "close", None)
            if close:
                close()
        finally:
            self._acc.finish()

    def __del__(self) -> None:
        acc = self.__dict__.get("_acc")
        if acc is not None and not acc.done:
            with contextlib.suppress(Exception):
                acc.finish()

    def __getattr__(self, item: str) -> Any:
        return getattr(self._inner, item)


class _AsyncStream:
    """The ``async`` counterpart of :class:`_Stream`: ``async for``, ``anext()`` and ``async with``."""

    def __init__(self, inner: Any, handle: SpanHandle) -> None:
        self._inner = inner
        self._iterator: AsyncIterator[Any] | None = None
        self._acc = _Accumulator(handle)

    async def __anext__(self) -> Any:
        try:
            if self._iterator is None:
                self._iterator = self._inner.__aiter__()
            chunk = await self._iterator.__anext__()
        except StopAsyncIteration:
            self._acc.finish()
            raise
        except BaseException as e:
            self._acc.finish(e)
            raise
        self._acc.add(chunk)
        return chunk

    async def __aiter__(self) -> AsyncIterator[Any]:
        try:
            while True:
                try:
                    chunk = await self.__anext__()
                except StopAsyncIteration:
                    return
                yield chunk
        except GeneratorExit:
            self._acc.finish()
            raise

    async def __aenter__(self) -> _AsyncStream:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.close()

    async def close(self) -> None:
        try:
            close = getattr(self._inner, "close", None)
            if close:
                result = close()
                if inspect.isawaitable(result):
                    await result
        finally:
            self._acc.finish()

    def __del__(self) -> None:
        acc = self.__dict__.get("_acc")
        if acc is not None and not acc.done:
            with contextlib.suppress(Exception):
                acc.finish()

    def __getattr__(self, item: str) -> Any:
        return getattr(self._inner, item)
