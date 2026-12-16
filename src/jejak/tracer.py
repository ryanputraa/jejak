"""Recording spans: context managers and decorators that nest on their own."""

from __future__ import annotations

import contextlib
import contextvars
import functools
import inspect
import os
import re
import secrets
import time
from collections.abc import AsyncGenerator, Callable, Generator, Iterable
from types import TracebackType
from typing import Any, TypeVar

from .exporters import Exporter, JsonlExporter
from .model import Span, Usage
from .pricing import Pricing
from .serialize import DEFAULT_REDACT, DEFAULT_SECRET_PATTERNS, REDACTED, Redactor, to_jsonable

F = TypeVar("F", bound=Callable[..., Any])

_current: contextvars.ContextVar[SpanHandle | None] = contextvars.ContextVar("jejak_current_span", default=None)

# Generators keep at most this many yielded items for the span's output.
_MAX_KEPT_ITEMS = 200


def _new_id(nbytes: int) -> str:
    return secrets.token_hex(nbytes)


def current_span() -> Span | None:
    """The innermost open span in this thread or task, if any."""
    handle = _current.get()
    return handle.span if handle is not None else None


def current_handle() -> SpanHandle | None:
    """A handle on the innermost open span, bound to the tracer that opened it."""
    return _current.get()


class SpanHandle:
    """What ``with tracer.span(...) as s`` gives you. Works with ``async with`` too."""

    def __init__(self, tracer: Tracer, span: Span, new_trace: bool) -> None:
        self._tracer = tracer
        self.span = span
        self.new_trace = new_trace
        self._token: contextvars.Token[SpanHandle | None] | None = None
        self._previous: SpanHandle | None = None

    # recording -----------------------------------------------------------

    def set_output(self, value: Any) -> SpanHandle:
        self.span.output = self._tracer._payload(value)
        return self

    def set_input(self, value: Any) -> SpanHandle:
        self.span.input = self._tracer._payload(value)
        return self

    def set_attribute(self, key: str, value: Any) -> SpanHandle:
        key = str(key)
        if self._tracer.redactor.is_secret_key(key):
            self.span.attributes[key] = REDACTED
        else:
            self.span.attributes[key] = self._tracer._payload(value)
        return self

    def set_model(self, model: str | None) -> SpanHandle:
        if model:
            self.span.model = str(model)
        return self

    def set_usage(self, input_tokens: int = 0, output_tokens: int = 0, model: str | None = None) -> SpanHandle:
        self.set_model(model)
        self.span.usage = Usage(int(input_tokens or 0), int(output_tokens or 0))
        return self

    def record_error(self, error: BaseException | str) -> SpanHandle:
        self.span.status = "error"
        if isinstance(error, BaseException):
            kind, message = type(error).__name__, str(error)
        else:
            kind, message = "Error", str(error)
        # Error messages quote whatever failed, sometimes a key; scrub them like any other text.
        self.span.error = {"type": kind, "message": self._tracer.redactor.scrub(message)[:2000]}
        return self

    def end(self, error: BaseException | None = None) -> None:
        """Finishes a span that was never entered with ``with``, e.g. one that outlives a call (a stream).

        Ending a span a second time does nothing.
        """
        if error is not None and self.span.end is None:
            self.record_error(error)
        self._tracer._finish(self.span)

    @property
    def trace_id(self) -> str:
        return self.span.trace_id

    # context management --------------------------------------------------

    def __enter__(self) -> SpanHandle:
        self._previous = _current.get()
        self._token = _current.set(self)
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> bool:
        if exc is not None and not isinstance(exc, GeneratorExit):
            self.record_error(exc)
        if self._token is not None:
            try:
                _current.reset(self._token)
            except (ValueError, RuntimeError):
                # Exited in another context than it was entered in (e.g. a generator closed elsewhere).
                # Undo only our own mark there, and never clear a span that belongs to that context.
                if _current.get() is self:
                    _current.set(self._previous)
            self._token = None
        self._tracer._finish(self.span)
        return False

    async def __aenter__(self) -> SpanHandle:
        return self.__enter__()

    async def __aexit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> bool:
        return self.__exit__(exc_type, exc, tb)


class Tracer:
    """Creates spans and hands finished ones to the exporters.

    Args:
        exporters: where spans go. Defaults to ``.jejak/traces.jsonl`` (or ``$JEJAK_FILE``).
        pricing: token prices, used to fill in ``cost`` on spans that report usage.
        redact: key names whose values are replaced with ``[redacted]`` in inputs, outputs and attributes.
        redact_patterns: regular expressions for secrets inside any text, such as API keys in an error.
        max_chars: longer strings are cut, so one huge prompt doesn't bloat the trace file.
        enabled: when false, spans still run your code but nothing is recorded.
    """

    def __init__(
        self,
        exporters: Iterable[Exporter] | None = None,
        *,
        pricing: Pricing | None = None,
        redact: Iterable[str] = DEFAULT_REDACT,
        redact_patterns: Iterable[re.Pattern[str] | str] = DEFAULT_SECRET_PATTERNS,
        max_chars: int = 10_000,
        enabled: bool = True,
        clock: Callable[[], float] = time.time,
    ) -> None:
        if exporters is None:
            exporters = [JsonlExporter(os.environ.get("JEJAK_FILE", ".jejak/traces.jsonl"))]
        self.exporters = list(exporters)
        self.pricing = pricing or Pricing()
        self.redactor = Redactor(redact, redact_patterns)
        self.max_chars = max_chars
        self.enabled = enabled
        self.clock = clock

    def _payload(self, value: Any) -> Any:
        if not self.enabled:
            return None
        return to_jsonable(value, max_chars=self.max_chars, redact=self.redactor)

    def span(
        self,
        name: str,
        kind: str = "custom",
        *,
        input: Any = None,
        attributes: dict[str, Any] | None = None,
        model: str | None = None,
        new_trace: bool = False,
    ) -> SpanHandle:
        """Opens a span under the current one, or starts a trace if there is none (or ``new_trace``)."""
        current = None if new_trace else _current.get()
        parent = current.span if current is not None else None
        span = Span(
            trace_id=parent.trace_id if parent else _new_id(16),
            span_id=_new_id(8),
            parent_id=parent.span_id if parent else None,
            name=name,
            kind=kind,
            start=self.clock(),
            model=model,
        )
        handle = SpanHandle(self, span, parent is None)
        if input is not None:
            handle.set_input(input)
        for key, value in (attributes or {}).items():
            handle.set_attribute(key, value)
        return handle

    def trace(self, name: str, kind: str = "agent", **kwargs: Any) -> SpanHandle:
        """A span that always starts a new trace: one per agent run or request."""
        return self.span(name, kind, new_trace=True, **kwargs)

    def wrap(
        self,
        func: Callable[..., Any] | None = None,
        *,
        name: str | None = None,
        kind: str = "custom",
        capture_input: bool = True,
        capture_output: bool = True,
    ) -> Any:
        """Decorator that records each call of a function as a span.

        Works on plain and ``async`` functions, and on generators, whose span stays open while they are
        iterated.
        """

        def decorate(fn: F) -> F:
            return wrap_function(
                fn, lambda: self, name=name, kind=kind, capture_input=capture_input, capture_output=capture_output
            )

        return decorate(func) if func is not None else decorate

    def _finish(self, span: Span) -> None:
        if span.end is not None:
            return
        span.end = self.clock()
        if span.cost is None and span.usage is not None:
            span.cost = self.pricing.cost(span.model, span.usage.input_tokens, span.usage.output_tokens)
        if not self.enabled:
            return
        for exporter in self.exporters:
            # Tracing must never break the traced program.
            with contextlib.suppress(Exception):
                exporter.export(span)


class _Items:
    """What a traced generator yielded: the first items, and how many there were."""

    def __init__(self) -> None:
        self.kept: list[Any] = []
        self.count = 0

    def add(self, item: Any) -> None:
        self.count += 1
        if len(self.kept) < _MAX_KEPT_ITEMS:
            self.kept.append(item)

    def finish(self, handle: SpanHandle, returned: Any, capture_output: bool) -> None:
        handle.set_attribute("yielded", self.count)
        if capture_output:
            handle.set_output(returned if returned is not None else self.kept)


def wrap_function(
    fn: F,
    tracer: Callable[[], Tracer],
    *,
    name: str | None = None,
    kind: str = "custom",
    capture_input: bool = True,
    capture_output: bool = True,
) -> F:
    """Wraps ``fn`` so each call is a span. ``tracer`` is looked up per call, so reconfiguring takes effect."""
    span_name = name or fn.__qualname__
    signature = inspect.signature(fn)

    def open_span(args: tuple[Any, ...], kwargs: dict[str, Any]) -> SpanHandle:
        return tracer().span(span_name, kind, input=inputs(args, kwargs))

    def inputs(args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
        if not capture_input:
            return None
        try:
            bound = signature.bind_partial(*args, **kwargs)
        except TypeError:
            return {"args": args, "kwargs": kwargs}
        return {k: v for k, v in bound.arguments.items() if k not in ("self", "cls")}

    if inspect.isasyncgenfunction(fn):

        @functools.wraps(fn)
        async def async_gen_wrapper(*args: Any, **kwargs: Any) -> AsyncGenerator[Any, Any]:
            handle = open_span(args, kwargs)
            items = _Items()
            agen = fn(*args, **kwargs)
            sent: Any = None
            thrown: BaseException | None = None
            try:
                while True:
                    # The span is current only while the generator's own code runs, never between items.
                    token = _current.set(handle)
                    try:
                        item = await (agen.athrow(thrown) if thrown is not None else agen.asend(sent))
                    except StopAsyncIteration:
                        break
                    finally:
                        _current.reset(token)
                    items.add(item)
                    try:
                        sent, thrown = (yield item), None
                    except GeneratorExit:
                        raise
                    except BaseException as e:  # noqa: BLE001 - passed on into the generator
                        sent, thrown = None, e
            except GeneratorExit:
                # The caller stopped early: close the inner generator and keep what it produced.
                token = _current.set(handle)
                try:
                    await agen.aclose()
                finally:
                    _current.reset(token)
                items.finish(handle, None, capture_output)
                handle.end()
                raise
            except BaseException as e:
                items.finish(handle, None, capture_output)
                handle.end(e)
                raise
            items.finish(handle, None, capture_output)
            handle.end()

        return async_gen_wrapper  # type: ignore[return-value]

    if inspect.isgeneratorfunction(fn):

        @functools.wraps(fn)
        def gen_wrapper(*args: Any, **kwargs: Any) -> Generator[Any, Any, Any]:
            handle = open_span(args, kwargs)
            items = _Items()
            gen = fn(*args, **kwargs)
            sent: Any = None
            thrown: BaseException | None = None
            try:
                while True:
                    token = _current.set(handle)
                    try:
                        item = gen.throw(thrown) if thrown is not None else gen.send(sent)
                    except StopIteration as stop:
                        returned = stop.value
                        break
                    finally:
                        _current.reset(token)
                    items.add(item)
                    try:
                        sent, thrown = (yield item), None
                    except GeneratorExit:
                        raise
                    except BaseException as e:  # noqa: BLE001 - passed on into the generator
                        sent, thrown = None, e
            except GeneratorExit:
                token = _current.set(handle)
                try:
                    gen.close()
                finally:
                    _current.reset(token)
                items.finish(handle, None, capture_output)
                handle.end()
                raise
            except BaseException as e:
                items.finish(handle, None, capture_output)
                handle.end(e)
                raise
            items.finish(handle, returned, capture_output)
            handle.end()
            return returned

        return gen_wrapper  # type: ignore[return-value]

    if inspect.iscoroutinefunction(fn):

        @functools.wraps(fn)
        async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
            with open_span(args, kwargs) as s:
                result = await fn(*args, **kwargs)
                if capture_output:
                    s.set_output(result)
                return result

        return async_wrapper  # type: ignore[return-value]

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        with open_span(args, kwargs) as s:
            result = fn(*args, **kwargs)
            if capture_output:
                s.set_output(result)
            return result

    return wrapper  # type: ignore[return-value]
