"""Recording spans: context managers and decorators that nest on their own."""

from __future__ import annotations

import contextlib
import contextvars
import functools
import inspect
import os
import secrets
import time
from collections.abc import Callable, Iterable
from typing import Any, TypeVar

from .exporters import Exporter, JsonlExporter
from .model import Span, Usage
from .pricing import Pricing
from .serialize import DEFAULT_REDACT, to_jsonable

F = TypeVar("F", bound=Callable[..., Any])

_current: contextvars.ContextVar[Span | None] = contextvars.ContextVar("jejak_current_span", default=None)


def _new_id(nbytes: int) -> str:
    return secrets.token_hex(nbytes)


def current_span() -> Span | None:
    """The innermost open span in this thread or task, if any."""
    return _current.get()


class SpanHandle:
    """What ``with tracer.span(...) as s`` gives you. Works with ``async with`` too."""

    def __init__(self, tracer: Tracer, span: Span, new_trace: bool) -> None:
        self._tracer = tracer
        self.span = span
        self._new_trace = new_trace
        self._token: contextvars.Token[Span | None] | None = None

    # recording -----------------------------------------------------------

    def set_output(self, value: Any) -> SpanHandle:
        self.span.output = self._tracer._payload(value)
        return self

    def set_input(self, value: Any) -> SpanHandle:
        self.span.input = self._tracer._payload(value)
        return self

    def set_attribute(self, key: str, value: Any) -> SpanHandle:
        self.span.attributes[key] = self._tracer._payload(value)
        return self

    def set_model(self, model: str | None) -> SpanHandle:
        if model:
            self.span.model = model
        return self

    def set_usage(self, input_tokens: int = 0, output_tokens: int = 0, model: str | None = None) -> SpanHandle:
        self.set_model(model)
        self.span.usage = Usage(int(input_tokens or 0), int(output_tokens or 0))
        return self

    def record_error(self, error: BaseException | str) -> SpanHandle:
        self.span.status = "error"
        if isinstance(error, BaseException):
            self.span.error = {"type": type(error).__name__, "message": str(error)[:2000]}
        else:
            self.span.error = {"type": "Error", "message": error[:2000]}
        return self

    def end(self, error: BaseException | None = None) -> None:
        """Finishes a span that was never entered with ``with``, e.g. one that outlives a call (a stream)."""
        if error is not None:
            self.record_error(error)
        self._tracer._finish(self.span)

    @property
    def trace_id(self) -> str:
        return self.span.trace_id

    # context management --------------------------------------------------

    def __enter__(self) -> SpanHandle:
        self._token = _current.set(self.span)
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        if exc is not None and not isinstance(exc, GeneratorExit):
            self.record_error(exc)
        if self._token is not None:
            try:
                _current.reset(self._token)
            except ValueError:
                # Exited in a different context (e.g. a generator finished elsewhere); just clear it.
                _current.set(None)
        self._tracer._finish(self.span)
        return False

    async def __aenter__(self) -> SpanHandle:
        return self.__enter__()

    async def __aexit__(self, exc_type, exc, tb) -> bool:
        return self.__exit__(exc_type, exc, tb)


class Tracer:
    """Creates spans and hands finished ones to the exporters.

    Args:
        exporters: where spans go. Defaults to ``.jejak/traces.jsonl`` (or ``$JEJAK_FILE``).
        pricing: token prices, used to fill in ``cost`` on spans that report usage.
        redact: dictionary keys whose values are replaced with ``[redacted]`` in inputs and outputs.
        max_chars: longer strings are cut, so one huge prompt doesn't bloat the trace file.
        enabled: when false, spans still run your code but nothing is recorded.
    """

    def __init__(
        self,
        exporters: Iterable[Exporter] | None = None,
        *,
        pricing: Pricing | None = None,
        redact: Iterable[str] = DEFAULT_REDACT,
        max_chars: int = 10_000,
        enabled: bool = True,
        clock: Callable[[], float] = time.time,
    ) -> None:
        if exporters is None:
            exporters = [JsonlExporter(os.environ.get("JEJAK_FILE", ".jejak/traces.jsonl"))]
        self.exporters = list(exporters)
        self.pricing = pricing or Pricing()
        self.redact = frozenset(redact)
        self.max_chars = max_chars
        self.enabled = enabled
        self.clock = clock

    def _payload(self, value: Any) -> Any:
        return to_jsonable(value, max_chars=self.max_chars, redact=self.redact)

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
        parent = None if new_trace else _current.get()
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
        func: F | None = None,
        *,
        name: str | None = None,
        kind: str = "custom",
        capture_input: bool = True,
        capture_output: bool = True,
    ) -> Any:
        """Decorator that records each call of a function (sync or async) as a span."""

        def decorate(fn: F) -> F:
            return wrap_function(
                fn, lambda: self, name=name, kind=kind, capture_input=capture_input, capture_output=capture_output
            )

        return decorate(func) if func is not None else decorate

    def _finish(self, span: Span) -> None:
        span.end = self.clock()
        if span.cost is None and span.usage is not None:
            span.cost = self.pricing.cost(span.model, span.usage.input_tokens, span.usage.output_tokens)
        if not self.enabled:
            return
        for exporter in self.exporters:
            # Tracing must never break the traced program.
            with contextlib.suppress(Exception):
                exporter.export(span)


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

    def inputs(args: tuple, kwargs: dict) -> Any:
        if not capture_input:
            return None
        try:
            bound = signature.bind_partial(*args, **kwargs)
        except TypeError:
            return {"args": args, "kwargs": kwargs}
        return {k: v for k, v in bound.arguments.items() if k not in ("self", "cls")}

    if inspect.iscoroutinefunction(fn):

        @functools.wraps(fn)
        async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
            with tracer().span(span_name, kind, input=inputs(args, kwargs)) as s:
                result = await fn(*args, **kwargs)
                if capture_output:
                    s.set_output(result)
                return result

        return async_wrapper  # type: ignore[return-value]

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        with tracer().span(span_name, kind, input=inputs(args, kwargs)) as s:
            result = fn(*args, **kwargs)
            if capture_output:
                s.set_output(result)
            return result

    return wrapper  # type: ignore[return-value]
