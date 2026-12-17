"""Lantern: see what your AI agent did.

import rb_lantern as lantern

@lantern.tool
def search_orders(customer: str) -> list[dict]: ...

with lantern.trace("answer-question", input=question):
    ...
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

from .exporters import ConsoleExporter, Exporter, JsonlExporter, MemoryExporter
from .model import Span, Trace, Usage
from .pricing import Price, Pricing
from .tracer import SpanHandle, Tracer, current_handle, current_span, wrap_function

__version__ = "0.1.0"

_tracer: Tracer | None = None


def get_tracer() -> Tracer:
    """The tracer the module-level helpers use; created with defaults on first use."""
    global _tracer
    if _tracer is None:
        _tracer = Tracer()
    return _tracer


def configure(
    *,
    file: str | None = None,
    exporters: Iterable[Exporter] | None = None,
    console: bool = False,
    pricing: Pricing | str | None = None,
    **kwargs: Any,
) -> Tracer:
    """Sets up the default tracer.

    Args:
        file: JSONL file to write to (default ``$LANTERN_FILE``, or ``.lantern/traces.jsonl``).
        exporters: replaces the file exporter entirely.
        console: also print each finished trace as a tree to stderr.
        pricing: a :class:`Pricing` or a path to a TOML/JSON price file.
    """
    global _tracer
    chosen: list[Exporter] = list(exporters) if exporters is not None else [JsonlExporter(file)]
    if console:
        chosen.append(ConsoleExporter())
    if isinstance(pricing, str):
        pricing = Pricing.load(pricing)
    _tracer = Tracer(chosen, pricing=pricing, **kwargs)
    return _tracer


def span(name: str, kind: str = "custom", **kwargs: Any) -> SpanHandle:
    return get_tracer().span(name, kind, **kwargs)


def trace(name: str, kind: str = "agent", **kwargs: Any) -> SpanHandle:
    return get_tracer().trace(name, kind, **kwargs)


def current() -> SpanHandle | None:
    """A handle on the innermost open span, so a decorated function can add usage, attributes or its model.

    @lantern.llm
    def ask(prompt):
        reply = my_client.complete(prompt)
        lantern.current().set_usage(reply.input_tokens, reply.output_tokens, model="my-model")
        return reply.text

    The handle belongs to the tracer that opened the span, so that tracer's redaction and limits apply.
    """
    return current_handle()


def _decorator(kind: str) -> Callable[..., Any]:
    def decorator(func: Any = None, **kwargs: Any) -> Any:
        if func is not None and not callable(func):
            raise TypeError(f"use @lantern.{kind} or @lantern.{kind}(name=...)")

        def decorate(fn: Any) -> Any:
            return wrap_function(fn, get_tracer, kind=kind, **kwargs)

        return decorate(func) if func is not None else decorate

    decorator.__name__ = kind
    decorator.__doc__ = (
        f"Records each call as a {kind!r} span. Use bare or with name=, capture_input=, capture_output=."
    )
    return decorator


agent = _decorator("agent")
tool = _decorator("tool")
llm = _decorator("llm")
retrieval = _decorator("retrieval")
step = _decorator("custom")

__all__ = [
    "ConsoleExporter",
    "Exporter",
    "JsonlExporter",
    "MemoryExporter",
    "Price",
    "Pricing",
    "Span",
    "SpanHandle",
    "Trace",
    "Tracer",
    "Usage",
    "agent",
    "configure",
    "current",
    "current_span",
    "get_tracer",
    "llm",
    "retrieval",
    "span",
    "step",
    "tool",
    "trace",
]
