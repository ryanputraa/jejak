"""Traces as plain dictionaries: Lantern's own shape, and OpenTelemetry's OTLP/JSON."""

from __future__ import annotations

import json
from typing import Any

from . import __version__
from .model import Span, Trace


def trace_to_dict(trace: Trace) -> dict[str, Any]:
    """The run's totals and its spans in tree order, each with its ``depth``."""
    return {"summary": trace.summary(), "spans": [dict(s.to_dict(), depth=depth) for s, depth in trace.walk()]}


def traces_to_otlp(traces: list[Trace], service_name: str = "lantern") -> dict[str, Any]:
    """An OTLP/JSON ``ExportTraceServiceRequest``, ready to POST to a collector's ``/v1/traces``.

    Model, token and error fields use the OpenTelemetry GenAI and exception conventions; inputs,
    outputs and cost travel as ``lantern.*`` attributes.
    """
    return {
        "resourceSpans": [
            {
                "resource": {"attributes": [_attr("service.name", service_name)]},
                "scopeSpans": [
                    {
                        "scope": {"name": "lantern", "version": __version__},
                        "spans": [_otlp_span(s) for trace in traces for s, _ in trace.walk()],
                    }
                ],
            }
        ]
    }


def _otlp_span(span: Span) -> dict[str, Any]:
    attributes = [_attr("lantern.kind", span.kind)]
    if span.model:
        attributes.append(_attr("gen_ai.request.model", span.model))
    if span.usage:
        attributes.append(_attr("gen_ai.usage.input_tokens", span.usage.input_tokens))
        attributes.append(_attr("gen_ai.usage.output_tokens", span.usage.output_tokens))
    if span.cost is not None:
        attributes.append(_attr("lantern.cost_usd", span.cost))
    for key, value in (("lantern.input", span.input), ("lantern.output", span.output)):
        if value is not None:
            attributes.append(_attr(key, value))
    for key, value in span.attributes.items():
        attributes.append(_attr(f"lantern.attribute.{key}", value))

    out: dict[str, Any] = {
        "traceId": span.trace_id,
        "spanId": span.span_id,
        "name": span.name,
        "kind": 1,  # SPAN_KIND_INTERNAL
        "startTimeUnixNano": str(int(span.start * 1e9)),
        "endTimeUnixNano": str(int((span.end if span.end is not None else span.start) * 1e9)),
        "attributes": attributes,
        "status": {"code": 2, "message": (span.error or {}).get("message", "")}
        if span.status == "error"
        else {"code": 1},
    }
    if span.parent_id:
        out["parentSpanId"] = span.parent_id
    if span.error:
        out["events"] = [
            {
                "name": "exception",
                "timeUnixNano": out["endTimeUnixNano"],
                "attributes": [
                    _attr("exception.type", span.error.get("type", "Error")),
                    _attr("exception.message", span.error.get("message", "")),
                ],
            }
        ]
    return out


def _attr(key: str, value: Any) -> dict[str, Any]:
    if isinstance(value, bool):
        typed: dict[str, Any] = {"boolValue": value}
    elif isinstance(value, int):
        typed = {"intValue": str(value)}
    elif isinstance(value, float):
        typed = {"doubleValue": value}
    elif isinstance(value, str):
        typed = {"stringValue": value}
    else:
        typed = {"stringValue": json.dumps(value, ensure_ascii=False, default=str)}
    return {"key": key, "value": typed}
