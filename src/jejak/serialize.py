"""Turns arbitrary Python values into small, JSON-safe, secret-free payloads."""

from __future__ import annotations

import dataclasses
from collections.abc import Iterable, Mapping
from typing import Any

DEFAULT_REDACT = frozenset(
    {"api_key", "apikey", "authorization", "password", "passwd", "secret", "token", "access_token", "cookie"}
)
REDACTED = "[redacted]"


def to_jsonable(
    value: Any,
    *,
    max_chars: int = 10_000,
    max_items: int = 200,
    max_depth: int = 8,
    redact: Iterable[str] = DEFAULT_REDACT,
) -> Any:
    """Best-effort conversion that never raises: unknown objects become their repr, long text is cut."""
    keys = {k.lower() for k in redact}
    return _convert(value, max_chars, max_items, max_depth, keys, set())


def _convert(value: Any, max_chars: int, max_items: int, depth: int, redact: set[str], seen: set[int]) -> Any:
    if value is None or isinstance(value, bool | int | float):
        return value
    if isinstance(value, str):
        return _cut(value, max_chars)
    if isinstance(value, bytes):
        return f"<{len(value)} bytes>"
    if depth <= 0:
        return _cut(repr(value), max_chars)
    if id(value) in seen:
        return "<cycle>"
    seen = seen | {id(value)}

    if hasattr(value, "model_dump") and callable(value.model_dump):
        try:
            return _convert(value.model_dump(), max_chars, max_items, depth - 1, redact, seen)
        except Exception:  # noqa: BLE001 - fall through to repr
            pass
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        value = {f.name: getattr(value, f.name) for f in dataclasses.fields(value)}
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for i, (k, v) in enumerate(value.items()):
            if i >= max_items:
                out["…"] = f"+{len(value) - max_items} more"
                break
            key = str(k)
            out[key] = REDACTED if key.lower() in redact else _convert(v, max_chars, max_items, depth - 1, redact, seen)
        return out
    if isinstance(value, list | tuple | set | frozenset):
        items = list(value)
        converted = [_convert(v, max_chars, max_items, depth - 1, redact, seen) for v in items[:max_items]]
        if len(items) > max_items:
            converted.append(f"… +{len(items) - max_items} more")
        return converted
    return _cut(repr(value), max_chars)


def _cut(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    return f"{text[:max_chars]}…[+{len(text) - max_chars} chars]"
