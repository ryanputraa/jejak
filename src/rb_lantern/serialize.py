"""Turns arbitrary Python values into small, JSON-safe, secret-free payloads."""

from __future__ import annotations

import dataclasses
import math
import re
from collections.abc import Iterable, Mapping
from typing import Any

DEFAULT_REDACT = frozenset(
    {
        "api_key",
        "apikey",
        "authorization",
        "password",
        "passwd",
        "secret",
        "token",
        "access_token",
        "private_key",
        "cookie",
    }
)
"""Key names whose values never reach a trace. See :class:`Redactor` for how they match."""

DEFAULT_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bsk-[A-Za-z0-9_\-]{16,}"),  # OpenAI-style API keys, including sk-proj-...
    re.compile(r"\bBearer\s+[A-Za-z0-9._~+/\-]{8,}=*"),  # HTTP bearer credentials
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{30,}"),  # GitHub tokens
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),  # AWS access key ids
)
"""Secrets recognised inside any string, such as an error message that quotes a key."""

REDACTED = "[redacted]"

_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
_NON_WORD = re.compile(r"[^a-z0-9]+")


def _words(key: str) -> str:
    """'X-Api-Key', 'apiKey' and 'API_KEY' all become '_x_api_key_'-style word strings."""
    return "_" + _NON_WORD.sub("_", _CAMEL.sub("_", key).lower()).strip("_") + "_"


class Redactor:
    """Decides what is secret: by key name, and by the shape of the text itself.

    A key is secret when one of ``names`` appears in it as whole words. Case, ``-`` versus ``_`` and
    camelCase don't matter, so ``token`` matches ``refresh_token`` and ``X-Auth-Token`` but not
    ``max_tokens``, and ``api_key`` matches ``OPENAI_API_KEY`` and ``apiKey``.
    """

    def __init__(
        self,
        names: Iterable[str] = DEFAULT_REDACT,
        patterns: Iterable[re.Pattern[str] | str] = DEFAULT_SECRET_PATTERNS,
    ) -> None:
        self._names = tuple(_words(n) for n in names)
        self._patterns = tuple(re.compile(p) if isinstance(p, str) else p for p in patterns)

    def is_secret_key(self, key: str) -> bool:
        words = _words(key)
        return any(name in words for name in self._names)

    def scrub(self, text: str) -> str:
        for pattern in self._patterns:
            text = pattern.sub(REDACTED, text)
        return text


def to_jsonable(
    value: Any,
    *,
    max_chars: int = 10_000,
    max_items: int = 200,
    max_depth: int = 8,
    redact: Iterable[str] | Redactor = DEFAULT_REDACT,
) -> Any:
    """Best-effort conversion that never raises: unknown objects become their repr, long text is cut."""
    redactor = redact if isinstance(redact, Redactor) else Redactor(redact)
    return _Converter(max_chars, max_items, redactor).convert(value, max_depth, frozenset())


class _Converter:
    def __init__(self, max_chars: int, max_items: int, redactor: Redactor) -> None:
        self.max_chars = max_chars
        self.max_items = max_items
        self.redactor = redactor

    def text(self, text: str) -> str:
        # Scrub before cutting, so a secret straddling the cut is still caught.
        return _cut(self.redactor.scrub(text), self.max_chars)

    def convert(self, value: Any, depth: int, seen: frozenset[int]) -> Any:
        if value is None or isinstance(value, bool | int):
            return value
        if isinstance(value, float):
            # NaN and infinity are not JSON, and browsers refuse to parse them.
            return value if math.isfinite(value) else str(value)
        if isinstance(value, str):
            return self.text(value)
        if isinstance(value, bytes | bytearray):
            return f"<{len(value)} bytes>"
        if depth <= 0:
            # The repr of a container shows everything below it, secret keys included, so only mark the cut.
            if isinstance(value, Mapping) or _has_fields(value):
                return "{…}"
            if isinstance(value, list | tuple | set | frozenset):
                return "[…]"
            return self.text(_safe_repr(value))
        if id(value) in seen:
            return "<cycle>"
        seen = seen | {id(value)}

        dump = getattr(value, "model_dump", None)
        if callable(dump) and not isinstance(value, type):
            try:
                return self.convert(dump(), depth - 1, seen)
            except Exception:  # noqa: BLE001 - fall through to repr
                pass
        if dataclasses.is_dataclass(value) and not isinstance(value, type):
            value = {f.name: getattr(value, f.name) for f in dataclasses.fields(value)}
        if isinstance(value, Mapping):
            out: dict[str, Any] = {}
            for i, (k, v) in enumerate(value.items()):
                if i >= self.max_items:
                    out["…"] = f"+{len(value) - self.max_items} more"
                    break
                key = str(k)
                out[key] = REDACTED if self.redactor.is_secret_key(key) else self.convert(v, depth - 1, seen)
            return out
        if isinstance(value, list | tuple | set | frozenset):
            items = list(value)
            converted = [self.convert(v, depth - 1, seen) for v in items[: self.max_items]]
            if len(items) > self.max_items:
                converted.append(f"… +{len(items) - self.max_items} more")
            return converted
        return self.text(_safe_repr(value))


def _has_fields(value: Any) -> bool:
    """A dataclass instance or a pydantic-style model: converted as a mapping when there is depth left."""
    if isinstance(value, type):
        return False
    return dataclasses.is_dataclass(value) or callable(getattr(value, "model_dump", None))


def _safe_repr(value: Any) -> str:
    try:
        return repr(value)
    except Exception:  # noqa: BLE001 - a broken __repr__ must not break tracing
        return f"<{type(value).__name__}>"


def _cut(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    return f"{text[:max_chars]}…[+{len(text) - max_chars} chars]"
