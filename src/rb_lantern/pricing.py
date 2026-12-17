"""Token prices, so traces can show what a run cost. Lantern ships no prices: they change too often."""

from __future__ import annotations

import json
import math
import re
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# A dated or pinned release of a model: "-2024-08-06", "-20240806", "-0613", "@20240620", "-latest".
_RELEASE_SUFFIX = re.compile(r"(?:[-@]\d{4}(?:-?\d{2}){0,2}|-latest)")


@dataclass(frozen=True)
class Price:
    """US dollars per million tokens."""

    input: float
    output: float

    def __post_init__(self) -> None:
        for side in (self.input, self.output):
            if not isinstance(side, int | float) or isinstance(side, bool) or not math.isfinite(side) or side < 0:
                raise ValueError(f"a price must be a non-negative number of dollars, not {side!r}")


class Pricing:
    """Prices by model name.

    A key matches its exact model name and dated releases of it, so ``my-model`` also prices
    ``my-model-2026-01-01`` but not ``my-model-mini``. A key ending in ``*`` matches every name that
    starts with the rest, and the longest such key wins. A router's ``provider/`` prefix on the model
    name is ignored when no key has it.
    """

    def __init__(self, prices: Mapping[str, Price | tuple[float, float]] | None = None) -> None:
        self._exact: dict[str, Price] = {}
        self._prefix: dict[str, Price] = {}
        for model, price in (prices or {}).items():
            value = price if isinstance(price, Price) else Price(float(price[0]), float(price[1]))
            if model.endswith("*"):
                self._prefix[model[:-1]] = value
            else:
                self._exact[model] = value

    def __len__(self) -> int:
        return len(self._exact) + len(self._prefix)

    def lookup(self, model: str | None) -> Price | None:
        if not model:
            return None
        price = self._match(model)
        if price is None and "/" in model:
            price = self._match(model.rsplit("/", 1)[1])
        return price

    def _match(self, model: str) -> Price | None:
        if model in self._exact:
            return self._exact[model]
        release = next(
            (price for name, price in self._exact.items() if model.startswith(name) and _is_release(model, name)),
            None,
        )
        if release is not None:
            return release
        prefixes = [name for name in self._prefix if model.startswith(name)]
        return self._prefix[max(prefixes, key=len)] if prefixes else None

    def cost(self, model: str | None, input_tokens: int, output_tokens: int) -> float | None:
        price = self.lookup(model)
        if price is None:
            return None
        return (input_tokens * price.input + output_tokens * price.output) / 1_000_000

    @classmethod
    def load(cls, path: str | Path) -> Pricing:
        """Reads a TOML or JSON file of ``model = { input = ..., output = ... }`` entries.

        Entries may sit at the top level or under a ``models`` table.
        """
        p = Path(path)
        text = p.read_text(encoding="utf-8")
        try:
            data: Any = json.loads(text) if p.suffix.lower() == ".json" else tomllib.loads(text)
        except (ValueError, tomllib.TOMLDecodeError) as e:
            raise ValueError(f"{p}: not valid {'JSON' if p.suffix.lower() == '.json' else 'TOML'}: {e}") from e
        table = data.get("models", data) if isinstance(data, dict) else None
        if not isinstance(table, dict):
            raise ValueError(f"{p}: expected a table of models")
        prices = {}
        for model, entry in table.items():
            if not isinstance(entry, dict) or "input" not in entry or "output" not in entry:
                raise ValueError(f"{p}: price for {model!r} needs 'input' and 'output' (USD per million tokens)")
            try:
                prices[model] = Price(entry["input"], entry["output"])
            except ValueError as e:
                raise ValueError(f"{p}: {model!r}: {e}") from e
        return cls(prices)


def _is_release(model: str, name: str) -> bool:
    return _RELEASE_SUFFIX.fullmatch(model[len(name) :]) is not None
