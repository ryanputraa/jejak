"""Token prices, so traces can show what a run cost. jejak ships no prices: they change too often."""

from __future__ import annotations

import json
import tomllib
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Price:
    """US dollars per million tokens."""

    input: float
    output: float


class Pricing:
    def __init__(self, prices: dict[str, Price | tuple[float, float]] | None = None) -> None:
        self._prices: dict[str, Price] = {}
        for model, price in (prices or {}).items():
            self._prices[model] = price if isinstance(price, Price) else Price(float(price[0]), float(price[1]))

    def __len__(self) -> int:
        return len(self._prices)

    def lookup(self, model: str | None) -> Price | None:
        """Exact match first, then the longest known prefix, so dated model names find their family."""
        if not model:
            return None
        if model in self._prices:
            return self._prices[model]
        best = None
        for name, price in self._prices.items():
            if model.startswith(name) and (best is None or len(name) > len(best[0])):
                best = (name, price)
        return best[1] if best else None

    def cost(self, model: str | None, input_tokens: int, output_tokens: int) -> float | None:
        price = self.lookup(model)
        if price is None:
            return None
        return (input_tokens * price.input + output_tokens * price.output) / 1_000_000

    @classmethod
    def load(cls, path: str | Path) -> Pricing:
        """Reads a TOML or JSON file of ``model = { input = ..., output = ... }`` entries."""
        p = Path(path)
        text = p.read_text(encoding="utf-8")
        data = json.loads(text) if p.suffix == ".json" else tomllib.loads(text)
        table = data.get("models", data)
        prices = {}
        for model, entry in table.items():
            if not isinstance(entry, dict) or "input" not in entry or "output" not in entry:
                raise ValueError(f"{p}: price for {model!r} needs 'input' and 'output' (USD per million tokens)")
            prices[model] = Price(float(entry["input"]), float(entry["output"]))
        return cls(prices)
