import pytest

from jejak import Price, Pricing


def test_prefix_lookup_prefers_the_longest_match():
    p = Pricing({"gpt-x": (1, 2), "gpt-x-mini": (0.1, 0.2)})
    assert p.lookup("gpt-x-mini-2026-01-01") == Price(0.1, 0.2)
    assert p.lookup("gpt-x-2026") == Price(1, 2)
    assert p.lookup("other") is None
    assert p.lookup(None) is None
    assert p.cost("gpt-x", 1_000_000, 500_000) == pytest.approx(2.0)


def test_loads_toml_and_json(tmp_path):
    toml = tmp_path / "prices.toml"
    toml.write_text('[models."model-a"]\ninput = 0.5\noutput = 1.5\n')
    assert Pricing.load(toml).lookup("model-a") == Price(0.5, 1.5)

    js = tmp_path / "prices.json"
    js.write_text('{"model-b": {"input": 3, "output": 15}}')
    assert len(Pricing.load(js)) == 1


def test_bad_entries_say_what_is_missing(tmp_path):
    bad = tmp_path / "prices.toml"
    bad.write_text("[models.m]\ninput = 1\n")
    with pytest.raises(ValueError, match="needs 'input' and 'output'"):
        Pricing.load(bad)
