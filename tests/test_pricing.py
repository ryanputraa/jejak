import pytest

from rb_lantern import Price, Pricing


def test_dated_releases_find_their_model():
    p = Pricing({"gpt-x": (1, 2), "gpt-x-mini": (0.1, 0.2)})
    assert p.lookup("gpt-x-mini-2026-01-01") == Price(0.1, 0.2)
    assert p.lookup("gpt-x-2026") == Price(1, 2)
    assert p.lookup("gpt-x-20260101") == Price(1, 2)
    assert p.lookup("gpt-x@20260101") == Price(1, 2)
    assert p.lookup("gpt-x-0613") == Price(1, 2)
    assert p.lookup("gpt-x-latest") == Price(1, 2)
    assert p.lookup("other") is None
    assert p.lookup(None) is None
    assert p.cost("gpt-x", 1_000_000, 500_000) == pytest.approx(2.0)


def test_a_sibling_model_does_not_borrow_a_price():
    # Regression: with only "gpt-x" priced, "gpt-x-mini" and "gpt-x.5" were charged at gpt-x's price.
    p = Pricing({"gpt-x": (5, 15)})
    assert p.lookup("gpt-x-mini") is None
    assert p.lookup("gpt-x.5") is None
    assert p.lookup("gpt-x-32k") is None


def test_wildcards_and_router_prefixes():
    p = Pricing({"local-*": (0, 0), "local-big*": (1, 1), "gpt-x": (5, 15)})
    assert p.lookup("local-small:7b") == Price(0, 0)
    assert p.lookup("local-big:70b") == Price(1, 1)
    assert p.lookup("openai/gpt-x") == Price(5, 15)
    assert len(p) == 3


def test_loads_toml_and_json(tmp_path):
    toml = tmp_path / "prices.toml"
    toml.write_text('[models."model-a"]\ninput = 0.5\noutput = 1.5\n')
    assert Pricing.load(toml).lookup("model-a") == Price(0.5, 1.5)

    js = tmp_path / "prices.JSON"
    js.write_text('{"model-b": {"input": 3, "output": 15}}')
    assert len(Pricing.load(js)) == 1


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("[models.m]\ninput = 1\n", "needs 'input' and 'output'"),
        ('[models.m]\ninput = "1"\noutput = 2\n', "non-negative number"),
        ("[models.m]\ninput = -1\noutput = 2\n", "non-negative number"),
        ("[models.m]\ninput = nan\noutput = 2\n", "non-negative number"),
        ("models = 3\n", "expected a table"),
        ("not toml [", "not valid TOML"),
    ],
)
def test_bad_files_say_what_is_wrong(tmp_path, text, message):
    bad = tmp_path / "prices.toml"
    bad.write_text(text)
    with pytest.raises(ValueError, match=message):
        Pricing.load(bad)
