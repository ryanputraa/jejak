from dataclasses import dataclass

from rb_lantern.serialize import Redactor, to_jsonable


@dataclass
class Order:
    id: str
    total: float


class Model:
    def model_dump(self):
        return {"name": "pydantic-like", "token": "abc"}


@dataclass
class Login:
    password: str


class Opaque:
    def __repr__(self):
        return "<Opaque>"


def test_plain_values_pass_through():
    assert to_jsonable({"a": [1, 2.5, None, True], "b": "x"}) == {"a": [1, 2.5, None, True], "b": "x"}
    assert to_jsonable((1, 2)) == [1, 2]


def test_objects_become_dicts_or_reprs():
    assert to_jsonable(Order("A-1", 9.5)) == {"id": "A-1", "total": 9.5}
    assert to_jsonable(Model()) == {"name": "pydantic-like", "token": "[redacted]"}
    assert to_jsonable(Opaque()) == "<Opaque>"
    assert to_jsonable(b"\x00\x01") == "<2 bytes>"


def test_redaction_is_case_insensitive_and_configurable():
    assert to_jsonable({"API_KEY": "x", "Password": "y"}) == {"API_KEY": "[redacted]", "Password": "[redacted]"}
    assert to_jsonable({"ssn": "1", "api_key": "2"}, redact={"ssn"}) == {"ssn": "[redacted]", "api_key": "2"}


def test_limits_keep_payloads_small():
    assert to_jsonable("abcdef", max_chars=3) == "abc…[+3 chars]"
    assert to_jsonable(list(range(5)), max_items=2) == [0, 1, "… +3 more"]
    big = to_jsonable({str(i): i for i in range(4)}, max_items=2)
    assert big == {"0": 0, "1": 1, "…": "+2 more"}
    deep = {"a": {"b": {"c": {"d": 1}}}}
    assert to_jsonable(deep, max_depth=2) == {"a": {"b": "{…}"}}
    assert to_jsonable([[[1]]], max_depth=2) == [["[…]"]]


def test_secret_keys_below_the_depth_limit_stay_redacted():
    # Regression: the cut-off level was written as its repr, which showed secret keys' values.
    deep = {"api_key": "hunter2"}
    for _ in range(8):
        deep = {"next": deep}
    assert "hunter2" not in str(to_jsonable(deep))
    assert "hunter2" not in str(to_jsonable({"a": {"b": Login("hunter2")}}, max_depth=2))


def test_cycles_do_not_loop():
    a: list = [1]
    a.append(a)
    assert to_jsonable(a) == [1, "<cycle>"]


def test_key_names_match_as_whole_words():
    data = {
        "OPENAI_API_KEY": 1,
        "apiKey": 2,
        "X-Auth-Token": 3,
        "client_secret": 4,
        "Set-Cookie": 5,
        "max_tokens": 6,
        "input_tokens": 7,
        "secretary": 8,
    }
    assert to_jsonable(data) == {
        "OPENAI_API_KEY": "[redacted]",
        "apiKey": "[redacted]",
        "X-Auth-Token": "[redacted]",
        "client_secret": "[redacted]",
        "Set-Cookie": "[redacted]",
        "max_tokens": 6,
        "input_tokens": 7,
        "secretary": 8,
    }


def test_secrets_inside_text_are_scrubbed():
    text = "call failed with key sk-proj-0123456789abcdefghij and header Bearer abc.def-ghi_jkl"
    assert to_jsonable(text) == "call failed with key [redacted] and header [redacted]"
    assert to_jsonable(["AKIAABCDEFGHIJKLMNOP"]) == ["[redacted]"]
    assert to_jsonable("ask-me-anything about tokens") == "ask-me-anything about tokens"


def test_custom_redactor_patterns():
    redactor = Redactor(names={"ssn"}, patterns=[r"\d{3}-\d{2}-\d{4}"])
    assert to_jsonable({"note": "ssn is 123-45-6789", "ssn": "x"}, redact=redactor) == {
        "note": "ssn is [redacted]",
        "ssn": "[redacted]",
    }


def test_non_finite_floats_become_strings():
    # Regression: NaN was written as a bare NaN, which the viewer's JSON parser rejects.
    assert to_jsonable({"score": float("nan"), "hi": float("inf")}) == {"score": "nan", "hi": "inf"}


def test_broken_repr_and_model_dump_never_raise():
    class Broken:
        def __repr__(self):
            raise RuntimeError("no repr")

        def model_dump(self):
            raise RuntimeError("no dump")

    assert to_jsonable(Broken()) == "<Broken>"
    assert to_jsonable(Model).startswith("<class")
