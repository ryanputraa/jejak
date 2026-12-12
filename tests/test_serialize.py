from dataclasses import dataclass

from jejak.serialize import to_jsonable


@dataclass
class Order:
    id: str
    total: float


class Model:
    def model_dump(self):
        return {"name": "pydantic-like", "token": "abc"}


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
    assert to_jsonable(deep, max_depth=2) == {"a": {"b": "{'c': {'d': 1}}"}}


def test_cycles_do_not_loop():
    a: list = [1]
    a.append(a)
    assert to_jsonable(a) == [1, "<cycle>"]
