"""Schema engine validation tests."""
from __future__ import annotations

from app.llm import schemas


class TestValidator:
    def test_valid_object(self):
        s = {"type": "object", "required": ["a"],
             "properties": {"a": {"type": "integer", "minimum": 1}}}
        assert schemas.validate({"a": 3}, s) == []

    def test_missing_required(self):
        s = {"type": "object", "required": ["a"], "properties": {"a": {"type": "integer"}}}
        errs = schemas.validate({}, s)
        assert any("missing required field" in e for e in errs)

    def test_enum(self):
        s = {"type": "object", "properties": {"t": {"type": "string", "enum": ["cut", "fade"]}}}
        assert schemas.validate({"t": "fade"}, s) == []
        assert any("not in" in e for e in schemas.validate({"t": "explode"}, s))

    def test_ranges(self):
        s = {"type": "object", "properties": {"d": {"type": "number", "minimum": 0},
                                              "n": {"type": "integer", "minimum": 0}}}
        errs = schemas.validate({"d": -1, "n": 2.5}, s)
        assert len(errs) == 2

    def test_arrays_and_extra_fields(self):
        s = {"type": "object", "properties": {"xs": {"type": "array", "minItems": 1,
                                                     "items": {"type": "string"}}},
             "additionalProperties": False}
        errs = schemas.validate({"xs": [], "zz": 1}, s)
        assert len(errs) == 2
