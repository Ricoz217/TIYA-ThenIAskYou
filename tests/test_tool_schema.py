from __future__ import annotations

from typing import Annotated, NotRequired, TypedDict

import pytest

from TIYA.llm.tool_schema import build_tool_payloads


class Result(TypedDict):
    title: str
    count: NotRequired[int]


class RecursiveResult(TypedDict):
    children: list[RecursiveResult]


@pytest.mark.parametrize(("annotation", "expected"), [
    (Result, {"type": "object"}),
    (Result | None, {"type": ["object", "null"]}),
    (list[Result], {"type": "array", "items": {"type": "object"}}),
    (dict[str, Result], {
        "type": "object", "additionalProperties": {"type": "object"},
    }),
    (Result | str, {"anyOf": [{"type": "object"}, {"type": "string"}]}),
    (Annotated[Result, "result metadata"], {
        "type": "object", "description": "result metadata",
    }),
    (RecursiveResult, {"type": "object"}),
])
def test_typeddict_return_schema_is_a_plain_object(annotation, expected):
    def tool():
        """Fetch a result.

        :return: Result details.
        """
        return {}

    tool.__annotations__["return"] = annotation
    payloads = build_tool_payloads(tool)

    for schema in (payloads["openai"]["function"], payloads["anthropic"]):
        assert schema["returns"] == expected
        assert "Returns:" in schema["description"]
        assert "Result details." in schema["description"]

