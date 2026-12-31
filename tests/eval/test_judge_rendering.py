"""What an llm_judge prompt shows for a case's input, output and expected value."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from pydantic import BaseModel

from traceroot.eval.judge import _as_text
from traceroot.eval.scorers import llm_judge
from traceroot.eval.types import ScorerContext


@dataclass
class Answer:
    text: str
    day: date


class Reply(BaseModel):
    text: str


def test_dataclass_output_is_json_not_repr():
    assert _as_text(Answer("café", date(2026, 12, 17))) == '{"text": "café", "day": "2026-12-17"}'


def test_pydantic_output_is_json_not_repr():
    assert _as_text(Reply(text="hi")) == '{"text": "hi"}'


def test_nested_structured_value_is_json():
    assert _as_text({"answer": Answer("x", date(2026, 1, 1))}) == (
        '{"answer": {"text": "x", "day": "2026-01-01"}}'
    )


def test_plain_values_are_unchanged():
    assert _as_text(None) == ""
    assert _as_text("plain café") == "plain café"
    assert _as_text({"answer": "café ✓"}) == '{"answer": "café ✓"}'
    assert _as_text([1, 2.5, True, None]) == "[1, 2.5, true, null]"


def test_judge_prompt_renders_structured_output_as_json():
    sent: list[list[dict[str, str]]] = []

    def complete(model: str, messages: list[dict[str, str]]) -> str:
        sent.append(messages)
        return "1"

    judge = llm_judge(
        name="grounded",
        model="m",
        messages=[{"role": "user", "content": "Output: {{output}}"}],
        complete=complete,
    )
    judge(ScorerContext(input="q", output=Reply(text="hi"), expected=None, metadata=None))

    assert sent[0][0]["content"] == 'Output: {"text": "hi"}'
