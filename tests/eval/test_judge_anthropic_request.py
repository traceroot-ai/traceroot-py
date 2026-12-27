"""The request ``llm_judge`` sends to Anthropic when it dispatches the model call itself.

The ``anthropic`` client puts ``system=None`` on the wire as ``"system": null``, and the Messages
API rejects that with a 400, so a judge with no system message must not pass ``system`` at all.
"""

from __future__ import annotations

import sys
import types

import pytest

from traceroot.eval import Scorer

CASE = types.SimpleNamespace(input="question", output="answer", expected=None)


@pytest.fixture
def requests(monkeypatch) -> list[dict]:
    """Replace the ``anthropic`` package and collect the arguments of each messages.create call."""
    calls: list[dict] = []

    def create(**kwargs):
        calls.append(kwargs)
        return types.SimpleNamespace(content=[types.SimpleNamespace(text="0.8")], usage=None)

    module = types.ModuleType("anthropic")
    client = types.SimpleNamespace(messages=types.SimpleNamespace(create=create))
    module.Anthropic = lambda: client
    monkeypatch.setitem(sys.modules, "anthropic", module)
    return calls


def test_judge_without_a_system_message_omits_system(requests):
    judge = Scorer.llm_judge(
        name="quality",
        model="claude-sonnet-5",
        messages=[{"role": "user", "content": "Rate from 0 to 1: {{output}}"}],
    )

    assert judge(CASE).value == 0.8
    assert "system" not in requests[0]
    assert requests[0]["messages"] == [{"role": "user", "content": "Rate from 0 to 1: answer"}]


def test_dynamic_judge_returning_only_user_messages_omits_system(requests):
    @Scorer.llm_judge(name="quality", model="claude-sonnet-5", rubric="Rate from 0 to 1.")
    def judge(ctx):
        return [{"role": "user", "content": "Rate from 0 to 1: {{output}}"}]

    assert judge(CASE).value == 0.8
    assert "system" not in requests[0]


def test_system_messages_are_still_sent(requests):
    judge = Scorer.llm_judge(
        name="quality",
        model="claude-sonnet-5",
        messages=[
            {"role": "system", "content": "You are a strict grader."},
            {"role": "system", "content": "Rate from 0 to 1."},
            {"role": "user", "content": "{{output}}"},
        ],
    )

    judge(CASE)

    assert requests[0]["system"] == "You are a strict grader.\nRate from 0 to 1."
    assert requests[0]["messages"] == [{"role": "user", "content": "answer"}]
