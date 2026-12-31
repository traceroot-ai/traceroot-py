"""Tests for the in-house Claude Agent SDK instrumentation.

Focus areas:
  1. Token/cost: authoritative token usage comes from the ResultMessage and lands
     on an LLM span (not the parent agent/query span); cost is not computed here.
     What it leaves out, such as subagents, comes from its totals per model.
  2. Timeline: subagent task spans are created from task system messages
     (including TaskProgress, not only TaskStarted) and parents cover children.

Messages are lightweight stand-ins whose class names match what the real SDK
emits (the instrumentor dispatches on ``type(message).__name__``).
"""

from __future__ import annotations

import asyncio
import json
import sys
from types import SimpleNamespace

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from traceroot.instrumentation import claude_agent_sdk
from traceroot.instrumentation.claude_agent_sdk import wrap_client, wrap_connect, wrap_query

LLM_COMPLETION = "llm.token_count.completion"
LLM_PROMPT = "llm.token_count.prompt"
SPAN_KIND = "openinference.span.kind"


# --- synthetic message / block stand-ins -----------------------------------


class TextBlock:
    def __init__(self, text: str):
        self.text = text


class ToolUseBlock:
    def __init__(self, id: str, name: str, input=None):
        self.id = id
        self.name = name
        self.input = input or {}


class ToolResultBlock:
    def __init__(self, tool_use_id: str, content=None, is_error: bool = False):
        self.tool_use_id = tool_use_id
        self.content = content
        self.is_error = is_error


class AssistantMessage:
    def __init__(self, content, model=None, message_id=None, usage=None, parent_tool_use_id=None):
        self.content = content
        self.model = model
        self.message_id = message_id
        self.usage = usage
        self.parent_tool_use_id = parent_tool_use_id


class UserMessage:
    def __init__(self, content, parent_tool_use_id=None):
        self.content = content
        self.parent_tool_use_id = parent_tool_use_id


class ResultMessage:
    def __init__(
        self,
        result=None,
        usage=None,
        total_cost_usd=None,
        num_turns=None,
        session_id=None,
        model_usage=None,
    ):
        self.result = result
        self.usage = usage
        self.total_cost_usd = total_cost_usd
        self.num_turns = num_turns
        self.session_id = session_id
        self.model_usage = model_usage


class TaskStartedMessage:
    def __init__(self, task_id, description=None, tool_use_id=None, task_type=None):
        self.task_id = task_id
        self.description = description
        self.tool_use_id = tool_use_id
        self.task_type = task_type


class TaskProgressMessage:
    def __init__(self, task_id, description=None, usage=None, tool_use_id=None):
        self.task_id = task_id
        self.description = description
        self.usage = usage
        self.tool_use_id = tool_use_id


class TaskNotificationMessage:
    def __init__(self, task_id, tool_use_id=None, usage=None):
        self.task_id = task_id
        self.tool_use_id = tool_use_id
        self.usage = usage


# --- helpers ----------------------------------------------------------------


def _provider():
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    return provider, exporter


async def _run(provider, messages):
    async def fake_query(*, prompt, options=None, transport=None):
        for m in messages:
            yield m

    wrapped = wrap_query(fake_query, provider)
    async for _ in wrapped(prompt="hello", options=None):
        pass


def _llm_spans(exporter):
    return [s for s in exporter.get_finished_spans() if s.name == "anthropic.messages.create"]


# --- Step 1: token / cost ---------------------------------------------------


@pytest.mark.asyncio
async def test_output_tokens_reconciled_to_result_message():
    """Total completion tokens on LLM spans must equal the ResultMessage total,
    not the tiny per-streamed-message values."""
    provider, exporter = _provider()
    messages = [
        AssistantMessage(
            [TextBlock("thinking")],
            model="claude-sonnet-4",
            message_id="m1",
            usage={"input_tokens": 10, "output_tokens": 3},
        ),
        AssistantMessage(
            [TextBlock("answer")],
            model="claude-sonnet-4",
            message_id="m2",
            usage={"input_tokens": 10, "output_tokens": 3},
        ),
        ResultMessage(
            result="done",
            usage={"input_tokens": 10, "output_tokens": 1060},
            total_cost_usd=1.23,
            num_turns=1,
        ),
    ]
    await _run(provider, messages)

    llm = _llm_spans(exporter)
    assert llm, "expected at least one anthropic.messages.create LLM span"
    total_completion = sum((s.attributes.get(LLM_COMPLETION) or 0) for s in llm)
    assert total_completion == 1060, f"expected 1060 (ResultMessage total), got {total_completion}"


@pytest.mark.asyncio
async def test_tokens_on_llm_spans_not_on_query_or_task():
    """Token counts belong on LLM spans, never on the query/agent parent."""
    provider, exporter = _provider()
    messages = [
        AssistantMessage(
            [TextBlock("a")],
            model="claude-sonnet-4",
            message_id="m1",
            usage={"input_tokens": 5, "output_tokens": 2},
        ),
        ResultMessage(
            result="ok", usage={"input_tokens": 5, "output_tokens": 50}, total_cost_usd=0.1
        ),
    ]
    await _run(provider, messages)

    for s in exporter.get_finished_spans():
        if s.name != "anthropic.messages.create":
            assert s.attributes.get(LLM_COMPLETION) is None, (
                f"{s.name} should not carry completion tokens"
            )
            assert s.attributes.get(LLM_PROMPT) is None, f"{s.name} should not carry prompt tokens"


@pytest.mark.asyncio
async def test_1h_cache_write_split_surfaces_as_its_own_attribute():
    """Anthropic prices 1h-retention cache writes at 2.0x input vs 1.25x for 5m
    writes and reports the split under usage.cache_creation. Usage lands from
    the ResultMessage (streamed per-message counts are ignored), so the split
    must ride from there as an additive attribute next to the collapsed total."""
    provider, exporter = _provider()
    messages = [
        AssistantMessage(
            [TextBlock("a")],
            model="claude-sonnet-4",
            message_id="m1",
            usage={"input_tokens": 5, "output_tokens": 2},
        ),
        ResultMessage(
            result="ok",
            usage={
                "input_tokens": 10,
                "output_tokens": 4,
                "cache_creation_input_tokens": 30,
                "cache_creation": {
                    "ephemeral_5m_input_tokens": 18,
                    "ephemeral_1h_input_tokens": 12,
                },
            },
        ),
    ]
    await _run(provider, messages)

    llm = _llm_spans(exporter)
    assert len(llm) == 1
    attrs = llm[0].attributes
    assert attrs.get("llm.token_count.prompt_details.cache_creation") == 30
    assert attrs.get("llm.token_count.prompt_details.cache_write_1h") == 12


@pytest.mark.asyncio
async def test_no_1h_attribute_when_usage_has_no_breakdown():
    """A result usage without the per-TTL breakdown must not grow a 1h count."""
    provider, exporter = _provider()
    messages = [
        AssistantMessage(
            [TextBlock("a")],
            model="claude-sonnet-4",
            message_id="m1",
            usage={"input_tokens": 5, "output_tokens": 2},
        ),
        ResultMessage(
            result="ok",
            usage={"input_tokens": 10, "output_tokens": 4, "cache_creation_input_tokens": 7},
        ),
    ]
    await _run(provider, messages)

    llm = _llm_spans(exporter)
    assert len(llm) == 1
    attrs = llm[0].attributes
    assert attrs.get("llm.token_count.prompt_details.cache_creation") == 7
    assert attrs.get("llm.token_count.prompt_details.cache_write_1h") is None


# --- Step 2: timeline / subagent spans --------------------------------------


@pytest.mark.asyncio
async def test_tool_spans_nest_under_their_llm_span():
    """A tool call must be a CHILD of the LLM span that requested it, not a flat
    sibling under the query root: query -> LLM turn -> tool."""
    provider, exporter = _provider()
    messages = [
        AssistantMessage(
            [ToolUseBlock(id="c1", name="mcp__calc__multiply", input={"a": 17, "b": 23})],
            model="claude-sonnet-4",
            message_id="m1",
            usage={"input_tokens": 5, "output_tokens": 2},
        ),
        UserMessage([ToolResultBlock(tool_use_id="c1", content="391")]),
        ResultMessage(
            result="391", usage={"input_tokens": 5, "output_tokens": 20}, total_cost_usd=0.01
        ),
    ]
    await _run(provider, messages)

    spans = exporter.get_finished_spans()
    tool = next(s for s in spans if s.name == "mcp__calc__multiply")
    llm = next(s for s in spans if s.name == "anthropic.messages.create")
    query = next(s for s in spans if s.name == "ClaudeAgent.query")

    assert tool.parent is not None
    assert tool.parent.span_id == llm.context.span_id, (
        "tool span must nest under its LLM span, not be a flat sibling under the query"
    )
    assert llm.parent is not None and llm.parent.span_id == query.context.span_id


@pytest.mark.asyncio
async def test_a_tool_result_between_the_blocks_of_one_call_does_not_split_it():
    """The Agent SDK sends one message per content block. With two tools in one answer, the first
    one's result can arrive before the second one's block."""
    provider, exporter = _provider()
    await _run(
        provider,
        [
            AssistantMessage([ToolUseBlock(id="t1", name="Bash")], model="m", message_id="m1"),
            UserMessage([ToolResultBlock(tool_use_id="t1", content="one")]),
            AssistantMessage([ToolUseBlock(id="t2", name="Bash")], model="m", message_id="m1"),
            UserMessage([ToolResultBlock(tool_use_id="t2", content="two")]),
            AssistantMessage([TextBlock("done")], model="m", message_id="m2"),
            ResultMessage("done", usage={"input_tokens": 5, "output_tokens": 2}),
        ],
    )
    spans = exporter.get_finished_spans()
    calls = [s for s in spans if s.name == "anthropic.messages.create"]
    tools = [s for s in spans if s.name == "Bash"]
    assert len(calls) == 2
    assert {s.parent.span_id for s in tools} == {calls[0].context.span_id}
    assert len(json.loads(calls[0].attributes["output.value"])) == 2


async def test_a_reply_without_message_id_is_not_added_to_a_call_that_went_on_after_its_tool():
    provider, exporter = _provider()
    await _run(
        provider,
        [
            AssistantMessage([ToolUseBlock(id="t1", name="Bash")], model="m", message_id="m1"),
            UserMessage([ToolResultBlock(tool_use_id="t1", content="one")]),
            AssistantMessage([TextBlock("more")], model="m", message_id="m1"),
            AssistantMessage([TextBlock("API error")], model="<synthetic>"),
            ResultMessage("done", usage={"input_tokens": 5, "output_tokens": 2}),
        ],
    )
    spans = exporter.get_finished_spans()
    calls = [s for s in spans if s.name == "anthropic.messages.create"]
    tool = next(s for s in spans if s.name == "Bash")
    assert [s.attributes["llm.model_name"] for s in calls] == ["m", "<synthetic>"]
    assert tool.parent.span_id == calls[0].context.span_id


async def test_turns_split_on_tool_result_when_message_id_absent():
    """message_id is an OPTIONAL SDK field. When it is missing, turns separated by a
    tool_result must still become DISTINCT LLM spans (the tool_result is the boundary),
    not collapse into one merged span with every tool nested under it."""
    provider, exporter = _provider()
    messages = [
        # turn 1: no message_id, requests a tool
        AssistantMessage(
            [ToolUseBlock(id="c1", name="first_tool", input={"x": 1})],
            model="claude-sonnet-4",
        ),
        UserMessage([ToolResultBlock(tool_use_id="c1", content="r1")]),
        # turn 2: still no message_id, requests another tool
        AssistantMessage(
            [ToolUseBlock(id="c2", name="second_tool", input={"x": 2})],
            model="claude-sonnet-4",
        ),
        UserMessage([ToolResultBlock(tool_use_id="c2", content="r2")]),
        ResultMessage(
            result="done", usage={"input_tokens": 5, "output_tokens": 20}, total_cost_usd=0.01
        ),
    ]
    await _run(provider, messages)

    spans = exporter.get_finished_spans()
    llm = _llm_spans(exporter)
    assert len(llm) == 2, f"expected 2 LLM turns split by the tool_result, got {len(llm)}"

    # Each tool nests under its OWN turn, not both under one merged span.
    first = next(s for s in spans if s.name == "first_tool")
    second = next(s for s in spans if s.name == "second_tool")
    assert first.parent is not None and second.parent is not None
    assert first.parent.span_id != second.parent.span_id, (
        "tools from different turns must not share one merged LLM span"
    )
    llm_ids = {s.context.span_id for s in llm}
    assert first.parent.span_id in llm_ids and second.parent.span_id in llm_ids


@pytest.mark.asyncio
async def test_task_progress_only_creates_subagent_span():
    """A subagent that streams only TaskProgress (no TaskStarted) must still get a
    task span (named by role), parented under the Agent tool span."""
    provider, exporter = _provider()
    messages = [
        AssistantMessage(
            [ToolUseBlock(id="agent1", name="Agent", input={"subagent_type": "researcher"})],
            model="claude-sonnet-4",
            message_id="m1",
            usage={"input_tokens": 5, "output_tokens": 2},
        ),
        TaskProgressMessage(
            task_id="t1", description="Research OTel", tool_use_id="agent1", usage={}
        ),
        TaskProgressMessage(
            task_id="t1", description="Research OTel", tool_use_id="agent1", usage={}
        ),
        UserMessage([ToolResultBlock(tool_use_id="agent1", content="result")]),
        ResultMessage(
            result="done", usage={"input_tokens": 5, "output_tokens": 50}, total_cost_usd=0.2
        ),
    ]
    await _run(provider, messages)

    spans = exporter.get_finished_spans()
    names = [s.name for s in spans]
    task_spans = [s for s in spans if s.name == "researcher"]
    assert task_spans, f"expected a 'researcher' subagent span; got {names}"

    agent_tool = [s for s in spans if s.name == "Agent"]
    assert agent_tool, f"expected an 'Agent' tool span; got {names}"
    assert task_spans[0].parent is not None
    assert task_spans[0].parent.span_id == agent_tool[0].context.span_id, (
        "subagent span must be parented under the Agent tool span, not the root query"
    )


@pytest.mark.asyncio
async def test_result_usage_attaches_to_orchestrator_not_subagent():
    """ResultMessage usage must land on the ORCHESTRATOR LLM span (parent_tool_use_id
    is None), never a subagent turn span — even when a subagent turn is the most
    recent LLM call."""
    provider, exporter = _provider()
    messages = [
        # orchestrator turn (carries a unique marker in its output)
        AssistantMessage(
            "ORCHESTRATOR_MARKER",
            model="m",
            message_id="o1",
            usage={"input_tokens": 5, "output_tokens": 2},
            parent_tool_use_id=None,
        ),
        # a subagent turn — this is the MOST RECENT LLM span before the result
        AssistantMessage(
            "SUBAGENT_MARKER",
            model="m",
            message_id="s1",
            usage={"input_tokens": 5, "output_tokens": 2},
            parent_tool_use_id="sub1",
        ),
        ResultMessage(
            result="done", usage={"input_tokens": 5, "output_tokens": 500}, total_cost_usd=0.1
        ),
    ]
    await _run(provider, messages)

    llm = [s for s in exporter.get_finished_spans() if s.name == "anthropic.messages.create"]
    tagged = [s for s in llm if (s.attributes.get(LLM_COMPLETION) or 0) > 0]
    assert len(tagged) == 1, f"expected exactly 1 tagged LLM span, got {len(tagged)}"
    assert tagged[0].attributes.get(LLM_COMPLETION) == 500
    out = tagged[0].attributes.get("output.value") or ""
    assert "ORCHESTRATOR_MARKER" in out and "SUBAGENT_MARKER" not in out, (
        "result usage must land on the orchestrator turn's LLM span, not the subagent turn's"
    )


@pytest.mark.asyncio
async def test_sequential_subagents_are_siblings_not_nested():
    """Two sequential Agent subagents must be SIBLINGS under the query, not nested
    inside each other. The orchestrator turn that spawns the 2nd subagent must parent
    under the query, not under the still-active 1st subagent task."""
    provider, exporter = _provider()
    messages = [
        AssistantMessage(
            [ToolUseBlock(id="r1", name="Agent", input={"subagent_type": "researcher"})],
            model="m",
            message_id="o1",
            parent_tool_use_id=None,
        ),
        TaskStartedMessage(task_id="t1", description="Research", tool_use_id="r1"),
        AssistantMessage("researching", model="m", message_id="rt", parent_tool_use_id="r1"),
        UserMessage([ToolResultBlock(tool_use_id="r1", content="done")]),
        AssistantMessage(
            [ToolUseBlock(id="a1", name="Agent", input={"subagent_type": "analyst"})],
            model="m",
            message_id="o2",
            parent_tool_use_id=None,
        ),
        TaskStartedMessage(task_id="t2", description="Analyze", tool_use_id="a1"),
        AssistantMessage("analyzing", model="m", message_id="at", parent_tool_use_id="a1"),
        UserMessage([ToolResultBlock(tool_use_id="a1", content="done")]),
        ResultMessage(
            result="ok", usage={"input_tokens": 5, "output_tokens": 10}, total_cost_usd=0.1
        ),
    ]
    await _run(provider, messages)

    spans = exporter.get_finished_spans()
    by_id = {s.context.span_id: s for s in spans}

    def ancestors(span):
        names, cur = [], span
        while cur is not None and cur.parent is not None:
            p = by_id.get(cur.parent.span_id)
            if p is None:
                break
            names.append(p.name)
            cur = p
        return names

    researcher = next(s for s in spans if s.name == "researcher")
    analyst = next(s for s in spans if s.name == "analyst")
    assert "researcher" not in ancestors(analyst), (
        f"analyst nested under researcher; ancestors={ancestors(analyst)}"
    )
    assert "analyst" not in ancestors(researcher)


@pytest.mark.asyncio
async def test_subagent_span_named_by_role_not_description():
    """Subagent task spans use the low-cardinality agent role (researcher/...) as the
    span NAME, not the dynamic LLM-generated task description (which is kept as an attr)."""
    provider, exporter = _provider()
    messages = [
        AssistantMessage(
            [ToolUseBlock(id="r1", name="Agent", input={"subagent_type": "researcher"})],
            model="m",
            message_id="o1",
            parent_tool_use_id=None,
        ),
        TaskStartedMessage(
            task_id="t1", description="Get key OpenTelemetry AI facts", tool_use_id="r1"
        ),
        AssistantMessage("work", model="m", message_id="rt", parent_tool_use_id="r1"),
        ResultMessage(
            result="ok", usage={"input_tokens": 5, "output_tokens": 10}, total_cost_usd=0.1
        ),
    ]
    await _run(provider, messages)

    spans = exporter.get_finished_spans()
    sub = next(s for s in spans if s.attributes.get("claude_agent_sdk.tool_use_id") == "r1")
    assert sub.name == "researcher", f"expected role name, got {sub.name!r}"
    # description preserved as an attribute, not lost
    assert "Get key OpenTelemetry AI facts" in (sub.attributes.get("input.value") or "")


@pytest.mark.asyncio
async def test_all_spans_share_single_root():
    """No orphans: every span chains back to exactly one root (the query span)."""
    provider, exporter = _provider()
    messages = [
        AssistantMessage(
            [ToolUseBlock(id="agent1", name="Agent")],
            model="claude-sonnet-4",
            message_id="m1",
            usage={"input_tokens": 5, "output_tokens": 2},
        ),
        TaskProgressMessage(task_id="t1", description="Analyze", tool_use_id="agent1", usage={}),
        UserMessage([ToolResultBlock(tool_use_id="agent1", content="r")]),
        ResultMessage(
            result="ok", usage={"input_tokens": 5, "output_tokens": 40}, total_cost_usd=0.1
        ),
    ]
    await _run(provider, messages)

    spans = exporter.get_finished_spans()
    ids = {s.context.span_id for s in spans}
    roots = [s for s in spans if s.parent is None or s.parent.span_id not in ids]
    assert len(roots) == 1, f"expected exactly 1 root, got {len(roots)}: {[s.name for s in roots]}"
    assert roots[0].name == "ClaudeAgent.query"


# --- usage that no LLM span has ----------------------------------------------


class Options:
    def __init__(self, **options):
        self.__dict__.update(options)


OPUS, HAIKU = "claude-opus-5-5", "claude-haiku-5-5"
MAIN = (3, 2000, 3000, 300)  # input, output, cache read, cache creation
SUB = (200, 1200, 200_000, 20_000)
BOTH = tuple(a + b for a, b in zip(MAIN, SUB))


def _sum(*counts):
    return tuple(map(sum, zip(*counts, strict=True)))


def _usage(counts):
    keys = ("input_tokens", "output_tokens", "cache_read_input_tokens")
    return dict(zip((*keys, "cache_creation_input_tokens"), counts))


def _model_usage(**by_model):
    keys = ("inputTokens", "outputTokens", "cacheReadInputTokens", "cacheCreationInputTokens")
    return {name.replace("_", "-"): dict(zip(keys, counts)) for name, counts in by_model.items()}


def _answer(message_id, model=OPUS, parent=None):
    return AssistantMessage([TextBlock("a")], model, message_id, parent_tool_use_id=parent)


def _result(main, **by_model):
    return ResultMessage("done", _usage(main), model_usage=_model_usage(**by_model))


def _counts(span):
    read = span.attributes.get("llm.token_count.prompt_details.cache_read", 0)
    creation = span.attributes.get("llm.token_count.prompt_details.cache_creation", 0)
    prompt = span.attributes.get(LLM_PROMPT, 0)
    return (prompt - read - creation, span.attributes.get(LLM_COMPLETION, 0), read, creation)


def _recorded(exporter, name):
    """(model, counts) of the spans with this name that have usage."""
    spans = [s for s in exporter.get_finished_spans() if s.name == name]
    return [(s.attributes["llm.model_name"], _counts(s)) for s in spans if any(_counts(s))]


def _main(exporter):
    return _recorded(exporter, "anthropic.messages.create")


def _extra(exporter):
    return _recorded(exporter, "ClaudeAgent.unattributed_usage")


async def _run_with(messages, options=None, transport=None, processor=None):
    provider, exporter = _provider()
    if processor is not None:
        provider.add_span_processor(processor)

    async def fake_query(*, prompt, options=None, transport=None):
        for m in messages:
            if isinstance(m, Exception):
                raise m
            yield m

    wrapped = wrap_query(fake_query, provider)
    async for _ in wrapped(prompt="hello", options=options, transport=transport):
        pass
    return exporter


async def test_subagent_usage_is_recorded_on_one_marked_span_per_model():
    exporter = await _run_with(
        [
            _answer("m1"),
            _answer("s1", HAIKU, parent="t1"),
            _answer("m2"),
            _result(MAIN, claude_opus_5_5=BOTH, claude_haiku_5_5=SUB),
        ]
    )
    assert _main(exporter) == [(OPUS, MAIN)]
    assert _extra(exporter) == [(OPUS, SUB), (HAIKU, SUB)]
    spans = {s.name: s for s in exporter.get_finished_spans()}
    extra, query = spans["ClaudeAgent.unattributed_usage"], spans["ClaudeAgent.query"]
    assert extra.parent.span_id == query.context.span_id
    assert extra.start_time == extra.end_time <= query.end_time
    assert extra.status.status_code.name == "OK"
    assert dict(extra.attributes) == {
        SPAN_KIND: "LLM",
        "claude_agent_sdk.unattributed_usage": True,
        "output.value": "Usage the Agent SDK reported for the whole query, but not for any "
        "single model call. This isn't a model response.",
        "llm.model_name": HAIKU,
        "gen_ai.response.model": HAIKU,
        LLM_PROMPT: 220_200,
        LLM_COMPLETION: 1200,
        "llm.token_count.total": 221_400,
        "llm.token_count.prompt_details.cache_read": 200_000,
        "llm.token_count.prompt_details.cache_creation": 20_000,
    }


async def test_nothing_is_added_when_nothing_is_missing():
    exporter = await _run_with([_answer("m1"), _result(MAIN, claude_opus_5_5=MAIN)])
    assert [s.name for s in exporter.get_finished_spans()] == [
        "anthropic.messages.create",
        "ClaudeAgent.query",
    ]
    assert _main(exporter) == [(OPUS, MAIN)]


@pytest.mark.parametrize("message_id", [None, "reused"])
async def test_a_result_ends_the_turn_when_message_id_does_not_tell(message_id):
    totals = {"claude_opus_5_5": MAIN, "claude_haiku_5_5": SUB}
    first = _result(MAIN, claude_opus_5_5=MAIN)
    answers = [_answer(message_id), _answer(message_id, HAIKU)]
    exporter = await _run_with([answers[0], first, answers[1], _result(SUB, **totals)])
    assert _main(exporter) == [(OPUS, MAIN), (HAIKU, SUB)]
    assert _extra(exporter) == []


async def test_the_last_of_several_results_has_the_totals():
    exporter = await _run_with(
        [
            _answer("m1"),
            _result(MAIN, claude_opus_5_5=MAIN),
            _answer("s1", HAIKU, parent="t1"),
            _answer("m2"),
            _result(MAIN, claude_opus_5_5=(6, 4000, 6000, 600), claude_haiku_5_5=SUB),
        ]
    )
    assert _main(exporter) == [(OPUS, MAIN), (OPUS, MAIN)]
    assert _extra(exporter) == [(HAIKU, SUB)]


async def test_results_after_the_same_span_are_added_up():
    """With background subagents, query() can send the results of all turns at the end."""
    totals = {"claude_opus_5_5": (9, 6000, 9000, 900)}
    messages = [_answer("m1"), _answer("m2"), *(_result(MAIN, **totals) for _ in range(3))]
    exporter = await _run_with(messages)
    assert _main(exporter) == [(OPUS, (9, 6000, 9000, 900))]
    assert _extra(exporter) == []

    # They are all this model's, so the totals aren't needed for that.
    exporter = await _run_with(messages, Options(resume="session"))
    assert _main(exporter) == [(OPUS, (9, 6000, 9000, 900))]
    assert _extra(exporter) == []


async def test_after_a_fallback_only_the_last_result_counts_without_totals():
    messages = [_answer("m1"), _answer("m2", HAIKU), _result(MAIN), _result(SUB)]
    exporter = await _run_with(messages, Options(resume="session"))
    assert _main(exporter) == [(HAIKU, SUB)]
    assert _extra(exporter) == []


@pytest.mark.parametrize("between", [MAIN, (0, 1, 0, 0), (0, 0, 0, 0)])
async def test_after_a_fallback_a_result_without_totals_loses_nothing(between):
    """The counts it replaces on the span come back with the next totals."""
    messages = [
        _answer("m1"),
        _answer("m2", HAIKU),
        _result(SUB, claude_haiku_5_5=SUB),
        _result(between),
        _result(MAIN, claude_haiku_5_5=_sum(SUB, between, MAIN)),
    ]
    exporter = await _run_with(messages)
    recorded = _main(exporter) + _extra(exporter)
    assert {model for model, _ in recorded} == {HAIKU}
    assert _sum(*(counts for _, counts in recorded)) == _sum(SUB, between, MAIN)


async def test_a_replaced_result_leaves_no_counts_on_the_span():
    messages = [_answer("m1"), _answer("m2", HAIKU), _result(SUB), _result((0, 7, 0, 0))]
    exporter = await _run_with(messages, Options(resume="session"))
    assert _main(exporter) == [(HAIKU, (0, 7, 0, 0))]


async def test_a_fallback_does_not_stop_the_results_of_later_turns_from_adding_up():
    messages = [_answer("m1"), _answer("m2", HAIKU), _result(MAIN)]
    messages += [_answer("m3", HAIKU), _result(SUB), _result(SUB)]
    exporter = await _run_with(messages, Options(resume="session"))
    assert _main(exporter) == [(HAIKU, MAIN), (HAIKU, _sum(SUB, SUB))]


async def test_results_after_a_fallback_are_added_up_with_totals():
    first = _result(MAIN, claude_opus_5_5=MAIN)
    second = _result(SUB, claude_opus_5_5=MAIN, claude_haiku_5_5=SUB)
    twice = tuple(2 * n for n in SUB)
    third = _result(SUB, claude_opus_5_5=MAIN, claude_haiku_5_5=twice)
    exporter = await _run_with([_answer("m1"), first, _answer("m2", HAIKU), second, third])
    assert _main(exporter) == [(OPUS, MAIN), (HAIKU, twice)]
    assert _extra(exporter) == []


@pytest.mark.parametrize(
    "other",
    [_answer("m2", "claude-opus-5-5-20261101"), _answer("s1", HAIKU, parent="t1")],
    ids=["the same model with a date", "a subagent's model"],
)
async def test_what_is_not_a_fallback_does_not_stop_results_from_adding_up(other):
    messages = [_answer("m1"), other, _result(MAIN), _result(MAIN)]
    exporter = await _run_with(messages, Options(resume="session"))
    assert [counts for _, counts in _main(exporter)] == [tuple(2 * n for n in MAIN)]
    assert _extra(exporter) == []


@pytest.mark.parametrize("totals", [None, {}], ids=["missing", "empty"])
@pytest.mark.parametrize("usage", [MAIN, (0, 0, 0, 0)], ids=["usage", "no usage"])
async def test_a_result_without_totals_between_others_loses_nothing(usage, totals):
    """For example the result of a run that crashed."""
    real = tuple(2 * main + own + sub for main, own, sub in zip(MAIN, usage, SUB, strict=True))
    between = ResultMessage("crashed", _usage(usage), model_usage=totals)
    last = _result(MAIN, claude_opus_5_5=real)
    exporter = await _run_with([_answer("m1"), _result(MAIN, claude_opus_5_5=MAIN), between, last])
    assert _main(exporter) == [(OPUS, tuple(r - s for r, s in zip(real, SUB, strict=True)))]
    assert _extra(exporter) == [(OPUS, SUB)]


@pytest.mark.parametrize("last", [HAIKU, "<synthetic>"], ids=["fallback", "API error"])
async def test_a_turns_usage_is_not_given_to_another_model(last):
    own = {"claude_haiku_5_5": (1, 500, 1000, 100)} if last == HAIKU else {}
    totals = {"claude_opus_5_5": (2, 1500, 2000, 200), **own} if own else {"claude_opus_5_5": MAIN}
    messages = [_answer("m1"), _answer("m2", last), _result(MAIN, **totals)]

    exporter = await _run_with(messages)
    assert _main(exporter) == []
    assert _extra(exporter) == [(name.replace("_", "-"), n) for name, n in totals.items()]

    # Without usable totals, the turn's usage stays where it was.
    exporter = await _run_with(messages, Options(resume="session"))
    assert _main(exporter) == [(last, MAIN)]
    assert _extra(exporter) == []


async def test_a_subagent_that_answers_last_changes_nothing_for_the_main_loop():
    exporter = await _run_with(
        [
            _answer("m1"),
            _result(MAIN, claude_opus_5_5=MAIN),
            _answer("s1", HAIKU, parent="t1"),
            _result(MAIN, claude_opus_5_5=(6, 4000, 6000, 600), claude_haiku_5_5=SUB),
        ]
    )
    assert _main(exporter) == [(OPUS, (6, 4000, 6000, 600))]
    assert _extra(exporter) == [(HAIKU, SUB)]


async def test_usage_without_any_message_is_recorded():
    """For example /compact, whose call isn't sent as a message."""
    totals = {"claude-opus-5-5[1m]": next(iter(_model_usage(m=SUB).values()))}
    exporter = await _run_with([ResultMessage("", _usage((0, 0, 0, 0)), model_usage=totals)])
    assert _extra(exporter) == [(OPUS, SUB)]


@pytest.mark.parametrize(
    ("asked_for", "answered"),
    [
        ("claude-opus-4-5", "claude-opus-4-5-20251101"),
        ("claude-opus-4-5@20251101", "claude-opus-4-5-20251101"),
        ("us.anthropic.claude-opus-4-5-20251101-v1:0", "claude-opus-4-5-20251101"),
        ("us.anthropic.claude-opus-4-6-v1[1m]", "claude-opus-4-6"),
        ("claude-opus-5-5[1m]", "claude-opus-5-5"),
        ("claude-opus-5-5", "my-gateway/claude-opus-5-5"),
    ],
)
async def test_models_are_matched_by_base_name(asked_for, answered):
    totals = {asked_for: next(iter(_model_usage(m=BOTH).values()))}
    result = ResultMessage("done", _usage(MAIN), model_usage=totals)
    exporter = await _run_with([_answer("m1", answered), result])
    assert _main(exporter) == [(answered, MAIN)]
    assert _extra(exporter) == [(answered, SUB)]


async def test_a_gateways_own_names_are_not_shortened():
    totals = {"my-model-v1": _model_usage(m=MAIN)["m"], "my-model-v2": _model_usage(m=SUB)["m"]}
    result = ResultMessage("done", _usage(MAIN), model_usage=totals)
    exporter = await _run_with([_answer("m1", "my-model-v1"), result])
    assert _main(exporter) == [("my-model-v1", MAIN)]
    assert _extra(exporter) == [("my-model-v2", SUB)]


async def test_two_entries_for_one_model_are_added_up():
    totals = _model_usage(a=MAIN, b=SUB)
    totals = {"claude-opus-5-5[1m]": totals["a"], "claude-opus-5-5": totals["b"]}
    result = ResultMessage("done", _usage(MAIN), model_usage=totals)
    exporter = await _run_with([_answer("m1"), result])
    assert _main(exporter) == [(OPUS, MAIN)]
    assert _extra(exporter) == [(OPUS, SUB)]


@pytest.mark.parametrize(
    "options",
    [
        {"resume": "session"},
        {"continue_conversation": True},
        {"extra_args": {"resume": "session"}},
        {"cli_path": "/usr/local/bin/claude"},
        {"transport": object()},
    ],
    ids=lambda options: next(iter(options)),
)
async def test_nothing_is_added_if_the_totals_can_have_an_earlier_session(options):
    transport = options.get("transport")
    messages = [_answer("m1"), _result(MAIN, claude_opus_5_5=BOTH)]
    exporter = await _run_with(messages, Options(**options), transport)
    assert _main(exporter) == [(OPUS, MAIN)]
    assert _extra(exporter) == []


@pytest.mark.parametrize(
    "model_usage",
    [
        None,
        {},
        {OPUS: None},
        {OPUS: {"inputTokens": "403"}},
        _model_usage(claude_opus_5_5=(float("nan"),) * 4),
        _model_usage(claude_opus_5_5=(-1, -1, -1, -1)),
        _model_usage(another_model=BOTH),
        _model_usage(claude_opus_5_5=(3, 2000, 3000, 0), claude_haiku_5_5=SUB),
    ],
    ids=["missing", "empty", "null", "text", "nan", "negative", "other name", "less than recorded"],
)
async def test_totals_that_cannot_be_used_add_nothing(model_usage):
    first = _result(MAIN, claude_opus_5_5=MAIN)
    last = ResultMessage("last", _usage((0, 0, 0, 0)), model_usage=model_usage)
    exporter = await _run_with([_answer("m1"), first, last])
    assert _main(exporter) == [(OPUS, MAIN)]
    assert _extra(exporter) == []
    query = next(s for s in exporter.get_finished_spans() if s.name == "ClaudeAgent.query")
    assert query.attributes["output.value"] == "last"


async def test_a_model_the_totals_do_not_name_keeps_its_usage():
    """A gateway can answer with a name of its own. Then the two can't be compared."""
    exporter = await _run_with([_answer("m1", "proxy"), _result(MAIN, claude_opus_5_5=BOTH)])
    assert _main(exporter) == [("proxy", MAIN)]
    assert _extra(exporter) == []


async def test_usage_is_recorded_when_the_query_fails_after_its_result():
    """Recent Agent SDK versions raise after the result of a query that went over budget."""
    messages = [_answer("m1"), _result(MAIN, claude_opus_5_5=BOTH), RuntimeError("over budget")]
    provider, exporter = _provider()

    async def fake_query(*, prompt, options=None, transport=None):
        for m in messages:
            if isinstance(m, Exception):
                raise m
            yield m

    with pytest.raises(RuntimeError, match="over budget"):
        async for _ in wrap_query(fake_query, provider)(prompt="hello"):
            pass
    assert _main(exporter) == [(OPUS, MAIN)]
    assert _extra(exporter) == [(OPUS, SUB)]
    query = next(s for s in exporter.get_finished_spans() if s.name == "ClaudeAgent.query")
    assert (query.status.status_code.name, query.events[0].name) == ("ERROR", "exception")


class _FailingProcessor(SimpleSpanProcessor):
    """An app's own processor that can't handle some span."""

    def __init__(self, name):
        super().__init__(InMemorySpanExporter())
        self._name = name

    def on_end(self, span):
        if span.name == self._name:
            raise ValueError("no output")


@pytest.mark.parametrize("name", ["anthropic.messages.create", "ClaudeAgent.unattributed_usage"])
async def test_errors_at_the_end_do_not_reach_the_app(name):
    messages = [_answer("m1"), _result(MAIN, claude_opus_5_5=BOTH)]
    exporter = await _run_with(messages, processor=_FailingProcessor(name))
    assert exporter.get_finished_spans()[-1].name == "ClaudeAgent.query"


# --- ClaudeSDKClient (persistent streaming client) path ---------------------


def _make_fake_client_cls(receive=None, query=None):
    """A stand-in for ClaudeSDKClient: query() stashes the prompt, and
    receive_response() replays the instance's preset message list.

    ``receive`` / ``query`` override those methods to simulate errors,
    cancellation, or non-string prompts.
    """

    class FakeClient:
        def __init__(self, options=None, msgs=None):
            self.options = options
            self._msgs = msgs or []
            self.disconnected = False

        async def connect(self, prompt=None):
            self._last_prompt = prompt

        async def disconnect(self):
            self.disconnected = True

    if query is None:

        async def _default_query(self, prompt, session_id="default"):
            self._last_prompt = prompt

        FakeClient.query = _default_query
    else:
        FakeClient.query = query

    if receive is None:

        async def _default_receive(self):
            for m in self._msgs:
                yield m

        FakeClient.receive_response = _default_receive
    else:
        FakeClient.receive_response = receive

    return FakeClient


def _wrap_fake_client(provider, receive=None, query=None):
    return _wrap_client_cls(_make_fake_client_cls(receive=receive, query=query), provider)


def _wrap_client_cls(cls, provider):
    wq, wr, wd = wrap_client(cls, provider)
    cls.query, cls.receive_response, cls.disconnect = wq, wr, wd
    cls.connect = wrap_connect(cls.connect)
    return cls


@pytest.mark.asyncio
async def test_client_turn_creates_root_and_llm_spans():
    """A query()/receive_response() turn produces the same span shape as query():
    one ClaudeAgent.query root with the LLM span nested under it."""
    provider, exporter = _provider()
    cls = _wrap_fake_client(provider)
    messages = [
        AssistantMessage(
            [TextBlock("answer")],
            model="claude-sonnet-4",
            message_id="m1",
            usage={"input_tokens": 10, "output_tokens": 5},
        ),
        ResultMessage(
            result="done", usage={"input_tokens": 10, "output_tokens": 200}, total_cost_usd=0.5
        ),
    ]
    client = cls(options=None, msgs=messages)
    await client.query("hello")
    async for _ in client.receive_response():
        pass

    spans = exporter.get_finished_spans()
    roots = [s for s in spans if s.parent is None]
    assert len(roots) == 1 and roots[0].name == "ClaudeAgent.query"
    llm = _llm_spans(exporter)
    assert llm, "expected an anthropic.messages.create LLM span on the client path"
    total = sum((s.attributes.get(LLM_COMPLETION) or 0) for s in llm)
    assert total == 200, f"expected 200 (ResultMessage total), got {total}"
    # LLM span nests under the query root.
    assert llm[0].parent is not None and llm[0].parent.span_id == roots[0].context.span_id


@pytest.mark.asyncio
async def test_client_multi_turn_creates_separate_roots():
    """Each turn on a persistent client is its own root span."""
    provider, exporter = _provider()
    cls = _wrap_fake_client(provider)
    messages = [
        AssistantMessage([TextBlock("a")], model="m", message_id="m1", usage={"input_tokens": 1}),
        ResultMessage(result="r", usage={"input_tokens": 1, "output_tokens": 2}),
    ]
    client = cls(options=None, msgs=messages)
    for _ in range(2):
        await client.query("hi")
        async for _ in client.receive_response():
            pass

    roots = [s for s in exporter.get_finished_spans() if s.name == "ClaudeAgent.query"]
    assert len(roots) == 2, f"expected 2 turn roots, got {len(roots)}"


async def _turn(client, *messages):
    client._msgs = list(messages)
    await client.query("hi")
    return [m async for m in client.receive_response()]


def _times(counts, n):
    return tuple(n * count for count in counts)


def _first_turn(total=BOTH):
    return _answer("m1"), _result(MAIN, claude_opus_5_5=total)


def _second_turn():
    """Its totals have both turns."""
    return _answer("m2"), _result(MAIN, claude_opus_5_5=_times(BOTH, 2))


async def _connected(options=None, prompt=None):
    provider, exporter = _provider()
    client = _wrap_fake_client(provider)(options=options)
    await client.connect(prompt)
    return client, exporter


async def test_client_turns_do_not_count_earlier_turns_again():
    client, exporter = await _connected()
    await _turn(client, *_first_turn())
    assert _extra(exporter) == [(OPUS, SUB)]
    exporter.clear()
    # No subagent in this turn.
    both_and_main = tuple(a + b for a, b in zip(BOTH, MAIN))
    await _turn(client, _answer("m2"), _result(MAIN, claude_opus_5_5=both_and_main))
    assert (_main(exporter), _extra(exporter)) == ([(OPUS, MAIN)], [])
    exporter.clear()
    total = tuple(a + b for a, b in zip(both_and_main, BOTH))
    await _turn(client, _answer("m3"), _result(MAIN, claude_opus_5_5=total))
    assert (_main(exporter), _extra(exporter)) == ([(OPUS, MAIN)], [(OPUS, SUB)])


@pytest.mark.parametrize(
    ("options", "prompt"),
    [({"resume": "session"}, None), ({"extra_args": {"continue": None}}, None), ({}, "first")],
    ids=["resumed", "extra_args", "connected with a prompt"],
)
async def test_client_first_turn_adds_nothing_if_the_totals_can_have_more(options, prompt):
    options = Options(**options)
    client, exporter = await _connected(options, prompt)
    # What the session started with doesn't change when the app reuses its options.
    options.resume = options.extra_args = None
    await _turn(client, *_first_turn())
    assert (_main(exporter), _extra(exporter)) == ([(OPUS, MAIN)], [])
    # From here on, the totals at the start of a turn are known.
    exporter.clear()
    await _turn(client, *_second_turn())
    assert (_main(exporter), _extra(exporter)) == ([(OPUS, MAIN)], [(OPUS, SUB)])


async def test_client_with_a_custom_transport_adds_nothing_at_first():
    provider, exporter = _provider()
    client = _wrap_fake_client(provider)()
    client._custom_transport = object()
    await client.connect()
    await _turn(client, *_first_turn())
    assert (_main(exporter), _extra(exporter)) == ([(OPUS, MAIN)], [])


async def test_instrumented_clients_have_their_own_totals(monkeypatch):
    provider, exporter = _provider()
    module = SimpleNamespace(query=None, ClaudeSDKClient=_make_fake_client_cls())
    monkeypatch.setitem(sys.modules, "claude_agent_sdk", module)
    monkeypatch.setattr(claude_agent_sdk, "_WRAPPED", False)
    claude_agent_sdk.instrument_claude_agent_sdk(provider)
    first, second = module.ClaudeSDKClient(), module.ClaudeSDKClient()
    await first.connect()
    await second.connect()
    await _turn(first, *_first_turn())
    await _turn(second, *_first_turn())
    await _turn(first, *_second_turn())
    assert _extra(exporter) == [(OPUS, SUB)] * 3


async def test_client_that_was_connected_before_instrumentation_adds_nothing_at_first():
    provider, exporter = _provider()
    cls = _make_fake_client_cls()
    client = cls()
    await client.connect()
    _wrap_client_cls(cls, provider)
    await _turn(client, *_first_turn())
    assert (_main(exporter), _extra(exporter)) == ([(OPUS, MAIN)], [])


async def test_client_that_cannot_be_tracked_still_connects():
    cls = _make_fake_client_cls()
    cls.__hash__ = None
    client = cls()
    await wrap_connect(cls.connect)(client, "first")
    assert client._last_prompt == "first"


async def _left_early(client):
    await _turn(client, _answer("m0"))


async def _cleared(client):
    await _turn(client, *_first_turn())
    await _turn(client, ResultMessage("", _usage((0, 0, 0, 0)), model_usage={}))


async def _without_usage(client):
    await _turn(client, _answer("m0"), ResultMessage("", model_usage={}))


async def _with_a_missing_count(client):
    result = _result(MAIN, claude_opus_5_5=BOTH)
    del result.model_usage[OPUS]["inputTokens"]
    await _turn(client, _answer("m0"), result)


async def _untraced(client):
    client._msgs = [_result(MAIN, claude_opus_5_5=BOTH)]
    assert [m async for m in client.receive_response()]


@pytest.mark.parametrize(
    "before", [_left_early, _cleared, _without_usage, _with_a_missing_count, _untraced]
)
async def test_client_turn_after_an_unknown_one_adds_nothing(before):
    client, exporter = await _connected()
    await before(client)
    exporter.clear()
    await _turn(client, *_second_turn())
    assert (_main(exporter), _extra(exporter)) == ([(OPUS, MAIN)], [])


async def test_client_stream_that_is_closed_late_does_not_end_the_next_turn():
    """After a break, Python closes the stream only once the event loop gets to it."""
    client, exporter = await _connected()
    client._msgs = list(_first_turn())
    await client.query("one")
    stream = client.receive_response()
    async for message in stream:
        if isinstance(message, ResultMessage):
            break
    client._msgs = list(_second_turn())
    await client.query("two")
    await stream.aclose()
    assert [m async for m in client.receive_response()]
    assert _main(exporter) == [(OPUS, MAIN)] * 2
    assert _extra(exporter) == [(OPUS, SUB)] * 2


async def test_client_goes_on_from_its_totals_if_connecting_again_fails():
    async def failing_connect(self, prompt=None):
        raise ValueError("bad options")

    client, exporter = await _connected()
    await _turn(client, *_first_turn())
    with pytest.raises(ValueError, match="bad options"):
        await wrap_connect(failing_connect)(client)
    exporter.clear()
    await _turn(client, *_second_turn())
    assert (_main(exporter), _extra(exporter)) == ([(OPUS, MAIN)], [(OPUS, SUB)])


async def test_client_that_connects_again_starts_from_zero():
    client, exporter = await _connected()
    await _turn(client, *_first_turn())
    await client.disconnect()
    await client.connect()
    exporter.clear()
    await _turn(client, *_first_turn())
    assert (_main(exporter), _extra(exporter)) == ([(OPUS, MAIN)], [(OPUS, SUB)])


@pytest.mark.asyncio
async def test_client_receive_without_query_is_passthrough():
    """receive_response with no active turn yields messages untraced, no crash."""
    provider, exporter = _provider()
    cls = _wrap_fake_client(provider)
    client = cls(options=None, msgs=[ResultMessage(result="r")])
    got = [m async for m in client.receive_response()]
    assert len(got) == 1
    assert exporter.get_finished_spans() == ()


@pytest.mark.asyncio
async def test_client_disconnect_ends_dangling_turn():
    """query() with no consumed response still has its span closed on disconnect()."""
    provider, exporter = _provider()
    cls = _wrap_fake_client(provider)
    client = cls(options=None, msgs=[])
    await client.query("hello")
    assert exporter.get_finished_spans() == (), "span should still be open before disconnect"
    await client.disconnect()
    roots = [s for s in exporter.get_finished_spans() if s.name == "ClaudeAgent.query"]
    assert len(roots) == 1, "disconnect must close the dangling turn span"
    assert client.disconnected is True, "original disconnect must still run"


@pytest.mark.asyncio
async def test_client_cancelled_error_in_stream_is_suppressed():
    """A CancelledError leaked by the subprocess transport (e.g. anyio cleanup
    when subagents finish) ends the turn cleanly and is NOT propagated."""
    provider, exporter = _provider()

    async def receive_then_cancel(self):
        for m in self._msgs:
            yield m
        raise asyncio.CancelledError()

    cls = _wrap_fake_client(provider, receive=receive_then_cancel)
    msgs = [
        AssistantMessage([TextBlock("a")], model="m", message_id="m1", usage={"input_tokens": 1}),
        ResultMessage(result="r", usage={"input_tokens": 1, "output_tokens": 2}),
    ]
    client = cls(options=None, msgs=msgs)
    await client.query("hello")
    got = [m async for m in client.receive_response()]  # must not raise
    assert len(got) == 2
    roots = [s for s in exporter.get_finished_spans() if s.name == "ClaudeAgent.query"]
    assert len(roots) == 1, "turn span must still be closed after a suppressed cancel"
    assert roots[0].status.status_code.name != "ERROR"


@pytest.mark.asyncio
async def test_client_async_iterable_prompt_is_handled():
    """A non-string (AsyncIterable) prompt is accepted; the turn still traces and
    no input.value is recorded for it."""
    provider, exporter = _provider()
    cls = _wrap_fake_client(provider)
    msgs = [
        AssistantMessage([TextBlock("a")], model="m", message_id="m1", usage={"input_tokens": 1}),
        ResultMessage(result="r", usage={"input_tokens": 1, "output_tokens": 2}),
    ]

    async def prompt_stream():
        yield {"type": "user", "message": {"role": "user", "content": "hi"}}

    client = cls(options=None, msgs=msgs)
    await client.query(prompt_stream())  # async iterable, not str
    async for _ in client.receive_response():
        pass

    roots = [s for s in exporter.get_finished_spans() if s.name == "ClaudeAgent.query"]
    assert len(roots) == 1
    assert "input.value" not in (roots[0].attributes or {})
    assert _llm_spans(exporter), "LLM span should still be produced for a streamed prompt"


@pytest.mark.asyncio
async def test_client_error_in_stream_marks_span_error_and_propagates():
    """A genuine exception mid-stream is re-raised and the turn span is ERROR."""
    provider, exporter = _provider()

    async def receive_then_raise(self):
        for m in self._msgs:
            yield m
        raise ValueError("boom")

    cls = _wrap_fake_client(provider, receive=receive_then_raise)
    msgs = [
        AssistantMessage([TextBlock("a")], model="m", message_id="m1", usage={"input_tokens": 1})
    ]
    client = cls(options=None, msgs=msgs)
    await client.query("hello")
    with pytest.raises(ValueError, match="boom"):
        async for _ in client.receive_response():
            pass

    roots = [s for s in exporter.get_finished_spans() if s.name == "ClaudeAgent.query"]
    assert len(roots) == 1
    assert roots[0].status.status_code.name == "ERROR"


@pytest.mark.asyncio
async def test_client_query_send_error_marks_span_error_and_propagates():
    """If query() (send) raises, the turn span is closed as ERROR and the error propagates."""
    provider, exporter = _provider()

    async def query_raises(self, prompt, session_id="default"):
        raise RuntimeError("send failed")

    cls = _wrap_fake_client(provider, query=query_raises)
    client = cls(options=None, msgs=[])
    with pytest.raises(RuntimeError, match="send failed"):
        await client.query("hello")

    roots = [s for s in exporter.get_finished_spans() if s.name == "ClaudeAgent.query"]
    assert len(roots) == 1
    assert roots[0].status.status_code.name == "ERROR"


# --- usage since the last result, from Agent SDK 0.2.173 on -------------------


def _since(result, **by_model):
    """The result with the usage since the one before, as the wrapped parser returns it."""
    result.model_usage_since_last_result = _model_usage(**by_model)
    return result


EARLIER = _times(BOTH, 5)  # what the session used before the query
ALL = tuple(a + b for a, b in zip(EARLIER, BOTH))


@pytest.mark.parametrize(
    "options",
    [
        {"resume": "session"},
        {"continue_conversation": True},
        {"extra_args": {"resume": "session"}},
        {"cli_path": "/usr/local/bin/claude"},
        {"transport": object()},
        {},
    ],
    ids=lambda options: next(iter(options), "resumed by other code"),
)
async def test_a_resumed_session_has_its_own_usage_only(options):
    last = _result(MAIN, claude_opus_5_5=ALL, claude_haiku_5_5=SUB)
    messages = [
        _answer("m1"),
        _answer("s1", HAIKU, parent="t1"),
        _since(last, claude_opus_5_5=BOTH, claude_haiku_5_5=SUB),
    ]
    exporter = await _run_with(messages, Options(**options), options.get("transport"))
    assert _main(exporter) == [(OPUS, MAIN)]
    assert _extra(exporter) == [(OPUS, SUB), (HAIKU, SUB)]


async def test_usage_since_the_last_result_adds_up():
    totals = {"claude_opus_5_5": ALL, "claude_haiku_5_5": SUB}
    messages = [
        _answer("m1"),
        _since(_result(MAIN, **totals), claude_opus_5_5=MAIN),
        _since(_result(MAIN, **totals), claude_opus_5_5=MAIN, claude_haiku_5_5=SUB),
        _since(_result((0, 0, 0, 0), **totals)),
    ]
    exporter = await _run_with(messages, Options(resume="session"))
    assert _main(exporter) == [(OPUS, _times(MAIN, 2))]
    assert _extra(exporter) == [(HAIKU, SUB)]


async def test_a_model_that_only_the_usage_since_the_last_result_names_is_recorded():
    """Its name is missing in the totals. The other models still get their usage."""
    last = _result(MAIN, claude_opus_5_5=MAIN, claude_haiku_5_5=SUB)
    last = _since(last, claude_opus_5_5=MAIN, claude_sonnet_5_5=SUB, claude_haiku_5_5=SUB)
    exporter = await _run_with([_answer("m1"), last])
    assert _main(exporter) == [(OPUS, MAIN)]
    assert _extra(exporter) == [("claude-sonnet-5-5", SUB), (HAIKU, SUB)]


@pytest.mark.parametrize("totals", [{}, {"claude_opus_5_5": ALL, "claude_haiku_5_5": SUB}])
async def test_a_turns_usage_is_split_by_the_usage_since_the_last_result(totals):
    """Also if the result has no totals."""
    last = ResultMessage("done", _usage(BOTH), model_usage=_model_usage(**totals) or None)
    last = _since(last, claude_opus_5_5=MAIN, claude_haiku_5_5=SUB)
    messages = [_answer("m1"), _answer("m2", HAIKU), last]
    exporter = await _run_with(messages, Options(resume="session"))
    assert _main(exporter) == []
    assert _extra(exporter) == [(OPUS, MAIN), (HAIKU, SUB)]


async def test_usage_before_a_clear_is_kept():
    """/clear sets the totals back to 0."""
    messages = [
        _answer("m1"),
        _since(_result(MAIN, claude_opus_5_5=BOTH), claude_opus_5_5=BOTH),
        _since(_result((0, 0, 0, 0))),
        _answer("m2"),
        _since(_result(MAIN, claude_opus_5_5=BOTH), claude_opus_5_5=BOTH),
    ]
    exporter = await _run_with(messages)
    assert _main(exporter) == [(OPUS, MAIN), (OPUS, MAIN)]
    assert _extra(exporter) == [(OPUS, _times(SUB, 2))]


@pytest.mark.parametrize(
    "since", [None, "text", {OPUS: None}, _model_usage(claude_opus_5_5=(-1, -1, -1, -1))]
)
async def test_the_totals_are_used_if_a_result_lacks_its_own_usage(since):
    first = _since(_result(MAIN, claude_opus_5_5=BOTH), claude_opus_5_5=BOTH)
    last = _result(MAIN, claude_opus_5_5=_times(BOTH, 2))
    last.model_usage_since_last_result = since
    messages = [_answer("m1"), first, _answer("m2"), last]

    exporter = await _run_with(messages)
    assert _main(exporter) == [(OPUS, MAIN), (OPUS, MAIN)]
    assert _extra(exporter) == [(OPUS, _times(SUB, 2))]

    # Those of a resumed session can't be used.
    exporter = await _run_with(messages, Options(resume="session"))
    assert _main(exporter) == [(OPUS, MAIN), (OPUS, MAIN)]
    assert _extra(exporter) == []


async def test_each_turn_of_a_resumed_client_has_its_own_usage():
    client, exporter = await _connected(Options(resume="session"))
    for n in range(2):
        total = tuple(a + b for a, b in zip(EARLIER, _times(BOTH, n + 1)))
        result = _since(_result(MAIN, claude_opus_5_5=total), claude_opus_5_5=BOTH)
        await _turn(client, _answer(f"m{n}"), result)
        assert (_main(exporter), _extra(exporter)) == ([(OPUS, MAIN)], [(OPUS, SUB)])
        exporter.clear()


def _parser(data):
    if data["type"] == "broken":
        raise ValueError("broken")
    return ResultMessage("done") if data["type"] == "result" else UserMessage("hi")


def test_the_parser_keeps_the_usage_since_the_last_result():
    parse = claude_agent_sdk.wrap_parse_message(_parser)
    since = _model_usage(claude_opus_5_5=MAIN)
    message = parse({"type": "result", "model_usage_since_last_result": since})
    assert message.model_usage_since_last_result == since
    assert not hasattr(parse({"type": "result"}), "model_usage_since_last_result")
    assert not hasattr(parse({"type": "user"}), "model_usage_since_last_result")
    with pytest.raises(ValueError, match="broken"):
        parse({"type": "broken"})


@pytest.mark.parametrize("parsed", [None, SimpleNamespace(model_usage_since_last_result="own")])
def test_the_parser_returns_what_the_agent_sdk_made(parsed):
    """For example once ResultMessage has the field itself."""
    parse = claude_agent_sdk.wrap_parse_message(lambda data: parsed)
    assert parse({"type": "result", "model_usage_since_last_result": {}}) is parsed
    assert parsed is None or parsed.model_usage_since_last_result == "own"


@pytest.mark.parametrize("moved", [None, "message_parser", "client"])
def test_every_reference_to_the_parser_is_wrapped(monkeypatch, moved):
    modules = {
        name: SimpleNamespace(parse_message=_parser) for name in ("message_parser", "client")
    }
    if moved:
        del modules[moved].parse_message
    sdk = SimpleNamespace(query=None, __path__=[])
    monkeypatch.setitem(sys.modules, "claude_agent_sdk", sdk)
    monkeypatch.setitem(sys.modules, "claude_agent_sdk._internal", SimpleNamespace(__path__=[]))
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, f"claude_agent_sdk._internal.{name}", module)
    monkeypatch.setattr(claude_agent_sdk, "_WRAPPED", False)
    claude_agent_sdk.instrument_claude_agent_sdk(_provider()[0])
    assert sdk.query is not None
    for name, module in modules.items():
        if name != moved:
            message = module.parse_message({"type": "result", "model_usage_since_last_result": {}})
            assert message.model_usage_since_last_result == {}
