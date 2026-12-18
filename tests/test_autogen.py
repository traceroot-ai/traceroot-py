"""Integration.AUTOGEN on AG2 1.x, driven through a real AG2 agent with only the HTTP edge mocked."""

import asyncio
import importlib.util
import json

import httpx
import pytest
from opentelemetry import trace

pytestmark = pytest.mark.skipif(importlib.util.find_spec("ag2") is None, reason="ag2 not installed")

MODEL = "gpt-4o-mini"
USAGE = {"prompt_tokens": 598, "completion_tokens": 53, "total_tokens": 651}


def _completion(message, finish_reason, model=MODEL):
    return {
        "id": "chatcmpl-offline",
        "object": "chat.completion",
        "created": 0,
        "model": model,
        "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
        "usage": USAGE,
    }


TOOL_CALL = _completion(
    {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "call_offline",
                "type": "function",
                "function": {"name": "lookup", "arguments": json.dumps({"query": "hi"})},
            }
        ],
    },
    "tool_calls",
)
ANSWER = _completion({"role": "assistant", "content": "Sunny."}, "stop")


@pytest.fixture
def instrumented(memory_exporter):
    from traceroot.instrumentation._instrumentors import AutogenInstrumentor

    AutogenInstrumentor().instrument(tracer_provider=trace.get_tracer_provider())
    yield memory_exporter
    AutogenInstrumentor().uninstrument()


def _config(transport, model=MODEL):
    try:
        from ag2.config import OpenAICompletionsConfig as ChatConfig
    except ImportError:  # older 1.x releases named the Chat Completions config OpenAIConfig
        from ag2.config import OpenAIConfig as ChatConfig

    return ChatConfig(
        model=model,
        api_key="offline-placeholder",
        max_retries=0,
        http_client=httpx.AsyncClient(transport=transport),
    )


def _ask(*replies, tools=(), agent_middleware=(), setup=None, **ask_options):
    from ag2 import Agent

    queue = list(replies)
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json=queue.pop(0)))
    agent = Agent(
        "offline-agent",
        config=_config(transport),
        tools=list(tools),
        middleware=list(agent_middleware),
    )
    if setup is not None:
        setup(agent)
    if "config" in ask_options:
        ask_options["config"] = _config(transport, ask_options["config"])
    asyncio.run(agent.ask("hi", **ask_options))
    assert not queue


def _ag2_spans(exporter):
    return [
        s
        for s in exporter.get_finished_spans()
        if s.instrumentation_scope.name == "opentelemetry.instrumentation.ag2"
        and "gen_ai.operation.name" in s.attributes
    ]


def lookup(query: str) -> str:
    """Look something up."""
    return "found"


def test_ag2_1x_agent_is_traced(instrumented):
    # OpenInference's AG2 instrumentors refuse ag2>=1.0, so before this nothing was recorded.
    _ask(TOOL_CALL, ANSWER, tools=[lookup])
    spans = _ag2_spans(instrumented)
    ops = sorted(s.attributes["gen_ai.operation.name"] for s in spans)
    assert ops == ["chat", "chat", "execute_tool", "invoke_agent"]
    (agent,) = [s for s in spans if s.attributes["gen_ai.operation.name"] == "invoke_agent"]
    assert agent.attributes["gen_ai.agent.name"] == "offline-agent"
    chats = [s for s in spans if s.attributes["gen_ai.operation.name"] == "chat"]
    assert all(s.parent.span_id == agent.context.span_id for s in chats)
    assert [s.attributes["gen_ai.usage.input_tokens"] for s in chats] == [598, 598]
    assert [s.attributes["gen_ai.usage.output_tokens"] for s in chats] == [53, 53]
    assert all(s.attributes["gen_ai.request.model"] == MODEL for s in chats)
    assert all("gen_ai.input.messages" in s.attributes for s in chats)
    # AG2 1.0 records output messages only for a text reply, not for the tool-call one.
    assert "gen_ai.output.messages" in chats[-1].attributes
    (tool,) = [s for s in spans if s.attributes["gen_ai.operation.name"] == "execute_tool"]
    assert tool.attributes["gen_ai.tool.name"] == "lookup"
    assert "gen_ai.tool.call.arguments" in tool.attributes
    assert "gen_ai.tool.call.result" in tool.attributes


def _ops(exporter):
    return sorted(s.attributes["gen_ai.operation.name"] for s in _ag2_spans(exporter))


def test_agent_with_its_own_telemetry_is_traced_once(instrumented):
    from ag2.middleware import TelemetryMiddleware

    _ask(ANSWER, agent_middleware=[TelemetryMiddleware(agent_name="offline-agent")])
    assert _ops(instrumented) == ["chat", "invoke_agent"]


def test_telemetry_passed_per_call_is_traced_once(instrumented):
    from ag2.middleware import TelemetryMiddleware

    _ask(ANSWER, middleware=[TelemetryMiddleware(agent_name="offline-agent")])
    assert _ops(instrumented) == ["chat", "invoke_agent"]


def test_telemetry_added_after_construction_is_traced_once(instrumented):
    from ag2.middleware import TelemetryMiddleware

    _ask(ANSWER, setup=lambda agent: agent.add_middleware(TelemetryMiddleware()))
    assert _ops(instrumented) == ["chat", "invoke_agent"]


def test_telemetry_on_its_own_provider_leaves_ours(instrumented):
    # AG2's eval runner traces each case into a private provider of its own.
    from ag2.middleware import TelemetryMiddleware
    from opentelemetry.sdk.trace import TracerProvider

    _ask(ANSWER, middleware=[TelemetryMiddleware(tracer_provider=TracerProvider())])
    assert _ops(instrumented) == ["chat", "invoke_agent"]


def test_chat_span_names_the_model_of_a_per_call_config(instrumented):
    _ask(
        _completion({"role": "assistant", "content": "Sunny."}, "stop", "gpt-4.1"), config="gpt-4.1"
    )
    (chat,) = [
        s for s in _ag2_spans(instrumented) if s.attributes["gen_ai.operation.name"] == "chat"
    ]
    assert chat.attributes["gen_ai.request.model"] == "gpt-4.1"
    assert chat.name == "chat gpt-4.1"


@pytest.mark.parametrize(
    "setting",
    [
        "OPENINFERENCE_HIDE_INPUTS",
        "OPENINFERENCE_HIDE_OUTPUTS",
        "OPENINFERENCE_HIDE_INPUT_MESSAGES",
        "OPENINFERENCE_HIDE_OUTPUT_MESSAGES",
        "OPENINFERENCE_HIDE_INPUT_TEXT",
        "OPENINFERENCE_HIDE_OUTPUT_TEXT",
    ],
)
def test_hidden_inputs_keep_content_out_of_ag2_spans(monkeypatch, memory_exporter, setting):
    from traceroot.instrumentation._instrumentors import AutogenInstrumentor

    monkeypatch.setenv(setting, "true")
    AutogenInstrumentor().instrument(tracer_provider=trace.get_tracer_provider())
    try:
        _ask(TOOL_CALL, ANSWER, tools=[lookup])
    finally:
        AutogenInstrumentor().uninstrument()
    spans = _ag2_spans(memory_exporter)
    assert _ops(memory_exporter) == ["chat", "chat", "execute_tool", "invoke_agent"]
    # AG2 has one switch for all content, so each setting hides both sides.
    for key in (
        "gen_ai.input.messages",
        "gen_ai.output.messages",
        "gen_ai.tool.call.arguments",
        "gen_ai.tool.call.result",
    ):
        assert not any(key in s.attributes for s in spans), key


def test_each_model_request_gets_its_own_chat_span(instrumented):
    # Middleware that asks the model twice in one turn, as an output validator does on a retry.
    from ag2.middleware import BaseMiddleware, Middleware

    class AskTwice(BaseMiddleware):
        async def on_llm_call(self, call_next, events, context):
            await call_next(events, context)
            return await call_next(events, context)

    _ask(ANSWER, ANSWER, agent_middleware=[Middleware(AskTwice)])
    chats = [s for s in _ag2_spans(instrumented) if s.attributes["gen_ai.operation.name"] == "chat"]
    assert [s.attributes["gen_ai.usage.input_tokens"] for s in chats] == [598, 598]


def test_constructor_telemetry_on_its_own_provider_leaves_ours(instrumented):
    from ag2.middleware import TelemetryMiddleware
    from opentelemetry.sdk.trace import TracerProvider

    _ask(ANSWER, agent_middleware=[TelemetryMiddleware(tracer_provider=TracerProvider())])
    assert _ops(instrumented) == ["chat", "invoke_agent"]


def test_uninstrument_stops_tracing_existing_agents(instrumented):
    from traceroot.instrumentation._instrumentors import AutogenInstrumentor

    _ask(ANSWER, setup=lambda agent: AutogenInstrumentor().uninstrument())
    assert _ag2_spans(instrumented) == []


def test_uninstrument_stops_tracing_new_agents(instrumented):
    from traceroot.instrumentation._instrumentors import AutogenInstrumentor

    AutogenInstrumentor().uninstrument()
    _ask(ANSWER)
    assert _ag2_spans(instrumented) == []
