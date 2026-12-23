"""Integration.STRANDS on a real Strands agent and Claude client, with only the HTTP call mocked.

Each scenario runs in a fresh process, because tracer providers and instrumentation are process-wide.
"""

import asyncio
import contextlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("strands") is None, reason="strands-agents not installed"
)

STRANDS_SCOPE = "strands.telemetry.tracer"
NATIVE_SCOPE = "com.anthropic.sdk.python"
INPUT_TOKENS = 598
CACHED_TOKENS = 200
OUTPUT_TOKENS = 53


def run_scenario(name):
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("ANTHROPIC_", "TRACEROOT_", "OTEL_", "OPENINFERENCE_"))
    }
    result = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), name],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return json.loads(result.stdout.splitlines()[-1])


@pytest.mark.parametrize(
    "scenario", ["agent", "import_after_initialize", "provider_integration", "usage_without_total"]
)
def test_model_call_counts_once(scenario):
    # Anthropic's SDK traces the call itself, and so does Integration.ANTHROPIC.
    data = run_scenario(scenario)
    assert data["usage_scopes"] == [STRANDS_SCOPE]
    assert data["input_tokens"] == INPUT_TOKENS + CACHED_TOKENS
    assert data["output_tokens"] == OUTPUT_TOKENS
    assert data["agent_io"] == ["question", "offline mock"]


def test_redact_sees_the_openinference_attributes():
    data = run_scenario("redact")
    assert data["agent_io"] == ["***", "***"]


def test_provider_that_runs_its_processors_in_threads():
    # The threads have none of the caller's context, and could redact before the conversion.
    data = run_scenario("concurrent_processors")
    assert data["usage_scopes"] == [STRANDS_SCOPE]
    assert data["agent_io"] == ["***", "***"]
    assert data["users"] == ["user-1"]


def test_gemini_with_its_integration():
    data = run_scenario("gemini")
    assert data["usage_scopes"] == [STRANDS_SCOPE]
    assert data["input_tokens"] == INPUT_TOKENS
    assert data["agent_io"] == ["question", "offline mock"]


@pytest.mark.parametrize(
    "scenario", ["stopped_early", "stopped_early_provider_integration", "cancelled"]
)
def test_stopped_stream_keeps_the_providers_span(scenario):
    # Strands reads usage at the end of the stream; the provider's span has it from the start.
    data = run_scenario(scenario)
    assert len(data["usage_scopes"]) == 1
    assert STRANDS_SCOPE not in data["usage_scopes"]
    # Not None, for which the backend estimates tokens. Before 1.71 the chat span may never end.
    assert set(data["chat_input_tokens"]) <= {0}
    assert data["input_tokens"] == INPUT_TOKENS + CACHED_TOKENS


@pytest.mark.parametrize(
    "scenario",
    [
        "raw_call_between_events",
        "raw_call_in_tool",
        "raw_call_in_custom_model",
        "model_call_between_events",
        "structured_output_between_events",
        "strands_call_between_events",
    ],
)
def test_the_applications_own_call_is_kept(scenario):
    data = run_scenario(scenario)
    assert data["usage_scopes"].count(NATIVE_SCOPE) == 1
    assert STRANDS_SCOPE in data["usage_scopes"]


def test_other_processors_get_strands_own_spans():
    data = run_scenario("host_processor")
    assert data["host_events"] == ["gen_ai.choice", "gen_ai.user.message"]
    assert data["agent_io"] == ["question", "offline mock"]


@pytest.mark.parametrize("scenario", ["model_only", "strands_call_without_agent"])
def test_model_used_without_an_agent_keeps_the_native_span(scenario):
    data = run_scenario(scenario)
    assert data["usage_scopes"] == [NATIVE_SCOPE]


def test_using_attributes_reaches_every_strands_span():
    data = run_scenario("using_attributes")
    assert data["users"] == ["user-1"]
    assert data["metadata"] == ['{"team": "x"}']


def _held(*tokens):
    from traceroot.transport.span_processor import HeldSpans

    held, exported = HeldSpans(), []

    def end(total):
        attributes = {"gen_ai.usage.input_tokens": total}
        held.add(ReadableSpan("call", attributes=attributes), lambda: exported.append(total))

    for total in tokens:
        end(total)
    return held, end, exported


@pytest.mark.parametrize(
    "ended, recorded_tokens, expected",
    [
        ([10, 20], 30, []),  # one stream made of two requests
        ([10, 20], 20, [10]),  # a custom model's own call
        ([10, 20], 25, []),  # cannot tell which
        ([10, 20], 0, [10, 20]),  # stopped
    ],
)
def test_held_spans_export_what_the_integration_does_not_have(ended, recorded_tokens, expected):
    held, _, exported = _held(*ended)
    held.settle(recorded_tokens)
    assert exported == expected


@pytest.mark.parametrize("recorded_tokens, expected", [(10, []), (0, [10])])
def test_held_span_that_ends_after_the_call(recorded_tokens, expected):
    held, end, exported = _held()
    held.settle(recorded_tokens)
    end(10)
    assert exported == expected


def test_shutdown_during_a_call_exports_the_held_span(monkeypatch):
    from traceroot.transport import span_processor

    exporter = InMemorySpanExporter()
    monkeypatch.setattr(span_processor, "OTLPSpanExporter", lambda **_: exporter)
    processor = span_processor.TracerootSpanProcessor(api_key="k", host_url="http://localhost:9999")
    provider = TracerProvider()
    provider.add_span_processor(processor)
    held = span_processor.HeldSpans()
    with provider.get_tracer(STRANDS_SCOPE).start_as_current_span("chat") as chat:
        with span_processor.mark_recorded_by(chat, held=held):
            provider.get_tracer(NATIVE_SCOPE).start_span("messages.create").end()
        processor.force_flush()
        assert exporter.get_finished_spans() == ()
        provider.shutdown()
    assert [span.name for span in exporter.get_finished_spans()] == ["messages.create"]


def test_failure_to_wrap_a_model_does_not_break_its_import(caplog):
    from traceroot.instrumentation import strands

    with patch.object(strands, "wrap_function_wrapper", side_effect=AttributeError("stream")):
        strands._wrap("json", "loads", None)  # Already imported, so it is wrapped at once.
    assert "could not wrap json.loads" in caplog.text


# --- Runs in the fresh process --------------------------------------------------------------------

MODEL = "claude-sonnet-4-6"


def _respond(request):
    import httpx2

    body = json.loads(request.content)
    usage = {"input_tokens": INPUT_TOKENS, "output_tokens": OUTPUT_TOKENS}
    usage["cache_read_input_tokens"] = CACHED_TOKENS
    message = {"id": "msg", "type": "message", "role": "assistant", "model": MODEL}
    message |= {"content": [], "stop_reason": None, "stop_sequence": None, "usage": usage}
    if not body.get("stream"):
        return httpx2.Response(200, json=message | {"stop_reason": "end_turn"})
    # Ask for the tool, if there is one, on the first turn only.
    use_tool = bool(body.get("tools")) and len(body["messages"]) == 1
    if use_tool:
        block = {"type": "tool_use", "id": "t1", "name": "ask_claude", "input": {}}
        delta = {"type": "input_json_delta", "partial_json": "{}"}
    else:
        block = {"type": "text", "text": ""}
        delta = {"type": "text_delta", "text": "offline mock"}
    stop = {"stop_reason": "tool_use" if use_tool else "end_turn", "stop_sequence": None}
    events = [
        {"type": "message_start", "message": message},
        {"type": "content_block_start", "index": 0, "content_block": block},
        {"type": "content_block_delta", "index": 0, "delta": delta},
        {"type": "content_block_stop", "index": 0},
        {"type": "message_delta", "delta": stop, "usage": usage},
        {"type": "message_stop"},
    ]
    sse = "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events)
    return httpx2.Response(200, text=sse, headers={"content-type": "text/event-stream"})


def _respond_gemini(request):
    import httpx

    usage = {"promptTokenCount": INPUT_TOKENS, "candidatesTokenCount": OUTPUT_TOKENS}
    usage["totalTokenCount"] = INPUT_TOKENS + OUTPUT_TOKENS
    content = {"role": "model", "parts": [{"text": "offline mock"}]}
    chunk = {"candidates": [{"content": content, "finishReason": "STOP"}], "usageMetadata": usage}
    headers = {"content-type": "text/event-stream"}
    return httpx.Response(200, text=f"data: {json.dumps(chunk)}\n\n", headers=headers)


async def _run(scenario):
    import httpx2
    from opentelemetry import trace
    from opentelemetry.sdk.trace import ConcurrentMultiSpanProcessor, TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    import traceroot

    # A model imported after initialize() gets the wrapped process_stream for structured_output too.
    if scenario not in ("import_after_initialize", "structured_output_between_events"):
        import strands.models.anthropic  # noqa: F401

    def redact(attrs):
        return {k: "***" if k in ("input.value", "output.value") else v for k, v in attrs.items()}

    integrations = [traceroot.Integration.STRANDS]
    if "provider_integration" in scenario:
        integrations.append(traceroot.Integration.ANTHROPIC)
    if scenario == "gemini":
        integrations.append(traceroot.Integration.GOOGLE_GENAI)
    if scenario == "concurrent_processors":
        multi = ConcurrentMultiSpanProcessor(num_threads=4)
        trace.set_tracer_provider(TracerProvider(active_span_processor=multi))

    exporter = InMemorySpanExporter()
    with patch("traceroot.transport.span_processor.OTLPSpanExporter", return_value=exporter):
        traceroot.initialize(
            api_key="test-key",
            integrations=integrations,
            redact=redact if scenario in ("redact", "concurrent_processors") else None,
        )

    host_exporter = InMemorySpanExporter()
    if scenario == "host_processor":
        trace.get_tracer_provider().add_span_processor(SimpleSpanProcessor(host_exporter))

    from anthropic import AsyncAnthropic
    from pydantic import BaseModel
    from strands import Agent, tool
    from strands.event_loop.streaming import stream_messages
    from strands.models.anthropic import AnthropicModel

    client = {
        "api_key": "offline",
        "http_client": httpx2.AsyncClient(transport=httpx2.MockTransport(_respond)),
    }
    model = AnthropicModel(client_args=client, model_id=MODEL, max_tokens=100)
    if scenario == "gemini":
        import httpx
        from strands.models.gemini import GeminiModel

        transport = httpx.MockTransport(_respond_gemini)
        options = {"async_client_args": {"transport": transport}}
        model = GeminiModel(
            client_args={"api_key": "offline", "http_options": options},
            model_id="gemini-2.5-flash",
        )

    async def raw_call():
        messages = [{"role": "user", "content": "raw"}]
        await AsyncAnthropic(**client).messages.create(
            model=MODEL, max_tokens=100, messages=messages
        )

    class Answer(BaseModel):
        text: str

    class CustomModel(AnthropicModel):
        async def stream(self, *args, **kwargs):
            await raw_call()
            async for event in super().stream(*args, **kwargs):
                yield event

    if scenario == "raw_call_in_custom_model":
        model = CustomModel(client_args=client, model_id=MODEL, max_tokens=100)

    question = [{"role": "user", "content": [{"text": "question"}]}]

    async def stream_model():
        async for _ in AnthropicModel(client_args=client, model_id=MODEL, max_tokens=100).stream(
            question
        ):
            pass

    async def strands_call():
        # As Strands does to summarize a conversation.
        async for _ in stream_messages(model, None, question, []):
            pass

    class ModelWithoutTotal(AnthropicModel):
        async def stream(self, *args, **kwargs):
            async for event in super().stream(*args, **kwargs):
                if "metadata" in event:
                    event["metadata"]["usage"]["totalTokens"] = 0
                yield event

    if scenario == "usage_without_total":
        model = ModelWithoutTotal(client_args=client, model_id=MODEL, max_tokens=100)

    @tool
    async def ask_claude() -> str:
        """Ask Claude."""
        await raw_call()
        return "done"

    if scenario == "model_only":
        await stream_model()
    elif scenario == "strands_call_without_agent":
        with trace.get_tracer("app").start_as_current_span("app"):
            await strands_call()
    else:
        agent = Agent(
            name="a",
            model=model,
            tools=[ask_claude] if scenario == "raw_call_in_tool" else [],
            callback_handler=None,
        )
        attributes = {}
        if scenario in ("using_attributes", "concurrent_processors"):
            attributes = {"user_id": "user-1", "metadata": {"team": "x"}}
        with traceroot.using_attributes(**attributes):
            events = agent.stream_async("question")
            async for event in events:
                if "data" not in event:
                    continue
                if scenario == "raw_call_between_events":
                    await raw_call()
                if scenario == "model_call_between_events":
                    await stream_model()
                if scenario == "strands_call_between_events":
                    await strands_call()
                if scenario == "structured_output_between_events":
                    with contextlib.suppress(ValueError):  # The mock never calls the output tool.
                        async for _ in model.structured_output(Answer, question):
                            pass
                if scenario == "cancelled":
                    agent.cancel()
                if scenario.startswith("stopped_early"):
                    break
            await events.aclose()
            # Before 1.71, Strands leaves closing the stream to the event loop.
            await asyncio.sleep(0.1)

    traceroot.flush()
    spans = exporter.get_finished_spans()

    # The backend reads llm.token_count.* first, and skips the total on the agent span.
    def tokens(span, openinference, native):
        attrs = span.attributes
        return attrs.get(f"llm.token_count.{openinference}") or attrs.get(f"gen_ai.usage.{native}")

    used = [s for s in spans if s.name != "invoke_agent a" and tokens(s, "prompt", "input_tokens")]
    agent_io = [
        s.attributes.get(key, "").strip()
        for s in spans
        if s.name == "invoke_agent a"
        for key in ("input.value", "output.value")
    ]
    return {
        "usage_scopes": [s.instrumentation_scope.name for s in used],
        "input_tokens": sum(tokens(s, "prompt", "input_tokens") for s in used),
        "output_tokens": sum(tokens(s, "completion", "output_tokens") or 0 for s in used),
        "agent_io": agent_io,
        "users": sorted({s.attributes.get("user.id", "") for s in spans}),
        "chat_input_tokens": [
            s.attributes.get("llm.token_count.prompt") for s in spans if s.name == "chat"
        ],
        "host_events": sorted(
            {
                e.name
                for s in host_exporter.get_finished_spans()
                if s.name == "chat"
                for e in s.events
            }
        ),
        "metadata": sorted({s.attributes.get("metadata", "") for s in spans}),
    }


if __name__ == "__main__":
    print(json.dumps(asyncio.run(_run(sys.argv[1]))))
