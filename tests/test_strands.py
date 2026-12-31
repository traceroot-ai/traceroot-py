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
from functools import partial
from pathlib import Path
from unittest.mock import patch

import pytest
from opentelemetry.sdk.trace import ReadableSpan, SpanProcessor, TracerProvider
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
    # Not None, for which the backend estimates tokens.
    assert data["chat_input_tokens"] == [0]
    if scenario == "cancelled":  # Strands sets that 0 itself, so check the conversion too.
        assert data["agent_io"][0] == "question"
    assert data["input_tokens"] == INPUT_TOKENS + CACHED_TOKENS


@pytest.mark.skipif(
    importlib.util.find_spec("strands") is None
    or importlib.util.find_spec("strands.middleware") is None,
    reason="this Strands has no middleware",
)
def test_middleware_that_stops_at_the_last_event_keeps_the_providers_span():
    data = run_scenario("stopped_by_middleware")
    assert data["usage_scopes"] == [NATIVE_SCOPE]
    assert data["chat_input_tokens"] == [0]


def test_stopped_stream_without_a_provider_span_is_left_to_the_backend():
    data = run_scenario("stopped_early_untraced_model")
    assert data["usage_scopes"] == []
    assert data["chat_input_tokens"] == [None]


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
    # Every call in the mock has the same usage.
    assert data["input_tokens"] == len(data["usage_scopes"]) * (INPUT_TOKENS + CACHED_TOKENS)


@pytest.mark.parametrize(
    "scenario", ["agent_in_eval", "stopped_early_in_eval", "cancelled_in_eval"]
)
def test_eval_usage_is_what_the_trace_has(scenario):
    data = run_scenario(scenario)
    assert data["eval_usage"]["llm_calls"] == 1
    assert data["eval_usage"]["input_tokens"] == data["input_tokens"]
    assert data["input_tokens"] == INPUT_TOKENS + CACHED_TOKENS


def test_uninstrument_and_instrument_again():
    data = run_scenario("uninstrumented")
    assert sorted(data["usage_scopes"]) == [NATIVE_SCOPE, STRANDS_SCOPE]
    assert data["agent_io"] == ["", ""]

    data = run_scenario("instrumented_again")
    assert data["usage_scopes"] == [STRANDS_SCOPE]
    assert data["agent_io"] == ["question", "offline mock"]
    assert data["wrapped_again"] is False


def test_other_processors_get_strands_own_spans():
    data = run_scenario("host_processor")
    assert data["host_events"] == ["gen_ai.choice", "gen_ai.user.message"]
    assert data["agent_io"] == ["question", "offline mock"]


@pytest.mark.parametrize(
    "scenario",
    [
        "model_only",
        "strands_call_without_agent",
        "strands_call_in_app_chat_span",
        "strands_call_in_cycle_span",
    ],
)
def test_model_used_without_an_agent_keeps_the_native_span(scenario):
    data = run_scenario(scenario)
    assert data["usage_scopes"] == [NATIVE_SCOPE]
    assert data["input_tokens"] == INPUT_TOKENS + CACHED_TOKENS


def test_agent_that_is_not_sampled_still_runs():
    data = run_scenario("not_sampled")
    assert data["usage_scopes"] == []


def test_mistral_sdks_own_span_is_left_out():
    # Mistral's SDK emits it with MISTRAL_SDK_TELEMETRY=global.
    data = run_scenario("mistral_sdk_span")
    assert data["usage_scopes"] == [STRANDS_SCOPE]
    assert data["input_tokens"] == INPUT_TOKENS
    # Strands' Mistral model does not report it.
    assert data["cached_tokens"] == CACHED_TOKENS


def test_chain_in_custom_model_is_kept():
    data = run_scenario("chain_in_custom_model")
    assert data["usage_scopes"] == [STRANDS_SCOPE]
    assert "my_chain" in data["names"]


def test_metadata_is_only_what_the_application_set():
    data = run_scenario("agent")
    assert data["metadata"] == [""]


def test_using_trace_config_hides_the_inputs():
    data = run_scenario("hidden_inputs")
    assert "question" not in data["agent_io"][0]
    assert data["agent_io"][1] == "offline mock"


def test_second_client_on_the_provider_gets_the_same():
    data = run_scenario("second_client_hidden_inputs")
    assert data["usage_scopes"] == [STRANDS_SCOPE]
    assert "question" not in data["agent_io"][0]
    assert data["agent_io"][1] == "offline mock"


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
        ([0, 20], 20, []),  # the client's own retry
        ([10, 20], 0, [10, 20]),  # stopped
    ],
)
def test_held_spans_export_what_the_integration_does_not_have(ended, recorded_tokens, expected):
    held, _, exported = _held(*ended)
    held.settle(recorded_tokens)
    assert exported == expected


def test_span_held_for_two_exporters_counts_once():
    from traceroot.transport.span_processor import HeldSpans

    # Two clients can share the provider. Both get the same span.
    held, exported = HeldSpans(), []
    for total in (10, 20):
        span = ReadableSpan("call", attributes={"gen_ai.usage.input_tokens": total})
        for exporter in ("a", "b"):
            held.add(span, partial(exported.append, (exporter, total)))
    held.settle(20)
    assert exported == [("a", 10), ("b", 10)]


@pytest.mark.parametrize("tokens", ["20", [20]])
def test_held_span_whose_tokens_are_not_a_number(tokens):
    held, _, exported = _held(tokens)
    held.settle(20)
    assert exported == []


@pytest.mark.parametrize("recorded_tokens, expected", [(10, []), (0, [10])])
def test_held_span_that_ends_after_the_call(recorded_tokens, expected):
    held, end, exported = _held()
    held.settle(recorded_tokens)
    end(10)
    assert exported == expected


def test_held_spans_are_settled_once():
    held, end, exported = _held()
    held.settle(10)
    held.settle(0)  # shutdown() after the call.
    end(10)
    assert exported == []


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
            provider.get_tracer("app").start_span("app").end()
        provider.get_tracer(NATIVE_SCOPE).start_span("after the call").end()
        processor.force_flush()
        names = [span.name for span in exporter.get_finished_spans()]
        assert names == ["app", "after the call"]
        provider.shutdown()
    assert exporter.get_finished_spans()[-1].name == "messages.create"


@pytest.mark.parametrize(
    "total, ended, zeroed", [(0, False, True), (3, False, False), (0, True, False)]
)
def test_chat_span_is_zeroed_only_while_open_and_without_usage(total, ended, zeroed):
    from traceroot.instrumentation import strands
    from traceroot.transport.span_processor import _recording

    closed = []

    async def stream():
        try:
            _recording.get()[2].start()  # The provider's span.
            yield {
                "stop": (
                    "end_turn",
                    {},
                    {"totalTokens": total, "inputTokens": 0, "outputTokens": 0},
                )
            }
            yield {}
        finally:
            closed.append(True)

    async def stop_after_the_usage():
        events = strands._hold_provider_spans(stream(), chat)
        await anext(events)
        await anext(events)
        if ended:
            chat.end()
        await events.aclose()
        # Closed with the wrapper, not once it is garbage collected.
        assert closed == [True]

    chat = TracerProvider().get_tracer(STRANDS_SCOPE).start_span("chat")
    with patch.object(chat, "set_attributes", wraps=chat.set_attributes) as set_attributes:
        asyncio.run(stop_after_the_usage())
    assert set_attributes.called is zeroed


@pytest.mark.parametrize(
    "key",
    ["gen_ai.usage.cache_read.input_tokens", "llm.token_count.prompt_details.cache_read"],
)
def test_cached_tokens_only_the_provider_reports_are_kept(key):
    from traceroot.instrumentation import strands

    tracer = TracerProvider().get_tracer("test")
    chat = tracer.start_span("chat")
    strands._keep_cached_tokens(chat, tracer.start_span("provider", attributes={key: 60}))
    assert chat.attributes["gen_ai.usage.cache_read.input_tokens"] == 60


def test_usage_that_cannot_be_read_does_not_break_the_call():
    from traceroot.instrumentation import strands

    async def stream():
        yield {"stop": ("end_turn", {})}

    async def read():
        return [event async for event in strands._hold_provider_spans(stream(), chat)]

    chat = TracerProvider().get_tracer(STRANDS_SCOPE).start_span("chat")
    assert asyncio.run(read()) == [{"stop": ("end_turn", {})}]


def test_provider_that_runs_its_processors_in_threads_is_wrapped_once():
    from opentelemetry.sdk.trace import ConcurrentMultiSpanProcessor

    from traceroot.instrumentation import strands

    multi = ConcurrentMultiSpanProcessor()
    strands._keep_context(multi)
    submit = multi._submit_and_await
    strands._keep_context(multi)
    assert multi._submit_and_await is submit
    multi.shutdown()


@pytest.mark.parametrize("total, expected", [(35, 30), (15, 10), (0, 10)])
def test_cached_tokens_are_added_only_when_the_total_says_they_are_missing(total, expected):
    from traceroot.instrumentation.strands import _StrandsProcessor

    usage = {"input_tokens": 10, "output_tokens": 5, "cache_read.input_tokens": 20}
    attributes = {f"gen_ai.usage.{key}": value for key, value in usage.items()}
    attributes |= {"gen_ai.system": "strands-agents", "gen_ai.usage.total_tokens": total}
    span = ReadableSpan("chat", attributes=attributes)
    _StrandsProcessor().on_end(span)
    assert span.attributes["llm.token_count.prompt"] == expected


def test_gemini_request_scope_is_still_left_in_its_own_context():
    from traceroot.instrumentation import strands

    left = []
    strands._leave_request_scope(lambda *args: left.append(args), None, (None, None, None), {})
    assert left == [(None, None, None)]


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
    from opentelemetry.sdk.trace.sampling import ALWAYS_OFF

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
    if scenario == "not_sampled":
        trace.set_tracer_provider(TracerProvider(sampler=ALWAYS_OFF))

    exporter = InMemorySpanExporter()
    with patch("traceroot.transport.span_processor.OTLPSpanExporter", return_value=exporter):
        traceroot.initialize(
            api_key="test-key",
            integrations=integrations,
            redact=redact if scenario in ("redact", "concurrent_processors") else None,
        )

    if scenario == "second_client_hidden_inputs":
        exporter = InMemorySpanExporter()
        with patch("traceroot.transport.span_processor.OTLPSpanExporter", return_value=exporter):
            traceroot.TracerootClient(api_key="other-key")

    # Kept from the start: before 1.71, Strands may never end the span of a stopped stream.
    chat_spans = []

    class ChatSpans(SpanProcessor):
        def on_start(self, span, parent_context=None):
            if span.name == "chat":
                chat_spans.append(span)

    trace.get_tracer_provider().add_span_processor(ChatSpans())

    host_exporter = InMemorySpanExporter()
    wrapped_again = None
    if scenario in ("uninstrumented", "instrumented_again"):
        from strands.event_loop import streaming

        from traceroot.instrumentation.strands import StrandsInstrumentor

        process_stream = streaming.process_stream
        StrandsInstrumentor().uninstrument()
        if scenario == "instrumented_again":
            StrandsInstrumentor().instrument(tracer_provider=trace.get_tracer_provider())
        wrapped_again = streaming.process_stream is not process_stream
    if scenario == "host_processor":
        trace.get_tracer_provider().add_span_processor(SimpleSpanProcessor(host_exporter))

    from anthropic import AsyncAnthropic
    from openinference.instrumentation import using_trace_config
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

    def run_chain():
        tracer = trace.get_tracer("openinference.instrumentation.langchain")
        kind = {"openinference.span.kind": "CHAIN"}
        tracer.start_span("my_chain", attributes=kind).end()

    class ChainModel(AnthropicModel):
        async def stream(self, *args, **kwargs):
            run_chain()
            async for event in super().stream(*args, **kwargs):
                yield event

    if scenario == "raw_call_in_custom_model":
        model = CustomModel(client_args=client, model_id=MODEL, max_tokens=100)

    class UntracedModel(AnthropicModel):
        async def stream(self, *args, **kwargs):
            run_chain()
            yield {"messageStart": {"role": "assistant"}}
            yield {"contentBlockDelta": {"delta": {"text": "offline mock"}}}

    class MistralSpanModel(AnthropicModel):
        async def stream(self, *args, **kwargs):
            usage = {"gen_ai.usage.input_tokens": INPUT_TOKENS}
            usage["gen_ai.usage.output_tokens"] = OUTPUT_TOKENS
            usage["gen_ai.usage.cache_read.input_tokens"] = CACHED_TOKENS
            trace.get_tracer("mistralai_sdk_tracer").start_span("chat m", attributes=usage).end()
            yield {"messageStart": {"role": "assistant"}}
            yield {"contentBlockDelta": {"delta": {"text": "offline mock"}}}
            yield {"messageStop": {"stopReason": "end_turn"}}
            usage = {"inputTokens": INPUT_TOKENS, "outputTokens": OUTPUT_TOKENS}
            usage["totalTokens"] = INPUT_TOKENS + OUTPUT_TOKENS
            yield {"metadata": {"usage": usage, "metrics": {"latencyMs": 1}}}

    if scenario == "mistral_sdk_span":
        model = MistralSpanModel(client_args=client, model_id=MODEL, max_tokens=100)
    if scenario == "stopped_early_untraced_model":
        model = UntracedModel(client_args=client, model_id=MODEL, max_tokens=100)
    if scenario == "chain_in_custom_model":
        model = ChainModel(client_args=client, model_id=MODEL, max_tokens=100)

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
    elif scenario == "strands_call_in_app_chat_span":
        with trace.get_tracer("app").start_as_current_span("chat"):
            await strands_call()
    elif scenario == "strands_call_in_cycle_span":
        with trace.get_tracer(STRANDS_SCOPE).start_as_current_span("execute_event_loop_cycle"):
            await strands_call()
    else:
        agent = Agent(
            name="a",
            model=model,
            tools=[ask_claude] if scenario == "raw_call_in_tool" else [],
            callback_handler=None,
        )
        if scenario == "stopped_by_middleware":
            from strands.middleware import InvokeModelStage

            async def stop_at_last_event(context, call_model):
                async for event in call_model(context):
                    yield event
                    if "stop" in event:
                        return

            agent.add_middleware(InvokeModelStage, stop_at_last_event)
        attributes = {}
        if scenario in ("using_attributes", "concurrent_processors"):
            attributes = {"user_id": "user-1", "metadata": {"team": "x"}}
        hidden = {"hide_inputs": True} if "hidden_inputs" in scenario else {}
        with using_trace_config(**hidden), traceroot.using_attributes(**attributes):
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
                if scenario.startswith("cancelled"):
                    agent.cancel()
                if scenario.startswith("stopped_early"):
                    break
            await events.aclose()
            # Before 1.71, Strands leaves closing the stream to the event loop.
            await asyncio.sleep(0.1)

    trace.get_tracer_provider().force_flush()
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
        "cached_tokens": sum(
            s.attributes.get("llm.token_count.prompt_details.cache_read", 0) for s in used
        ),
        "agent_io": agent_io,
        "names": [s.name for s in spans],
        "wrapped_again": wrapped_again,
        "users": sorted({s.attributes.get("user.id", "") for s in spans}),
        "chat_input_tokens": [s.attributes.get("gen_ai.usage.input_tokens") for s in chat_spans],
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


def _run_in_eval(scenario):
    from traceroot.eval import usage

    case = usage.CaseUsage("case")
    with usage.armed(), usage.scope(case, usage.TASK):
        data = asyncio.run(_run(scenario))
    return {**data, "eval_usage": case.take()["task"]}


if __name__ == "__main__":
    name = sys.argv[1]
    data = _run_in_eval(name) if name.endswith("_in_eval") else asyncio.run(_run(name))
    print(json.dumps(data))
