"""Regression tests: one ADK model call counted by both ADK's call_llm span and the model's client.

ADK records each model call on its call_llm span, with the response's usage. Anthropic's SDK records
the same call again inside it (it traces every API call on its own), and so do the client
integrations: OPENAI under LiteLLM, ANTHROPIC and GOOGLE_GENAI. traceroot would price both.

Each scenario runs in a fresh process, because tracer providers and instrumentation are process-wide.
"""

import asyncio
import importlib.util
import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

import pytest

# find_spec("google.adk") imports "google" first, and raises when that is missing.
pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("google") is None
    or importlib.util.find_spec("google.adk") is None
    or importlib.util.find_spec("anthropic") is None,
    reason="google-adk or anthropic not installed",
)
needs_litellm = pytest.mark.skipif(
    importlib.util.find_spec("litellm") is None, reason="litellm not installed"
)

ADK_SCOPE = "openinference.instrumentation.google_adk"
NATIVE_SCOPE = "com.anthropic.sdk.python"
OPENAI_SCOPE = "openinference.instrumentation.openai"
CLIENT_SCOPES = (
    OPENAI_SCOPE,
    "openinference.instrumentation.anthropic",
    "openinference.instrumentation.google_genai",
)
INPUT_TOKENS = 598
OUTPUT_TOKENS = 53
CACHE_READ = 100
CACHE_WRITE = 50


def run_scenario(name):
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(
            ("ANTHROPIC_", "OPENAI_", "GOOGLE_", "GEMINI_", "TRACEROOT_", "OTEL_", "OPENINFERENCE_")
        )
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


@pytest.mark.parametrize("scenario", ["claude", "claude_stream", "claude_imported_first"])
def test_claude_call_counts_once(scenario):
    data = run_scenario(scenario)
    assert data["requests"] == 1
    assert data["usage_scopes"] == [ADK_SCOPE]
    assert data["input_tokens"] == INPUT_TOKENS
    assert data["output_tokens"] == OUTPUT_TOKENS
    assert data["native_spans"] == 0


@pytest.mark.parametrize(
    "scenario", ["claude_with_anthropic", "gemini_with_genai", "gemini_stream_with_genai"]
)
def test_call_counts_once_with_the_client_integration(scenario):
    data = run_scenario(scenario)
    assert data["requests"] == 1
    assert data["usage_scopes"] == [ADK_SCOPE]
    assert data["input_tokens"] == INPUT_TOKENS
    assert data["output_tokens"] == OUTPUT_TOKENS
    assert data["client_spans"] == 0


def test_gemini_cache_creation_kept_in_a_marked_call():
    # Creating a context cache is a request of its own, not the model call being recorded.
    data = run_scenario("genai_cache_and_model_call")
    assert data["genai_spans"] == ["Caches.create"]


def test_other_client_call_kept_in_a_marked_call():
    # A mark names the clients its call goes through; another client's call in the block (a
    # callback's or a task's own) is not the recorded one.
    data = run_scenario("anthropic_call_in_a_gemini_call")
    assert data["genai_spans"] == []
    assert data["usage_scopes"] == [CLIENT_SCOPES[1]]


@needs_litellm
def test_litellm_call_counts_once_with_the_openai_integration():
    data = run_scenario("litellm_openai")
    assert data["requests"] == 1
    assert data["usage_scopes"] == [ADK_SCOPE]
    assert data["input_tokens"] == INPUT_TOKENS
    assert data["output_tokens"] == OUTPUT_TOKENS
    assert data["client_spans"] == 0


@pytest.mark.parametrize(
    "scenario",
    [
        "before_model_callback_call",
        "after_model_callback_call",
        "judge_model_in_after_model_callback",
        "guard_sending_adk_request_in_before_model_callback",
        "call_between_chunks",
    ],
)
def test_own_call_inside_call_llm_is_kept(scenario):
    # Model callbacks run inside call_llm, and so does the caller's code between a stream's chunks;
    # a request made there is not the model call ADK records.
    data = run_scenario(scenario)
    assert data["requests"] == 2
    assert sorted(data["usage_scopes"]) == [NATIVE_SCOPE, ADK_SCOPE]
    assert data["input_tokens"] == 2 * INPUT_TOKENS
    assert data["output_tokens"] == 2 * OUTPUT_TOKENS


def test_cache_usage_moves_to_call_llm():
    # Anthropic's span had the cache breakdown; ingest prices cached tokens from it.
    data = run_scenario("claude_cache")
    assert data["usage_scopes"] == [ADK_SCOPE]
    assert data["input_tokens"] == INPUT_TOKENS + CACHE_READ + CACHE_WRITE
    assert data["cache_read"] == CACHE_READ
    assert data["cache_write"] == CACHE_WRITE
    assert data["native_spans"] == 0


def test_client_span_kept_after_uninstrument():
    # Another OpenInference ADK instrumentor's call_llm span may not reach traceroot's export.
    data = run_scenario("adk_uninstrumented")
    assert data["requests"] == 1
    assert data["usage_scopes"] == [NATIVE_SCOPE]


def test_client_span_kept_when_adk_was_instrumented_elsewhere_first():
    # The app's own OpenInference ADK instrumentor sends call_llm to a provider traceroot does not
    # export.
    data = run_scenario("adk_instrumented_elsewhere")
    assert data["requests"] == 1
    assert data["usage_scopes"] == [NATIVE_SCOPE]


def test_claude_client_span_kept_before_adk_2_8():
    # AnthropicLlm's usage leaves out the cache reads and writes before ADK 2.8.
    data = run_scenario("claude_adk_2_7")
    assert data["requests"] == 1
    assert sorted(data["usage_scopes"]) == [NATIVE_SCOPE, ADK_SCOPE]


def test_client_span_kept_under_a_custom_model():
    # A model of the user's own may report no usage; its client span is then the only record.
    data = run_scenario("custom_model")
    assert data["requests"] == 1
    assert data["usage_scopes"] == [NATIVE_SCOPE]
    assert data["input_tokens"] == INPUT_TOKENS


def test_client_span_kept_when_a_model_is_called_outside_an_agent():
    # No call_llm span records the call then.
    data = run_scenario("model_called_directly")
    assert data["requests"] == 1
    assert data["usage_scopes"] == [NATIVE_SCOPE]
    assert data["input_tokens"] == INPUT_TOKENS


def test_failure_to_wrap_a_model_class_does_not_break_the_import(caplog):
    from traceroot.instrumentation import google_adk

    with patch.object(google_adk, "wrap_function_wrapper", side_effect=AttributeError("Gemini")):
        google_adk._wrap_model_class("google.adk.models.google_llm", "Gemini", frozenset())(None)
    assert "could not wrap ADK's Gemini" in caplog.text


# --- Runs in the fresh process --------------------------------------------------------------------

CLAUDE = "claude-sonnet-4-6"
MESSAGE = {
    "id": "msg_offline",
    "type": "message",
    "role": "assistant",
    "content": [{"type": "text", "text": "offline mock"}],
    "model": CLAUDE,
    "stop_reason": "end_turn",
    "stop_sequence": None,
    "usage": {"input_tokens": INPUT_TOKENS, "output_tokens": OUTPUT_TOKENS},
}
EVENTS = [
    {
        "type": "message_start",
        "message": {
            **MESSAGE,
            "content": [],
            "stop_reason": None,
            "usage": {"input_tokens": INPUT_TOKENS, "output_tokens": 0},
        },
    },
    {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
    {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "offline"}},
    {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": " mock"}},
    {"type": "content_block_stop", "index": 0},
    {
        "type": "message_delta",
        "delta": {"stop_reason": "end_turn", "stop_sequence": None},
        "usage": {"output_tokens": OUTPUT_TOKENS},
    },
    {"type": "message_stop"},
]
SSE_BODY = "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in EVENTS)
COMPLETION = {
    "id": "chatcmpl-offline",
    "object": "chat.completion",
    "created": 0,
    "model": "gpt-4o-mini",
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "offline mock"},
            "finish_reason": "stop",
        }
    ],
    "usage": {
        "prompt_tokens": INPUT_TOKENS,
        "completion_tokens": OUTPUT_TOKENS,
        "total_tokens": INPUT_TOKENS + OUTPUT_TOKENS,
    },
}
GEMINI = {
    "candidates": [
        {"content": {"role": "model", "parts": [{"text": "offline mock"}]}, "finishReason": "STOP"}
    ],
    "usageMetadata": {
        "promptTokenCount": INPUT_TOKENS,
        "candidatesTokenCount": OUTPUT_TOKENS,
        "totalTokenCount": INPUT_TOKENS + OUTPUT_TOKENS,
    },
    "modelVersion": "gemini-2.0-flash",
}
# A stream: text first, then the usage on the last chunk, as the Gemini API sends it.
GEMINI_SSE = "".join(
    f"data: {json.dumps(chunk)}\r\n\r\n"
    for chunk in (
        {"candidates": [{"content": {"role": "model", "parts": [{"text": "offline"}]}}]},
        GEMINI,
    )
)
CACHED_CONTENT = {
    "name": "cachedContents/offline",
    "model": "models/gemini-2.0-flash",
    "usageMetadata": {"totalTokenCount": INPUT_TOKENS},
}
RAW_CALL = {
    "model": CLAUDE,
    "max_tokens": 100,
    "messages": [{"role": "user", "content": "offline mock request"}],
}


def serve(requests, *, cache=False):
    """Anthropic's and OpenAI's APIs on localhost: ADK builds its model clients itself."""
    message = MESSAGE
    if cache:
        usage = {
            **MESSAGE["usage"],
            "cache_read_input_tokens": CACHE_READ,
            "cache_creation_input_tokens": CACHE_WRITE,
        }
        message = {**MESSAGE, "usage": usage}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["content-length"])))
            requests.append(self.path)
            if self.path.endswith("/chat/completions"):
                reply, kind = json.dumps(COMPLETION), "application/json"
            elif ":streamGenerateContent" in self.path:
                reply, kind = GEMINI_SSE, "text/event-stream"
            elif ":generateContent" in self.path:
                reply, kind = json.dumps(GEMINI), "application/json"
            elif self.path.endswith("/cachedContents"):
                reply, kind = json.dumps(CACHED_CONTENT), "application/json"
            elif body.get("stream"):
                reply, kind = SSE_BODY, "text/event-stream"
            else:
                reply, kind = json.dumps(message), "application/json"
            data = reply.encode()
            self.send_response(200)
            self.send_header("content-type", kind)
            self.send_header("content-length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{server.server_port}"


def raw_call():
    import anthropic

    anthropic.Anthropic(max_retries=0).messages.create(**RAW_CALL)


def run_agent(model, *, stream=False, on_event=None, **agent_options):
    from google.adk.agents import LlmAgent
    from google.adk.agents.run_config import RunConfig, StreamingMode
    from google.adk.runners import InMemoryRunner
    from google.genai import types

    agent = LlmAgent(name="offline", model=model, instruction="be brief", **agent_options)
    runner = InMemoryRunner(agent=agent, app_name="offline")
    config = RunConfig(streaming_mode=StreamingMode.SSE if stream else StreamingMode.NONE)

    async def run():
        session = await runner.session_service.create_session(
            app_name="offline", user_id="offline-user"
        )
        message = types.Content(role="user", parts=[types.Part(text="hi")])
        async for event in runner.run_async(
            user_id="offline-user", session_id=session.id, new_message=message, run_config=config
        ):
            if on_event:
                on_event(event)

    asyncio.run(run())


async def judge(**_):
    """A callback that asks a second model through one of ADK's own model classes."""
    from google.adk.models.anthropic_llm import AnthropicLlm
    from google.adk.models.llm_request import LlmRequest
    from google.genai import types

    request = LlmRequest(
        model=CLAUDE, contents=[types.Content(role="user", parts=[types.Part(text="judge")])]
    )
    async for _ in AnthropicLlm(model=CLAUDE).generate_content_async(request):
        pass


async def guard(callback_context, llm_request):
    """A callback that sends ADK's own request to a second model, through an ADK model class."""
    from google.adk.models.anthropic_llm import AnthropicLlm

    async for _ in AnthropicLlm(model=CLAUDE).generate_content_async(llm_request):
        pass


def custom_model():
    from google.adk.models.base_llm import BaseLlm
    from google.adk.models.llm_response import LlmResponse
    from google.genai import types

    class OwnModel(BaseLlm):
        """Calls the client itself and reports no usage."""

        async def generate_content_async(self, llm_request, stream=False):
            import anthropic

            reply = await anthropic.AsyncAnthropic(max_retries=0).messages.create(**RAW_CALL)
            text = types.Part(text=reply.content[0].text)
            yield LlmResponse(content=types.Content(role="model", parts=[text]))

    return OwnModel(model="own")


def summarize(requests, exporter):
    spans = exporter.get_finished_spans()

    def tokens(span, *keys):
        return next((span.attributes[k] for k in keys if k in span.attributes), 0)

    usage = [
        s
        for s in spans
        if any(k in s.attributes for k in ("llm.token_count.prompt", "gen_ai.usage.input_tokens"))
    ]
    return {
        "requests": len(requests),
        "usage_scopes": [s.instrumentation_scope.name for s in usage],
        "input_tokens": sum(
            tokens(s, "llm.token_count.prompt", "gen_ai.usage.input_tokens") for s in usage
        ),
        "output_tokens": sum(
            tokens(s, "llm.token_count.completion", "gen_ai.usage.output_tokens") for s in usage
        ),
        "native_spans": sum(s.instrumentation_scope.name.startswith(NATIVE_SCOPE) for s in spans),
        "cache_read": sum(
            s.attributes.get("llm.token_count.prompt_details.cache_read", 0) for s in usage
        ),
        "cache_write": sum(
            s.attributes.get("llm.token_count.prompt_details.cache_write", 0) for s in usage
        ),
        "client_spans": sum(s.instrumentation_scope.name in CLIENT_SCOPES for s in spans),
        "genai_spans": [s.name for s in spans if s.instrumentation_scope.name == CLIENT_SCOPES[2]],
    }


def run_mock(scenario):
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    import traceroot
    from traceroot import Integration

    requests = []
    base_url = serve(requests, cache=scenario == "claude_cache")
    os.environ.update(
        ANTHROPIC_BASE_URL=base_url,
        ANTHROPIC_API_KEY="offline-placeholder",
        GOOGLE_GEMINI_BASE_URL=base_url,
        GOOGLE_API_KEY="offline-placeholder",
    )
    if scenario == "claude_imported_first":
        import google.adk.models.anthropic_llm  # noqa: F401
    integrations = [Integration.GOOGLE_ADK]
    if scenario == "litellm_openai":
        integrations.append(Integration.OPENAI)
    elif scenario == "claude_with_anthropic":
        integrations.append(Integration.ANTHROPIC)
    elif scenario == "anthropic_call_in_a_gemini_call":
        integrations += [Integration.ANTHROPIC, Integration.GOOGLE_GENAI]
    elif scenario.startswith(("gemini_", "genai_")):
        integrations.append(Integration.GOOGLE_GENAI)
    if scenario == "adk_instrumented_elsewhere":
        from openinference.instrumentation.google_adk import GoogleADKInstrumentor
        from opentelemetry.sdk.trace import TracerProvider

        GoogleADKInstrumentor().instrument(tracer_provider=TracerProvider())
    if scenario == "claude_adk_2_7":
        from traceroot.instrumentation import google_adk

        google_adk._adk_version = lambda: (2, 7)
    exporter = InMemorySpanExporter()
    with patch("traceroot.transport.span_processor.OTLPSpanExporter", return_value=exporter):
        traceroot.initialize(
            api_key="offline-placeholder",
            host_url="http://offline.invalid",
            git_repo="offline/mock",
            git_ref="offline",
            integrations=integrations,
        )
        if scenario == "adk_uninstrumented":
            from openinference.instrumentation.google_adk import GoogleADKInstrumentor
            from opentelemetry.sdk.trace import TracerProvider

            from traceroot.instrumentation import google_adk

            google_adk.GoogleADKInstrumentor().uninstrument()
            GoogleADKInstrumentor().instrument(tracer_provider=TracerProvider())

        from google.adk.models.anthropic_llm import AnthropicLlm

        claude = AnthropicLlm(model=CLAUDE)
        if scenario in (
            "claude",
            "claude_imported_first",
            "claude_cache",
            "adk_uninstrumented",
            "adk_instrumented_elsewhere",
            "claude_adk_2_7",
            "claude_with_anthropic",
        ):
            run_agent(claude)
        elif scenario == "claude_stream":
            run_agent(claude, stream=True)
        elif scenario == "genai_cache_and_model_call":
            from google import genai
            from google.genai import types
            from opentelemetry import trace

            from traceroot.transport.span_processor import (
                GOOGLE_GENAI_CLIENT_SCOPES,
                mark_recorded_by,
            )

            client = genai.Client()

            # A model call an integration records, which first creates a context cache.
            @traceroot.observe(name="model call")
            def call():
                with mark_recorded_by(trace.get_current_span(), GOOGLE_GENAI_CLIENT_SCOPES):
                    client.caches.create(
                        model="gemini-2.0-flash",
                        config=types.CreateCachedContentConfig(system_instruction="be brief"),
                    )
                    client.models.generate_content(model="gemini-2.0-flash", contents="hi")

            call()
        elif scenario == "anthropic_call_in_a_gemini_call":
            from google import genai
            from opentelemetry import trace

            from traceroot.transport.span_processor import (
                GOOGLE_GENAI_CLIENT_SCOPES,
                mark_recorded_by,
            )

            client = genai.Client()

            # The block marks a Gemini call; an Anthropic call made inside it is its own.
            @traceroot.observe(name="model call")
            def call():
                with mark_recorded_by(trace.get_current_span(), GOOGLE_GENAI_CLIENT_SCOPES):
                    client.models.generate_content(model="gemini-2.0-flash", contents="hi")
                    raw_call()

            call()
        elif scenario == "gemini_with_genai":
            run_agent("gemini-2.0-flash")
        elif scenario == "gemini_stream_with_genai":
            run_agent("gemini-2.0-flash", stream=True)
        elif scenario == "litellm_openai":
            from google.adk.models.lite_llm import LiteLlm

            model = LiteLlm(
                model="openai/gpt-4o-mini", api_base=f"{base_url}/v1", api_key="offline-placeholder"
            )
            run_agent(model)
        elif scenario == "before_model_callback_call":
            run_agent(claude, before_model_callback=lambda **_: raw_call())
        elif scenario == "after_model_callback_call":
            run_agent(claude, after_model_callback=lambda **_: raw_call())
        elif scenario == "judge_model_in_after_model_callback":
            run_agent(claude, after_model_callback=judge)
        elif scenario == "guard_sending_adk_request_in_before_model_callback":
            from google.genai import types

            # The label ADK adds to its own request, set by the app (e.g. for billing).
            config = types.GenerateContentConfig(labels={"adk_agent_name": "billing"})
            run_agent(claude, before_model_callback=guard, generate_content_config=config)
        elif scenario == "call_between_chunks":
            calls = []

            def on_event(event):
                if event.partial and not calls:
                    calls.append(raw_call())

            run_agent(claude, stream=True, on_event=on_event)
        elif scenario == "model_called_directly":
            from google.adk.models.llm_request import LlmRequest
            from google.genai import types

            request = LlmRequest(
                model=CLAUDE,
                contents=[types.Content(role="user", parts=[types.Part(text="hi")])],
            )

            # The app's own span is current, and it records no usage.
            @traceroot.observe(name="app")
            async def call():
                return [response async for response in claude.generate_content_async(request)]

            asyncio.run(call())
        elif scenario == "custom_model":
            run_agent(custom_model())
        else:
            raise AssertionError(f"unknown scenario {scenario}")

        traceroot.flush()
        print(json.dumps(summarize(requests, exporter)))
        traceroot.shutdown()


if __name__ == "__main__":
    run_mock(sys.argv[1])
