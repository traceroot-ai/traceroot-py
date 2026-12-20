"""Regression tests: a framework's model call counted again by a client other than OpenAI's.

Pydantic AI and Agno record each model call as an LLM span with token counts. Anthropic's SDK traces
the same call inside it by itself, so a Claude call was stored twice with only the framework's
integration on; with GOOGLE_GENAI on, so was a Gemini call.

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


def _installed(module):
    # find_spec("google.genai") imports "google" first, and raises when that is missing.
    parent = module.partition(".")[0]
    return (
        importlib.util.find_spec(parent) is not None
        and importlib.util.find_spec(module) is not None
    )


needs = {
    module: pytest.mark.skipif(not _installed(module), reason=f"{module} not installed")
    for module in ("pydantic_ai", "agno", "anthropic", "google.genai", "mistralai", "boto3")
}

PYDANTIC_AI_SCOPE = "pydantic-ai"
AGNO_SCOPE = "openinference.instrumentation.agno"
NATIVE_SCOPE = "com.anthropic.sdk.python"
CLIENT_SCOPES = (
    NATIVE_SCOPE,
    "openinference.instrumentation.anthropic",
    "openinference.instrumentation.google_genai",
    "openinference.instrumentation.mistralai",
    "mistralai_sdk_tracer",
    "openinference.instrumentation.bedrock",
)
INPUT_TOKENS = 598
OUTPUT_TOKENS = 53


def run_scenario(name):
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(
            (
                "ANTHROPIC_",
                "OPENAI_",
                "GOOGLE_",
                "GEMINI_",
                "MISTRAL_",
                "AWS_",
                "TRACEROOT_",
                "OTEL_",
                "OPENINFERENCE_",
            )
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


@needs["pydantic_ai"]
@needs["anthropic"]
@pytest.mark.parametrize("scenario", ["pydantic_ai_claude", "pydantic_ai_claude_stream"])
def test_pydantic_ai_claude_call_counts_once(scenario):
    data = run_scenario(scenario)
    assert data["requests"] == 1
    assert data["usage_scopes"] == [PYDANTIC_AI_SCOPE]
    assert data["input_tokens"] == INPUT_TOKENS
    assert data["output_tokens"] == OUTPUT_TOKENS
    assert data["client_spans"] == 0


@needs["agno"]
@needs["anthropic"]
@pytest.mark.parametrize("scenario", ["agno_claude", "agno_claude_stream", "agno_claude_anthropic"])
def test_agno_claude_call_counts_once(scenario):
    data = run_scenario(scenario)
    assert data["requests"] == 1
    assert data["usage_scopes"] == [AGNO_SCOPE]
    assert data["input_tokens"] == INPUT_TOKENS
    assert data["output_tokens"] == OUTPUT_TOKENS
    assert data["client_spans"] == 0


@needs["pydantic_ai"]
@needs["google.genai"]
@pytest.mark.parametrize("scenario", ["pydantic_ai_gemini", "pydantic_ai_gemini_stream"])
def test_pydantic_ai_gemini_call_counts_once_with_the_google_genai_integration(scenario):
    data = run_scenario(scenario)
    assert data["requests"] == 1
    assert data["usage_scopes"] == [PYDANTIC_AI_SCOPE]
    assert data["input_tokens"] == INPUT_TOKENS
    assert data["output_tokens"] == OUTPUT_TOKENS
    assert data["client_spans"] == 0


@needs["agno"]
@needs["google.genai"]
@pytest.mark.parametrize("scenario", ["agno_gemini", "agno_gemini_stream"])
def test_agno_gemini_call_counts_once_with_the_google_genai_integration(scenario):
    data = run_scenario(scenario)
    assert data["requests"] == 1
    assert data["usage_scopes"] == [AGNO_SCOPE]
    assert data["input_tokens"] == INPUT_TOKENS
    assert data["output_tokens"] == OUTPUT_TOKENS
    assert data["client_spans"] == 0


@needs["pydantic_ai"]
@needs["agno"]
@needs["mistralai"]
@needs["boto3"]
@pytest.mark.parametrize(
    "scenario", ["pydantic_ai_mistral", "agno_mistral", "pydantic_ai_bedrock", "agno_bedrock"]
)
def test_call_counts_once_with_the_mistral_or_bedrock_integration(scenario):
    data = run_scenario(scenario)
    assert data["requests"] == 1
    assert data["usage_scopes"] == [PYDANTIC_AI_SCOPE if "pydantic" in scenario else AGNO_SCOPE]
    assert data["input_tokens"] == INPUT_TOKENS
    assert data["output_tokens"] == OUTPUT_TOKENS
    assert data["client_spans"] == 0


@needs["pydantic_ai"]
@needs["agno"]
@needs["mistralai"]
@pytest.mark.parametrize(
    "scenario",
    [
        "agno_mistral_sdk_telemetry",
        "agno_mistral_sdk_telemetry_and_client",
        "pydantic_ai_mistral_sdk_telemetry_and_client",
    ],
)
def test_mistral_call_counts_once_with_the_sdk_own_tracing(scenario):
    # MISTRAL_SDK_TELEMETRY=global makes Mistral's SDK trace each call by itself, as Anthropic's does;
    # with MISTRAL also on, its span sits inside OpenInference's Mistral span.
    data = run_scenario(scenario)
    assert data["requests"] == 1
    # Mistral's SDK did trace the call; traceroot left its span out.
    assert data["started_scopes"].count("mistralai_sdk_tracer") == 1
    assert data["usage_scopes"] == [AGNO_SCOPE if "agno" in scenario else PYDANTIC_AI_SCOPE]
    assert data["input_tokens"] == INPUT_TOKENS
    assert data["client_spans"] == 0


@needs["google.genai"]
@needs["anthropic"]
def test_other_client_call_under_a_left_out_client_span_is_kept():
    # A Gemini call left out as recorded runs a tool by itself, and the tool calls Claude: that
    # Anthropic span sits under the left-out Gemini span but is a request of its own.
    data = run_scenario("claude_call_under_gemini_call")
    # Two Gemini requests (the tool call, then the answer) and the tool's Claude request.
    assert data["requests"] == 3
    assert NATIVE_SCOPE in data["usage_scopes"]


@needs["boto3"]
def test_bedrock_retrieval_kept_in_a_marked_call():
    # A knowledge-base retrieval is a request of its own, not the model call being recorded.
    data = run_scenario("bedrock_retrieve_and_model_call")
    assert data["bedrock_spans"] == ["bedrock.retrieve"]


@needs["agno"]
@needs["anthropic"]
def test_claude_call_outside_a_framework_model_call_is_kept():
    # The app's own Claude call next to an agent run is not inside a framework's LLM span.
    data = run_scenario("agno_claude_and_raw_call")
    assert data["requests"] == 2
    assert sorted(data["usage_scopes"]) == [NATIVE_SCOPE, AGNO_SCOPE]


# --- Runs in the fresh process --------------------------------------------------------------------

CLAUDE = "claude-sonnet-4-6"
GEMINI_MODEL = "gemini-2.0-flash"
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
    {"type": "content_block_stop", "index": 0},
    {
        "type": "message_delta",
        "delta": {"stop_reason": "end_turn", "stop_sequence": None},
        "usage": {"output_tokens": OUTPUT_TOKENS},
    },
    {"type": "message_stop"},
]
SSE_BODY = "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in EVENTS)
GEMINI = {
    "candidates": [
        {"content": {"role": "model", "parts": [{"text": "offline mock"}]}, "finishReason": "STOP"}
    ],
    "usageMetadata": {
        "promptTokenCount": INPUT_TOKENS,
        "candidatesTokenCount": OUTPUT_TOKENS,
        "totalTokenCount": INPUT_TOKENS + OUTPUT_TOKENS,
    },
    "modelVersion": GEMINI_MODEL,
}
# Mistral's chat completions reply, in OpenAI's shape.
MISTRAL = {
    "id": "cmpl-offline",
    "object": "chat.completion",
    "created": 0,
    "model": "mistral-small-latest",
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
CONVERSE = {
    "output": {"message": {"role": "assistant", "content": [{"text": "offline mock"}]}},
    "stopReason": "end_turn",
    "usage": {
        "inputTokens": INPUT_TOKENS,
        "outputTokens": OUTPUT_TOKENS,
        "totalTokens": INPUT_TOKENS + OUTPUT_TOKENS,
    },
    "metrics": {"latencyMs": 1},
}
BEDROCK_MODEL = "anthropic.claude-3-haiku-20240307-v1:0"
GEMINI_TOOL_CALL = {
    "candidates": [
        {
            "content": {
                "role": "model",
                "parts": [{"functionCall": {"name": "lookup", "args": {"city": "Paris"}}}],
            },
            "finishReason": "STOP",
        }
    ],
    "usageMetadata": GEMINI["usageMetadata"],
    "modelVersion": GEMINI_MODEL,
}
# Gemini replies to send before the default one, in order.
GEMINI_REPLIES = []
RAW_CALL = {
    "model": CLAUDE,
    "max_tokens": 100,
    "messages": [{"role": "user", "content": "offline mock request"}],
}


def serve(requests):
    """Anthropic's, Gemini's, Mistral's and Bedrock's APIs on localhost."""

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["content-length"])))
            requests.append(self.path)
            if self.path.endswith("/converse"):
                reply, kind = json.dumps(CONVERSE), "application/json"
            elif self.path.endswith("/retrieve"):
                reply, kind = json.dumps({"retrievalResults": []}), "application/json"
            elif self.path.endswith("/chat/completions"):
                reply, kind = json.dumps(MISTRAL), "application/json"
            elif ":generateContent" in self.path:
                reply = json.dumps(GEMINI_REPLIES.pop(0) if GEMINI_REPLIES else GEMINI)
                kind = "application/json"
            elif ":streamGenerateContent" in self.path:
                reply, kind = f"data: {json.dumps(GEMINI)}\r\n\r\n", "text/event-stream"
            elif body.get("stream"):
                reply, kind = SSE_BODY, "text/event-stream"
            else:
                reply, kind = json.dumps(MESSAGE), "application/json"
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


def summarize(requests, exporter, started=()):
    spans = exporter.get_finished_spans()

    def tokens(span, *keys):
        return next((span.attributes[k] for k in keys if k in span.attributes), 0)

    usage = [
        s
        for s in spans
        if any(k in s.attributes for k in ("llm.token_count.prompt", "gen_ai.usage.input_tokens"))
        and s.attributes.get("gen_ai.operation.name") != "invoke_agent"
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
        "client_spans": sum(s.instrumentation_scope.name.startswith(CLIENT_SCOPES) for s in spans),
        # Every span started on the provider, traceroot's left-out ones included.
        "started_scopes": list(started),
        "bedrock_spans": [
            s.name for s in spans if s.instrumentation_scope.name == CLIENT_SCOPES[-1]
        ],
    }


def bedrock_client(base_url):
    import boto3

    return boto3.client("bedrock-runtime", endpoint_url=base_url, region_name="us-east-1")


def run_pydantic_ai(scenario, base_url):
    from pydantic_ai import Agent

    model = f"anthropic:{CLAUDE}"
    if scenario.startswith("pydantic_ai_mistral"):
        from pydantic_ai.models.mistral import MistralModel
        from pydantic_ai.providers.mistral import MistralProvider

        provider = MistralProvider(api_key="offline-placeholder", base_url=base_url)
        model = MistralModel("mistral-small-latest", provider=provider)
    elif scenario == "pydantic_ai_bedrock":
        from pydantic_ai.models.bedrock import BedrockConverseModel
        from pydantic_ai.providers.bedrock import BedrockProvider

        provider = BedrockProvider(bedrock_client=bedrock_client(base_url))
        model = BedrockConverseModel(BEDROCK_MODEL, provider=provider)
    elif scenario.startswith("pydantic_ai_gemini"):
        from pydantic_ai.models.google import GoogleModel

        model = GoogleModel(GEMINI_MODEL)
    agent = Agent(model)
    if scenario.endswith("_stream"):

        async def stream():
            async with agent.run_stream("hi") as result:
                return await result.get_output()

        asyncio.run(stream())
    else:
        agent.run_sync("hi")


def run_agno(scenario, base_url):
    from agno.agent import Agent

    if scenario.startswith("agno_mistral"):
        from agno.models.mistral import MistralChat

        model = MistralChat(
            id="mistral-small-latest", api_key="offline-placeholder", endpoint=base_url
        )
    elif scenario == "agno_bedrock":
        from agno.models.aws import AwsBedrock

        model = AwsBedrock(id=BEDROCK_MODEL, client=bedrock_client(base_url))
    elif scenario.startswith("agno_gemini"):
        from agno.models.google import Gemini

        model = Gemini(id=GEMINI_MODEL)
    else:
        from agno.models.anthropic import Claude

        model = Claude(id=CLAUDE)
    agent = Agent(model=model)
    if scenario.endswith("_stream"):
        list(agent.run("hi", stream=True))
    else:
        agent.run("hi")
    if scenario == "agno_claude_and_raw_call":
        import anthropic

        anthropic.Anthropic(max_retries=0).messages.create(**RAW_CALL)


def run_bedrock_retrieve(base_url):
    """A recorded Bedrock model call that first retrieves from a knowledge base."""
    import boto3
    from opentelemetry import trace

    import traceroot
    from traceroot.transport.span_processor import BEDROCK_CLIENT_SCOPES, mark_recorded_by

    agents = boto3.client("bedrock-agent-runtime", endpoint_url=base_url, region_name="us-east-1")

    @traceroot.observe(name="model call")
    def call():
        with mark_recorded_by(trace.get_current_span(), BEDROCK_CLIENT_SCOPES):
            agents.retrieve(knowledgeBaseId="OFFLINEKB1", retrievalQuery={"text": "hi"})
            bedrock_client(base_url).converse(
                modelId=BEDROCK_MODEL, messages=[{"role": "user", "content": [{"text": "hi"}]}]
            )

    call()


def run_claude_under_gemini():
    """A recorded Gemini call that runs a Python tool itself, and the tool calls Claude."""
    import anthropic
    from google import genai
    from google.genai import types
    from opentelemetry import trace

    import traceroot
    from traceroot.transport.span_processor import GOOGLE_GENAI_CLIENT_SCOPES, mark_recorded_by

    def lookup(city: str) -> str:
        """Looks a city up."""
        return anthropic.Anthropic(max_retries=0).messages.create(**RAW_CALL).content[0].text

    # The first Gemini reply asks for the tool; google-genai runs it within its own call.
    GEMINI_REPLIES.append(GEMINI_TOOL_CALL)
    config = types.GenerateContentConfig(tools=[lookup])

    client = genai.Client()

    @traceroot.observe(name="model call")
    def call():
        with mark_recorded_by(trace.get_current_span(), GOOGLE_GENAI_CLIENT_SCOPES):
            client.models.generate_content(model=GEMINI_MODEL, contents="hi", config=config)

    call()


def run_mock(scenario):
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    import traceroot
    from traceroot import Integration

    requests = []
    base_url = serve(requests)
    os.environ.update(
        ANTHROPIC_BASE_URL=base_url,
        ANTHROPIC_API_KEY="offline-placeholder",
        GOOGLE_GEMINI_BASE_URL=base_url,
        GOOGLE_API_KEY="offline-placeholder",
        GEMINI_API_KEY="offline-placeholder",
        AWS_ACCESS_KEY_ID="offline-placeholder",
        AWS_SECRET_ACCESS_KEY="offline-placeholder",
    )
    framework = "pydantic_ai" if scenario.startswith("pydantic_ai") else "agno"
    integrations = [{"pydantic_ai": Integration.PYDANTIC_AI, "agno": Integration.AGNO}[framework]]
    if "_gemini" in scenario:
        integrations.append(Integration.GOOGLE_GENAI)
    if scenario == "claude_call_under_gemini_call":
        integrations = [Integration.GOOGLE_GENAI]
    if scenario.endswith("_anthropic"):
        # OpenInference's Anthropic span then stands in for the SDK's own.
        integrations.append(Integration.ANTHROPIC)
    if scenario.endswith(("_mistral", "_and_client")):
        integrations.append(Integration.MISTRAL)
    if scenario.endswith("_bedrock") or scenario.startswith("bedrock_"):
        integrations.append(Integration.BEDROCK)
    if "_sdk_telemetry" in scenario:
        os.environ["MISTRAL_SDK_TELEMETRY"] = "global"
    exporter = InMemorySpanExporter()
    with patch("traceroot.transport.span_processor.OTLPSpanExporter", return_value=exporter):
        traceroot.initialize(
            api_key="offline-placeholder",
            host_url="http://offline.invalid",
            git_repo="offline/mock",
            git_ref="offline",
            integrations=integrations,
        )
        from opentelemetry import trace
        from opentelemetry.sdk.trace import SpanProcessor

        started = []

        class Started(SpanProcessor):
            def on_start(self, span, parent_context=None):
                started.append(span.instrumentation_scope.name)

        trace.get_tracer_provider().add_span_processor(Started())
        if scenario == "bedrock_retrieve_and_model_call":
            run_bedrock_retrieve(base_url)
        elif scenario == "claude_call_under_gemini_call":
            run_claude_under_gemini()
        elif framework == "pydantic_ai":
            run_pydantic_ai(scenario, base_url)
        else:
            run_agno(scenario, base_url)
        traceroot.flush()
        print(json.dumps(summarize(requests, exporter, started)))
        traceroot.shutdown()


if __name__ == "__main__":
    run_mock(sys.argv[1])
