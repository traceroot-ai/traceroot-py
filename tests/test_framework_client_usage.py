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
    for module in ("pydantic_ai", "agno", "anthropic", "google.genai")
}

PYDANTIC_AI_SCOPE = "pydantic-ai"
AGNO_SCOPE = "openinference.instrumentation.agno"
NATIVE_SCOPE = "com.anthropic.sdk.python"
CLIENT_SCOPES = (
    NATIVE_SCOPE,
    "openinference.instrumentation.anthropic",
    "openinference.instrumentation.google_genai",
)
INPUT_TOKENS = 598
OUTPUT_TOKENS = 53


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
RAW_CALL = {
    "model": CLAUDE,
    "max_tokens": 100,
    "messages": [{"role": "user", "content": "offline mock request"}],
}


def serve(requests):
    """Anthropic's and Gemini's APIs on localhost: the frameworks build their clients themselves."""

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["content-length"])))
            requests.append(self.path)
            if ":generateContent" in self.path:
                reply, kind = json.dumps(GEMINI), "application/json"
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


def summarize(requests, exporter):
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
    }


def run_pydantic_ai(scenario):
    from pydantic_ai import Agent

    model = f"anthropic:{CLAUDE}"
    if scenario.startswith("pydantic_ai_gemini"):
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


def run_agno(scenario):
    from agno.agent import Agent

    if scenario.startswith("agno_gemini"):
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
    )
    framework = scenario.split("_claude")[0].split("_gemini")[0]
    integrations = [{"pydantic_ai": Integration.PYDANTIC_AI, "agno": Integration.AGNO}[framework]]
    if "_gemini" in scenario:
        integrations.append(Integration.GOOGLE_GENAI)
    if scenario.endswith("_anthropic"):
        # OpenInference's Anthropic span then stands in for the SDK's own.
        integrations.append(Integration.ANTHROPIC)
    exporter = InMemorySpanExporter()
    with patch("traceroot.transport.span_processor.OTLPSpanExporter", return_value=exporter):
        traceroot.initialize(
            api_key="offline-placeholder",
            host_url="http://offline.invalid",
            git_repo="offline/mock",
            git_ref="offline",
            integrations=integrations,
        )
        if framework == "pydantic_ai":
            run_pydantic_ai(scenario)
        else:
            run_agno(scenario)
        traceroot.flush()
        print(json.dumps(summarize(requests, exporter)))
        traceroot.shutdown()


if __name__ == "__main__":
    run_mock(sys.argv[1])
