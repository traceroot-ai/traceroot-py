"""Token counts of cached calls, as the OpenInference releases this SDK requires record them.

A call that reads or writes the provider's prompt cache must reach TraceRoot with a prompt
count that includes the cache and with the cache counts next to it, or ingest prices it
wrong. Older OpenInference releases recorded these calls differently, and upgrading this SDK
does not upgrade a dependency that still meets the floor, so the floors must exclude them.

Each case drives the real framework and instrumentor in a subprocess (one tracer provider
per process) against a local HTTP server that stands in for the provider.
"""

import importlib.util
import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest.mock import patch

import pytest

# Bedrock and Anthropic report input net of cache: 498 uncached + 150 read + 50 written.
NET_USAGE = {"uncached": 498, "read": 150, "write": 50, "output": 53}
GROSS_PROMPT = 698


def run_case(case: str) -> list[dict]:
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(
            (
                "OPENAI_",
                "ANTHROPIC_",
                "AWS_",
                "GOOGLE_",
                "GEMINI_",
                "TRACEROOT_",
                "OTEL_",
                "OPENINFERENCE_",
            )
        )
    }
    result = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), case],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return json.loads(result.stdout.strip().splitlines()[-1])


def token_spans(spans: list[dict], scope: str) -> list[dict]:
    return [s for s in spans if s["scope"] == scope and "llm.token_count.prompt" in s["tokens"]]


@pytest.mark.skipif(
    importlib.util.find_spec("agents") is None, reason="openai-agents not installed"
)
@pytest.mark.parametrize("case", ["agents_chat", "agents_chat_stream"])
def test_openai_agents_chat_completions_keep_cache_and_reasoning(case):
    (span,) = token_spans(run_case(case), "openinference.instrumentation.openai_agents")
    tokens = span["tokens"]
    assert (tokens["llm.token_count.prompt"], tokens["llm.token_count.completion"]) == (598, 53)
    assert tokens.get("llm.token_count.prompt_details.cache_read") == 100
    assert tokens.get("llm.token_count.completion_details.reasoning") == 20


@pytest.mark.skipif(importlib.util.find_spec("boto3") is None, reason="boto3 not installed")
def test_bedrock_converse_prompt_includes_cache():
    (span,) = token_spans(run_case("bedrock_converse"), "openinference.instrumentation.bedrock")
    assert span["tokens"]["llm.token_count.prompt"] == GROSS_PROMPT
    assert span["tokens"]["llm.token_count.prompt_details.cache_read"] == NET_USAGE["read"]
    assert span["tokens"]["llm.token_count.prompt_details.cache_write"] == NET_USAGE["write"]


@pytest.mark.skipif(importlib.util.find_spec("agno") is None, reason="agno not installed")
def test_agno_claude_prompt_includes_cache():
    (span,) = token_spans(run_case("agno_claude"), "openinference.instrumentation.agno")
    assert span["tokens"]["llm.token_count.prompt"] == GROSS_PROMPT
    assert span["tokens"]["llm.token_count.prompt_details.cache_read"] == NET_USAGE["read"]
    assert span["tokens"]["llm.token_count.prompt_details.cache_write"] == NET_USAGE["write"]


@pytest.mark.skipif(
    importlib.util.find_spec("google.genai") is None, reason="google-genai not installed"
)
def test_google_genai_interactions_count_cached_tokens_once():
    # The Interactions API's total_input_tokens already includes total_cached_tokens.
    (span,) = token_spans(
        run_case("genai_interactions"), "openinference.instrumentation.google_genai"
    )
    assert span["tokens"]["llm.token_count.prompt"] == 1000
    assert span["tokens"]["llm.token_count.prompt_details.cache_read"] == 400
    assert span["tokens"]["llm.token_count.total"] == 1050


# ---------------------------------------------------------------------------
# Subprocess side
# ---------------------------------------------------------------------------


def _chat_completion_chunks() -> list[dict]:
    head = {"id": "c1", "object": "chat.completion.chunk", "created": 1, "model": "gpt-4o-mini"}
    return [
        {
            **head,
            "choices": [{"index": 0, "delta": {"role": "assistant", "content": "hi"}}],
        },
        {**head, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
        {**head, "choices": [], "usage": _openai_usage()},
    ]


def _openai_usage() -> dict:
    return {
        "prompt_tokens": 598,
        "completion_tokens": 53,
        "total_tokens": 651,
        "prompt_tokens_details": {"cached_tokens": 100},
        "completion_tokens_details": {"reasoning_tokens": 20},
    }


def _anthropic_events(message: dict) -> str:
    events = [
        {
            "type": "message_start",
            "message": {**message, "content": [], "stop_reason": None},
        },
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "hi"}},
        {"type": "content_block_stop", "index": 0},
        {
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn", "stop_sequence": None},
            "usage": {"output_tokens": NET_USAGE["output"]},
        },
        {"type": "message_stop"},
    ]
    return "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events)


class _Provider(BaseHTTPRequestHandler):
    """Answers OpenAI chat completions, Anthropic messages, Gemini interactions and Bedrock
    Converse."""

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["content-length"])) or b"{}")
        kind = "application/json"
        if self.path.endswith("/chat/completions"):
            if body.get("stream"):
                chunks = _chat_completion_chunks()
                data = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
                kind = "text/event-stream"
            else:
                data = json.dumps(
                    {
                        "id": "c1",
                        "object": "chat.completion",
                        "created": 1,
                        "model": "gpt-4o-mini",
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": "hi"},
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": _openai_usage(),
                    }
                )
        elif self.path.endswith("/interactions"):
            data = json.dumps(
                {
                    "id": "i1",
                    "status": "completed",
                    "model": "gemini-2.5-flash",
                    "steps": [
                        {"type": "model_output", "content": [{"type": "text", "text": "hi"}]}
                    ],
                    "usage": {
                        "total_input_tokens": 1000,
                        "total_cached_tokens": 400,
                        "total_output_tokens": 50,
                        "total_tokens": 1050,
                    },
                }
            )
        elif self.path.endswith("/v1/messages"):
            message = {
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-4-6",
                "content": [{"type": "text", "text": "hi"}],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {
                    "input_tokens": NET_USAGE["uncached"],
                    "output_tokens": NET_USAGE["output"],
                    "cache_read_input_tokens": NET_USAGE["read"],
                    "cache_creation_input_tokens": NET_USAGE["write"],
                },
            }
            if body.get("stream"):
                data, kind = _anthropic_events(message), "text/event-stream"
            else:
                data = json.dumps(message)
        else:  # Bedrock Converse: /model/<id>/converse
            data = json.dumps(
                {
                    "output": {"message": {"role": "assistant", "content": [{"text": "hi"}]}},
                    "stopReason": "end_turn",
                    "usage": {
                        "inputTokens": NET_USAGE["uncached"],
                        "outputTokens": NET_USAGE["output"],
                        "totalTokens": GROSS_PROMPT + NET_USAGE["output"],
                        "cacheReadInputTokens": NET_USAGE["read"],
                        "cacheWriteInputTokens": NET_USAGE["write"],
                    },
                    "metrics": {"latencyMs": 1},
                }
            )
        encoded = data.encode()
        self.send_response(200)
        self.send_header("content-type", kind)
        self.send_header("content-length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def log_message(self, *args):
        pass


def _run(case: str) -> None:
    server = HTTPServer(("127.0.0.1", 0), _Provider)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_port}"
    os.environ.update(
        OPENAI_BASE_URL=f"{base}/v1",
        OPENAI_API_KEY="offline-placeholder",
        ANTHROPIC_BASE_URL=base,
        ANTHROPIC_API_KEY="offline-placeholder",
        AWS_ACCESS_KEY_ID="offline-placeholder",
        AWS_SECRET_ACCESS_KEY="offline-placeholder",
        AWS_DEFAULT_REGION="us-east-1",
        GOOGLE_GEMINI_BASE_URL=base,
        GOOGLE_API_KEY="offline-placeholder",
    )
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    import traceroot
    from traceroot import Integration

    integration = {
        "agents_chat": Integration.OPENAI_AGENTS,
        "agents_chat_stream": Integration.OPENAI_AGENTS,
        "bedrock_converse": Integration.BEDROCK,
        "agno_claude": Integration.AGNO,
        "genai_interactions": Integration.GOOGLE_GENAI,
    }[case]
    exporter = InMemorySpanExporter()
    with patch("traceroot.transport.span_processor.OTLPSpanExporter", return_value=exporter):
        traceroot.initialize(
            api_key="offline-placeholder",
            host_url="http://offline.invalid",
            git_repo="offline/mock",
            git_ref="offline",
            integrations=[integration],
        )
        if case.startswith("agents_chat"):
            import asyncio

            from agents import Agent, OpenAIChatCompletionsModel, Runner
            from openai import AsyncOpenAI

            model = OpenAIChatCompletionsModel(model="gpt-4o-mini", openai_client=AsyncOpenAI())
            agent = Agent(name="offline", instructions="be brief", model=model)

            async def main():
                if case.endswith("_stream"):
                    result = Runner.run_streamed(agent, "hi")
                    async for _ in result.stream_events():
                        pass
                else:
                    await Runner.run(agent, "hi")

            asyncio.run(main())
        elif case == "bedrock_converse":
            import boto3

            client = boto3.client("bedrock-runtime", endpoint_url=base)
            client.converse(
                modelId="anthropic.claude-sonnet-4-6",
                messages=[{"role": "user", "content": [{"text": "hi"}]}],
            )
        elif case == "genai_interactions":
            from google import genai

            # Keep the client referenced: a collected client closes its HTTP session.
            client = genai.Client()
            client.interactions.create(model="gemini-2.5-flash", input="hi")
        else:
            from agno.agent import Agent
            from agno.models.anthropic import Claude

            Agent(model=Claude(id="claude-sonnet-4-6")).run("hi")
        traceroot.flush()
    spans = [
        {
            "scope": s.instrumentation_scope.name,
            "name": s.name,
            "tokens": {k: v for k, v in s.attributes.items() if k.startswith("llm.token_count.")},
        }
        for s in exporter.get_finished_spans()
    ]
    print(json.dumps(spans))


if __name__ == "__main__":
    _run(sys.argv[1])
