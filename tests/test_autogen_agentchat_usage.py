"""Regression tests: AutoGen AgentChat calls counted by both AgentChat's and OpenAI's integrations.

Each scenario runs in a fresh process, because tracer providers and instrumentation are process-wide.
"""

import asyncio
import importlib.util
import json
import os
import subprocess
import sys
from contextlib import contextmanager, nullcontext
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from unittest.mock import patch

import pytest

pytestmark = pytest.mark.skipif(
    any(importlib.util.find_spec(name) is None for name in ("autogen_agentchat", "autogen_ext")),
    reason="autogen-agentchat or autogen-ext not installed",
)

AGENTCHAT_SCOPE = "openinference.instrumentation.autogen_agentchat"
OPENAI_SCOPE = "openinference.instrumentation.openai"
PROMPT_TOKENS = 50


def run_scenario(name, *integrations):
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("AUTOGEN_", "OPENAI_", "TRACEROOT_", "OTEL_", "OPENINFERENCE_"))
    }
    result = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), name, *integrations],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return json.loads(result.stdout.splitlines()[-1])


def test_team_with_agentchat_only():
    data = run_scenario("team", "autogen_agentchat")
    assert data["requests"] == 2
    assert data["usage_scopes"] == [AGENTCHAT_SCOPE, AGENTCHAT_SCOPE]
    assert data["prompt_tokens"] == 100


@pytest.mark.parametrize(
    "integrations", [("autogen_agentchat", "openai"), ("openai", "autogen_agentchat")]
)
def test_team_with_openai_also_enabled_counts_once(integrations):
    data = run_scenario("team", *integrations)
    assert data["requests"] == 2
    assert data["usage_scopes"] == [AGENTCHAT_SCOPE, AGENTCHAT_SCOPE]
    assert data["prompt_tokens"] == 100


def test_direct_openai_call_is_still_recorded():
    data = run_scenario("direct", "autogen_agentchat", "openai")
    assert data["requests"] == 1
    assert data["usage_scopes"] == [OPENAI_SCOPE]
    assert data["prompt_tokens"] == PROMPT_TOKENS


def test_direct_call_between_stream_chunks_is_not_mistaken_for_the_stream():
    data = run_scenario("direct_between_chunks", "autogen_agentchat", "openai")
    assert data["requests"] == 2
    assert sorted(data["usage_scopes"]) == [AGENTCHAT_SCOPE, OPENAI_SCOPE]
    assert data["prompt_tokens"] == 2 * PROMPT_TOKENS


def test_wrapping_that_failed_is_retried():
    data = run_scenario("retry_after_failed_wrap", "autogen_agentchat", "openai")
    # Only the method that failed is wrapped again.
    assert data["wrapped"] == ["create", "create_stream", "create_stream"]
    assert data["requests"] == 1
    assert data["usage_scopes"] == [AGENTCHAT_SCOPE]
    assert data["prompt_tokens"] == PROMPT_TOKENS


# --- Runs in the fresh process --------------------------------------------------------------------

MODEL = "gpt-4o-2024-08-06"
USAGE = {"prompt_tokens": PROMPT_TOKENS, "completion_tokens": 5, "total_tokens": PROMPT_TOKENS + 5}


class FakeOpenAI(BaseHTTPRequestHandler):
    """Answers every chat completion, streamed or not, with a known token count."""

    requests = 0

    def do_POST(self):
        FakeOpenAI.requests += 1
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        base = {"id": "chatcmpl-local", "created": 1, "model": MODEL}
        if request.get("stream"):
            deltas = [({"role": "assistant", "content": "off"}, None), ({"content": "line"}, None)]
            chunks = [
                {"choices": [{"index": 0, "delta": delta, "finish_reason": reason}]}
                for delta, reason in [*deltas, ({}, "stop")]
            ]
            chunks.append({"choices": [], "usage": USAGE})
            events = [
                json.dumps({**base, "object": "chat.completion.chunk", **chunk}) for chunk in chunks
            ]
            body = "".join(f"data: {event}\n\n" for event in [*events, "[DONE]"])
            content_type = "text/event-stream"
        else:
            message = {"role": "assistant", "content": "offline"}
            choice = {"index": 0, "message": message, "finish_reason": "stop"}
            body = json.dumps(
                {**base, "object": "chat.completion", "choices": [choice], "usage": USAGE}
            )
            content_type = "application/json"
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body.encode())

    def log_message(self, *_args):
        pass


def model_client(base_url, **options):
    from autogen_ext.models.openai import OpenAIChatCompletionClient

    return OpenAIChatCompletionClient(model=MODEL, api_key="offline", base_url=base_url, **options)


async def run_team(base_url):
    from autogen_agentchat.agents import AssistantAgent
    from autogen_agentchat.conditions import MaxMessageTermination
    from autogen_agentchat.teams import RoundRobinGroupChat

    client = model_client(base_url)
    agents = [AssistantAgent("writer", client), AssistantAgent("reviewer", client)]
    # The task is a message too, so each agent replies once.
    await RoundRobinGroupChat(agents, termination_condition=MaxMessageTermination(3)).run(task="hi")


async def run_direct(base_url):
    from openai import AsyncOpenAI

    await AsyncOpenAI(api_key="offline", base_url=base_url).chat.completions.create(
        model=MODEL, messages=[{"role": "user", "content": "hi"}]
    )


def stream(base_url):
    from autogen_core.models import UserMessage

    client = model_client(base_url, stream_options={"include_usage": True})
    return client.create_stream([UserMessage(content="hi", source="user")])


async def run_stream(base_url):
    async for _ in stream(base_url):
        pass


async def run_direct_between_chunks(base_url):
    called = False
    async for _ in stream(base_url):
        if not called:
            called = True
            await run_direct(base_url)


SCENARIOS = {
    "team": run_team,
    "direct": run_direct,
    "direct_between_chunks": run_direct_between_chunks,
    "retry_after_failed_wrap": run_stream,
}


@contextmanager
def first_stream_wrap_fails(attempts):
    from traceroot.instrumentation import autogen_agentchat

    wrap = autogen_agentchat.wrap_function_wrapper

    def flaky_wrap(module, name, wrapper):
        method = name.rpartition(".")[2]
        attempts.append(method)
        if method == "create_stream" and attempts.count(method) == 1:
            raise AttributeError(name)
        return wrap(module, name, wrapper)

    with patch.object(autogen_agentchat, "wrap_function_wrapper", flaky_wrap):
        yield


def reinstrument():
    from opentelemetry import trace

    from traceroot.instrumentation.autogen_agentchat import AutogenAgentChatInstrumentor

    AutogenAgentChatInstrumentor().uninstrument()
    AutogenAgentChatInstrumentor().instrument(tracer_provider=trace.get_tracer_provider())


def run_mock(scenario, integrations):
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    import traceroot

    exporter = InMemorySpanExporter()
    retry = scenario == "retry_after_failed_wrap"
    wrapped = []
    with (
        patch("traceroot.transport.span_processor.OTLPSpanExporter", return_value=exporter),
        first_stream_wrap_fails(wrapped) if retry else nullcontext(),
    ):
        traceroot.initialize(
            api_key="offline-placeholder",
            host_url="http://offline.invalid",
            git_repo="offline/mock",
            git_ref="offline",
            integrations=[traceroot.Integration(name) for name in integrations],
        )
        if retry:
            reinstrument()
    with ThreadingHTTPServer(("127.0.0.1", 0), FakeOpenAI) as server:
        Thread(target=server.serve_forever, daemon=True).start()
        asyncio.run(SCENARIOS[scenario](f"http://127.0.0.1:{server.server_port}/v1"))
        server.shutdown()
    traceroot.flush()

    usage = [s for s in exporter.get_finished_spans() if "llm.token_count.prompt" in s.attributes]
    print(
        json.dumps(
            {
                "requests": FakeOpenAI.requests,
                "wrapped": wrapped,
                "usage_scopes": [s.instrumentation_scope.name for s in usage],
                "prompt_tokens": sum(s.attributes["llm.token_count.prompt"] for s in usage),
            }
        )
    )
    traceroot.shutdown()


if __name__ == "__main__":
    run_mock(sys.argv[1], sys.argv[2:])
