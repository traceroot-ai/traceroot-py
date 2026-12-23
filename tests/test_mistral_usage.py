"""Regression tests: Mistral prompt cache reads on the spans of the Mistral integration.

Each scenario runs in a fresh process, because tracer providers and instrumentation are process-wide.
"""

import asyncio
import importlib
import importlib.metadata
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("mistralai") is None, reason="mistralai not installed"
)

MODEL = "mistral-large-latest"
CACHE_READ = "llm.token_count.prompt_details.cache_read"
# A call that read 1,024 of its 1,029 prompt tokens from Mistral's prompt cache.
USAGE = {
    "prompt_tokens": 1029,
    "completion_tokens": 30,
    "total_tokens": 1059,
    "prompt_tokens_details": {"cached_tokens": 1024},
}
USAGE_WITHOUT_DETAILS = {k: v for k, v in USAGE.items() if k != "prompt_tokens_details"}


def run_scenario(*args):
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("MISTRAL_", "TRACEROOT_", "OTEL_", "OPENINFERENCE_"))
    }
    result = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), *args],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return json.loads(result.stdout.splitlines()[-1])


@pytest.mark.parametrize("api", ["sync", "async"])
@pytest.mark.parametrize("stream", [False, True])
def test_cached_prompt_tokens_are_recorded(api, stream):
    data = run_scenario(api, str(int(stream)), "cached")
    assert data["requests"] == 1
    (counts,) = data["token_counts"]
    assert counts["llm.token_count.prompt"] == 1029
    assert counts["llm.token_count.completion"] == 30
    assert counts[CACHE_READ] == 1024


@pytest.mark.parametrize("stream", [False, True])
def test_no_cache_read_without_prompt_token_details(stream):
    data = run_scenario("sync", str(int(stream)), "uncached")
    (counts,) = data["token_counts"]
    assert counts["llm.token_count.prompt"] == 1029
    assert CACHE_READ not in counts


def test_failure_to_wrap_keeps_the_integration():
    data = run_scenario("sync", "0", "wrap_fails")
    assert data["instrumented"] == ["mistral"]
    (counts,) = data["token_counts"]
    assert counts["llm.token_count.prompt"] == 1029
    assert "priced as uncached input" in data["log"]


def test_count_already_recorded_by_openinference_is_not_added_again():
    from traceroot.instrumentation.mistral import _usage_attributes

    def records_it(usage):
        yield "llm.token_count.prompt", 1029
        yield CACHE_READ, 1000

    assert list(_usage_attributes(records_it, None, (USAGE,), {})) == [
        ("llm.token_count.prompt", 1029),
        (CACHE_READ, 1000),
    ]


def test_usage_shapes_without_a_count():
    from traceroot.instrumentation.mistral import _cached_tokens

    assert _cached_tokens(None) is None
    assert _cached_tokens({"prompt_tokens": 1029}) is None
    assert _cached_tokens({"prompt_tokens_details": None}) is None
    assert _cached_tokens({"prompt_tokens_details": {"cached_tokens": True}}) is None
    assert _cached_tokens({"prompt_tokens_details": {"cached_tokens": 0}}) == 0


def _stream_body(usage):
    def chunk(delta, finish_reason=None, **extra):
        event = {
            "id": "cmpl-offline",
            "object": "chat.completion.chunk",
            "created": 1766000000,
            "model": MODEL,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
            **extra,
        }
        return "data: " + json.dumps(event) + "\n\n"

    return (
        chunk({"role": "assistant", "content": "Paris."})
        + chunk({"content": ""}, finish_reason="stop", usage=usage)
        + "data: [DONE]\n\n"
    )


def run_mock(api, stream, case):
    import logging

    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    import traceroot

    try:
        from mistralai.client import Mistral
    except ImportError:
        from mistralai import Mistral

    # mistralai 3 sends its requests through httpx2, mistralai 2 through httpx.
    major = int(importlib.metadata.version("mistralai").split(".")[0])
    httpx = importlib.import_module("httpx2" if major >= 3 else "httpx")

    usage = USAGE_WITHOUT_DETAILS if case == "uncached" else USAGE
    requests = []

    def respond(request):
        requests.append(request)
        if json.loads(request.content).get("stream"):
            return httpx.Response(
                200, text=_stream_body(usage), headers={"content-type": "text/event-stream"}
            )
        message = {"role": "assistant", "content": "Paris.", "tool_calls": None}
        return httpx.Response(
            200,
            json={
                "id": "cmpl-offline",
                "object": "chat.completion",
                "created": 1766000000,
                "model": MODEL,
                "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
                "usage": usage,
            },
        )

    log = []
    handler = logging.Handler()
    handler.emit = lambda record: log.append(record.getMessage())
    logging.getLogger("traceroot").addHandler(handler)

    exporter = InMemorySpanExporter()
    patches = [
        patch("traceroot.transport.span_processor.OTLPSpanExporter", return_value=exporter),
        patch("socket.socket.connect", side_effect=AssertionError("Unexpected network access")),
        patch("socket.socket.connect_ex", side_effect=AssertionError("Unexpected network access")),
    ]
    if case == "wrap_fails":
        patches.append(
            patch(
                "traceroot.instrumentation.mistral.wrap_function_wrapper",
                side_effect=AttributeError("_get_attributes_from_completion_usage"),
            )
        )
    for p in patches:
        p.start()
    traceroot.initialize(
        api_key="offline-placeholder",
        host_url="http://offline.invalid",
        git_repo="offline/mock",
        git_ref="offline",
        integrations=[traceroot.Integration.MISTRAL],
    )
    client = Mistral(
        api_key="offline-placeholder",
        server_url="http://offline.invalid",
        client=httpx.Client(transport=httpx.MockTransport(respond)),
        async_client=httpx.AsyncClient(transport=httpx.MockTransport(respond)),
    )
    messages = [{"role": "user", "content": "What is the capital of France?"}]

    async def call_async():
        if stream:
            async for _ in await client.chat.stream_async(model=MODEL, messages=messages):
                pass
        else:
            await client.chat.complete_async(model=MODEL, messages=messages)

    if api == "async":
        asyncio.run(call_async())
    elif stream:
        for _ in client.chat.stream(model=MODEL, messages=messages):
            pass
    else:
        client.chat.complete(model=MODEL, messages=messages)
    traceroot.flush()

    spans = [
        s
        for s in exporter.get_finished_spans()
        if s.instrumentation_scope.name == "openinference.instrumentation.mistralai"
    ]
    print(
        json.dumps(
            {
                "requests": len(requests),
                "instrumented": [i.value for i in traceroot.get_client()._instrumented],
                "token_counts": [
                    {k: v for k, v in s.attributes.items() if k.startswith("llm.token_count.")}
                    for s in spans
                ],
                "log": "\n".join(log),
            }
        )
    )
    traceroot.shutdown()
    for p in patches:
        p.stop()


if __name__ == "__main__":
    run_mock(sys.argv[1], bool(int(sys.argv[2])), sys.argv[3])
