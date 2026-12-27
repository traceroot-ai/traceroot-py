"""Token counts of Groq calls, as the OpenInference release this SDK requires records them.

Older releases recorded no tokens for a streamed call and no cached tokens for any call,
so the backend estimated them or priced the cached ones as uncached input.
"""

import json

import httpx
import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

USAGE = {
    "prompt_tokens": 1000,
    "completion_tokens": 50,
    "total_tokens": 1050,
    "prompt_tokens_details": {"cached_tokens": 400},
}


def respond(request: httpx.Request) -> httpx.Response:
    base = {"id": "c1", "created": 1, "model": "llama-3.3-70b-versatile"}
    if not json.loads(request.content).get("stream"):
        message = {"role": "assistant", "content": "hi"}
        choice = {"index": 0, "message": message, "finish_reason": "stop"}
        body = {**base, "object": "chat.completion", "choices": [choice], "usage": USAGE}
        return httpx.Response(200, json=body)
    # Groq sends a stream's usage in `x_groq` on the last chunk, without being asked.
    chunks = [
        {"choices": [{"index": 0, "delta": {"role": "assistant", "content": "hi"}}]},
        {
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            "x_groq": {"id": "r1", "usage": USAGE},
        },
    ]
    events = [{**base, "object": "chat.completion.chunk", **chunk} for chunk in chunks]
    sse = "".join(f"data: {json.dumps(event)}\n\n" for event in events) + "data: [DONE]\n\n"
    return httpx.Response(200, text=sse, headers={"content-type": "text/event-stream"})


@pytest.mark.parametrize("stream", [False, True])
def test_groq_call_records_its_tokens_and_cached_tokens(stream):
    groq = pytest.importorskip("groq")
    from openinference.instrumentation.groq import GroqInstrumentor

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    GroqInstrumentor().instrument(tracer_provider=provider)
    try:
        client = groq.Groq(
            api_key="test", http_client=httpx.Client(transport=httpx.MockTransport(respond))
        )
        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[{"role": "user", "content": "hi"}],
            stream=stream,
        )
        if stream:
            list(response)
    finally:
        GroqInstrumentor().uninstrument()

    (span,) = exporter.get_finished_spans()
    assert span.attributes.get("llm.token_count.prompt") == 1000
    assert span.attributes.get("llm.token_count.completion") == 50
    assert span.attributes.get("llm.token_count.prompt_details.cache_read") == 400
