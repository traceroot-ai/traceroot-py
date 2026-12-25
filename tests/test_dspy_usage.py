"""Check the optional DSPy integration against a provider with known token counts."""

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from traceroot.instrumentation import Integration, initialize_integrations


@pytest.fixture
def chat_endpoint():
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            requests.append(self.path)
            self.rfile.read(int(self.headers["Content-Length"]))
            body = json.dumps(
                {
                    "id": "chatcmpl-local",
                    "object": "chat.completion",
                    "created": 1,
                    "model": "gpt-4o-mini",
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": '{"answer": "Paris"}',
                            },
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 11, "completion_tokens": 3, "total_tokens": 14},
                }
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/v1", requests
        finally:
            server.shutdown()
            thread.join()


@pytest.mark.parametrize("with_openai", [False, True])
def test_one_dspy_request_records_usage_once(chat_endpoint, with_openai):
    dspy = pytest.importorskip("dspy")
    from openinference.instrumentation.dspy import DSPyInstrumentor
    from openinference.instrumentation.openai import OpenAIInstrumentor

    provider = TracerProvider(shutdown_on_exit=False)
    memory_exporter = InMemorySpanExporter()
    provider.add_span_processor(SimpleSpanProcessor(memory_exporter))
    integrations = [Integration.DSPY]
    if with_openai:
        pytest.importorskip("openai")
        integrations.append(Integration.OPENAI)
    url, requests = chat_endpoint
    try:
        assert initialize_integrations(provider, integrations) == integrations
        lm = dspy.LM(
            "openai/gpt-4o-mini",
            model_type="chat",
            api_base=url,
            api_key="test",
            cache=False,
            num_retries=0,
        )
        with dspy.context(lm=lm, adapter=dspy.JSONAdapter()):
            answer = dspy.Predict("question -> answer")(question="Name the capital of France.")
        assert answer.answer == "Paris"
    finally:
        DSPyInstrumentor().uninstrument()
        if with_openai:
            OpenAIInstrumentor().uninstrument()

    assert requests == ["/v1/chat/completions"]
    spans = memory_exporter.get_finished_spans()
    assert any(span.name == "LM.__call__" for span in spans)
    for field, expected in [("prompt", 11), ("completion", 3), ("total", 14)]:
        assert sum(span.attributes.get(f"llm.token_count.{field}", 0) for span in spans) == expected


def test_short_dspy_call_keeps_messages(chat_endpoint):
    dspy = pytest.importorskip("dspy")
    from openinference.instrumentation.dspy import DSPyInstrumentor

    provider = TracerProvider(shutdown_on_exit=False)
    memory_exporter = InMemorySpanExporter()
    provider.add_span_processor(SimpleSpanProcessor(memory_exporter))
    url, _ = chat_endpoint
    try:
        initialize_integrations(provider, [Integration.DSPY])
        lm = dspy.LM(
            "openai/gpt-4o-mini",
            model_type="chat",
            api_base=url,
            api_key="test",
            cache=False,
            num_retries=0,
        )
        lm("hi")
    finally:
        DSPyInstrumentor().uninstrument()

    (span,) = [s for s in memory_exporter.get_finished_spans() if s.name == "LM.__call__"]
    assert span.attributes["llm.input_messages.0.message.content"] == "hi"
    assert "Paris" in span.attributes["llm.output_messages.0.message.content"]
