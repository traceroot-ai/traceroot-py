"""DSPy's LM spans carry the token usage of the response they record."""

import asyncio
import importlib.metadata
import importlib.util
import json
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from opentelemetry import trace

from tests.test_nested_llm_usage import COMPLETION, INPUT_TOKENS, MODEL, OUTPUT_TOKENS


def _records_usage():
    if importlib.util.find_spec("dspy") is None:
        return False
    from dspy.clients.base_lm import BaseLM

    version = tuple(int(n) for n in importlib.metadata.version("dspy").split(".")[:2])
    return hasattr(BaseLM, "update_history") and version < (3, 5)


# DSPy 2.6 has no update_history, and 3.5 keeps only the total in it.
pytestmark = pytest.mark.skipif(not _records_usage(), reason="DSPy records no usage to read")

CACHED_TOKENS = 100
# DSPy's ChatAdapter reads the answer from these field markers.
ANSWER = "[[ ## answer ## ]]\nParis\n\n[[ ## completed ## ]]"


def _completion():
    reply = json.loads(json.dumps(COMPLETION))
    reply["choices"][0]["message"]["content"] = ANSWER
    reply["usage"]["prompt_tokens_details"] = {"cached_tokens": CACHED_TOKENS}
    return reply


@pytest.fixture
def server():
    """An OpenAI-compatible endpoint on localhost. DSPy's cache deep-copies the request, so an
    OpenAI client on a mocked transport cannot be handed to it."""
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            requests.append(self.rfile.read(int(self.headers["content-length"])))
            body = json.dumps(_completion()).encode()
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_port}/v1", requests
    httpd.shutdown()


@pytest.fixture
def instrumented(memory_exporter):
    from traceroot.instrumentation._instrumentors import DSPyInstrumentor

    DSPyInstrumentor().instrument(tracer_provider=trace.get_tracer_provider())
    yield memory_exporter
    DSPyInstrumentor().uninstrument()


def _predict(server, *, cache=False, is_async=False, question=None):
    import dspy

    lm = dspy.LM(
        f"openai/{MODEL}",
        api_key="offline-placeholder",
        api_base=server[0],
        cache=cache,
        num_retries=0,
    )
    predict = dspy.Predict("question -> answer")
    # A fresh question so DSPy's cache, which outlives the test, cannot already hold it.
    question = question or f"What is the capital of France? {uuid.uuid4()}"
    with dspy.context(lm=lm):
        if is_async:
            return asyncio.run(predict.acall(question=question))
        return predict(question=question)


def _lm_spans(exporter):
    return [s for s in exporter.get_finished_spans() if s.name in ("LM.__call__", "LM.acall")]


@pytest.mark.parametrize("is_async", [False, True])
def test_lm_span_carries_the_response_usage(instrumented, server, is_async):
    assert _predict(server, is_async=is_async).answer == "Paris"

    (span,) = _lm_spans(instrumented)
    assert span.attributes["llm.token_count.prompt"] == INPUT_TOKENS
    assert span.attributes["llm.token_count.completion"] == OUTPUT_TOKENS
    assert span.attributes["llm.token_count.total"] == INPUT_TOKENS + OUTPUT_TOKENS
    assert span.attributes["llm.token_count.prompt_details.cache_read"] == CACHED_TOKENS


def test_answer_from_dspy_cache_has_zero_usage(instrumented, server):
    question = f"What is the capital of France? {uuid.uuid4()}"
    _predict(server, cache=True, question=question)
    _predict(server, cache=True, question=question)

    assert len(server[1]) == 1
    first, cached = _lm_spans(instrumented)
    assert first.attributes["llm.token_count.prompt"] == INPUT_TOKENS
    assert cached.attributes["llm.token_count.prompt"] == 0
    assert cached.attributes["llm.token_count.completion"] == 0
    assert "llm.token_count.prompt_details.cache_read" not in cached.attributes


def test_custom_lm_leaves_other_spans_without_usage(instrumented, server):
    import dspy
    import openai

    client = openai.OpenAI(api_key="offline-placeholder", base_url=server[0])

    class OwnLM(dspy.BaseLM):
        def forward(self, prompt=None, messages=None, **kwargs):
            return client.chat.completions.create(model=MODEL, messages=messages)

    with dspy.context(lm=OwnLM(MODEL)):
        dspy.Predict("question -> answer")(question="What is the capital of France?")

    spans = instrumented.get_finished_spans()
    assert any(s.name == "ChatAdapter.__call__" for s in spans)
    assert not [s.name for s in spans if "llm.token_count.prompt" in s.attributes]


def test_uninstrument_stops_recording(memory_exporter, server):
    from traceroot.instrumentation._instrumentors import DSPyInstrumentor

    DSPyInstrumentor().instrument(tracer_provider=trace.get_tracer_provider())
    DSPyInstrumentor().uninstrument()
    _predict(server)

    assert _lm_spans(memory_exporter) == []
