"""openinference-instrumentation-openai < 0.1.66 never ends (so never exports)
the span of a streamed Chat Completions call that is closed early or left
inside a `with` block, and drops llm.finish_reason on streamed calls. See
pyproject.toml's floor on openinference-instrumentation-openai.

Runs fully offline against tests/fake_openai_server.py -- no real OpenAI
account, no network.
"""

import openai
import pytest
from openinference.instrumentation.openai import OpenAIInstrumentor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

import traceroot
import traceroot.transport.span_processor as span_processor_module
from tests.fake_openai_server import MODEL, TOOL_ARGS_JSON, TOOL_NAME, TOOLS, FakeOpenAIServer
from traceroot.instrumentation import Integration


@pytest.fixture(autouse=True)
def _no_real_network(monkeypatch):
    """TracerootSpanProcessor's own BatchSpanProcessor must not try real OTLP
    HTTP exports -- the test only cares about what reaches memory_exporter via
    the shared global provider, not where traceroot's own processor sends them."""
    monkeypatch.setattr(
        span_processor_module, "OTLPSpanExporter", lambda **_kwargs: InMemorySpanExporter()
    )


@pytest.fixture()
def fake_server():
    with FakeOpenAIServer() as server:
        yield server


@pytest.fixture()
def openai_client(fake_server):
    traceroot.initialize(
        api_key="offline-placeholder",
        host_url="http://offline.invalid",
        git_repo="offline/mock",
        git_ref="offline",
        integrations=[Integration.OPENAI],
    )
    client = openai.OpenAI(
        api_key="offline-placeholder", base_url=fake_server.base_url, max_retries=0
    )
    yield client
    OpenAIInstrumentor().uninstrument()


def _find_attr(attrs: dict, suffix: str):
    for k, v in attrs.items():
        if k.endswith(suffix):
            return v
    return None


class TestStreamClosedEarly:
    def test_stream_closed_after_first_chunk_exports_one_llm_span(
        self, memory_exporter, openai_client
    ):
        stream = openai_client.chat.completions.create(
            model=MODEL, messages=[{"role": "user", "content": "hi"}], stream=True
        )
        next(iter(stream))
        stream.close()

        llm_spans = [s for s in memory_exporter.get_finished_spans() if s.name == "ChatCompletion"]
        assert len(llm_spans) == 1

    def test_stream_left_in_a_with_block_exports_one_llm_span(self, memory_exporter, openai_client):
        with openai_client.chat.completions.create(
            model=MODEL, messages=[{"role": "user", "content": "hi"}], stream=True
        ) as stream:
            next(iter(stream))

        llm_spans = [s for s in memory_exporter.get_finished_spans() if s.name == "ChatCompletion"]
        assert len(llm_spans) == 1


class TestStreamFullyConsumed:
    def test_tool_call_stream_records_finish_reason_and_tool_call(
        self, memory_exporter, openai_client
    ):
        stream = openai_client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": "weather in cairo?"}],
            tools=TOOLS,
            stream=True,
        )
        for _ in stream:
            pass

        (span,) = [s for s in memory_exporter.get_finished_spans() if s.name == "ChatCompletion"]
        attrs = dict(span.attributes)
        assert attrs.get("llm.finish_reason") == "tool_calls"
        assert _find_attr(attrs, "tool_call.function.name") == TOOL_NAME
        assert _find_attr(attrs, "tool_call.function.arguments") == TOOL_ARGS_JSON
