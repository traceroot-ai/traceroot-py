"""Which spans carry OpenInference's per-message attributes.

OTel's default of 128 attributes per span is what makes this matter, so nothing here raises it.
"""

import logging

import httpx
import pytest
from openai import OpenAI
from openinference.instrumentation.langchain import LangChainInstrumentor
from openinference.instrumentation.openai import OpenAIInstrumentor
from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor, SpanExportResult
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from traceroot import Integration
from traceroot.client import TracerootClient
from traceroot.instrumentation.registry import initialize_integrations

_COMPLETION = {
    "id": "chatcmpl-1",
    "object": "chat.completion",
    "created": 0,
    "model": "gpt-4o-mini",
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "final answer"},
            "finish_reason": "stop",
        }
    ],
    "usage": {"prompt_tokens": 900, "completion_tokens": 5, "total_tokens": 905},
}


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for var in (
        "OPENINFERENCE_HIDE_INPUT_MESSAGES",
        "OPENINFERENCE_HIDE_OUTPUT_MESSAGES",
        "OTEL_SPAN_ATTRIBUTE_COUNT_LIMIT",
        "OTEL_ATTRIBUTE_COUNT_LIMIT",
    ):
        monkeypatch.delenv(var, raising=False)


@pytest.fixture
def exporter():
    return InMemorySpanExporter()


@pytest.fixture
def provider(exporter):
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    return provider


def _chat(messages: int) -> None:
    transport = httpx.MockTransport(lambda _: httpx.Response(200, json=_COMPLETION))
    client = OpenAI(api_key="test", http_client=httpx.Client(transport=transport))
    try:
        client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "assistant" if i % 2 else "user", "content": f"turn-{i}-end"}
                for i in range(messages)
            ],
        )
    finally:
        OpenAIInstrumentor().uninstrument()


def _message_keys(attributes) -> set[str]:
    return {
        prefix
        for prefix in ("llm.input_messages", "llm.output_messages")
        if any(key.startswith(prefix) for key in attributes)
    }


def test_long_conversation_keeps_prompt_answer_model_and_tokens(provider, exporter):
    initialize_integrations(provider, [Integration.OPENAI])

    _chat(messages=200)

    (span,) = exporter.get_finished_spans()
    assert "turn-0-end" in span.attributes["input.value"]
    assert "turn-199-end" in span.attributes["input.value"]
    assert "final answer" in span.attributes["output.value"]
    assert span.attributes["llm.model_name"] == "gpt-4o-mini"
    assert span.attributes["llm.token_count.prompt"] == 900
    assert span.attributes["llm.token_count.completion"] == 5
    assert _message_keys(span.attributes) == set()


@pytest.mark.parametrize(
    ("env", "expected"),
    [
        (
            {
                "OPENINFERENCE_HIDE_INPUT_MESSAGES": "false",
                "OPENINFERENCE_HIDE_OUTPUT_MESSAGES": "false",
            },
            {"llm.input_messages", "llm.output_messages"},
        ),
        ({"OPENINFERENCE_HIDE_INPUT_MESSAGES": "false"}, {"llm.input_messages"}),
        ({"OPENINFERENCE_HIDE_OUTPUT_MESSAGES": "false"}, {"llm.output_messages"}),
        ({"OPENINFERENCE_HIDE_INPUT_MESSAGES": ""}, set()),
    ],
    ids=["both", "input", "output", "blank"],
)
def test_explicit_openinference_setting_wins(provider, exporter, monkeypatch, env, expected):
    for var, value in env.items():
        monkeypatch.setenv(var, value)
    initialize_integrations(provider, [Integration.OPENAI])

    _chat(messages=1)

    (span,) = exporter.get_finished_spans()
    assert _message_keys(span.attributes) == expected


@pytest.mark.parametrize(
    ("value", "shared", "notices"),
    [(None, False, 1), ("false", False, 0), (None, True, 0)],
    ids=["hidden", "user-keeps-them", "host-provider"],
)
def test_logs_once_how_to_keep_messages(provider, monkeypatch, caplog, value, shared, notices):
    if value:
        monkeypatch.setenv("OPENINFERENCE_HIDE_INPUT_MESSAGES", value)
        monkeypatch.setenv("OPENINFERENCE_HIDE_OUTPUT_MESSAGES", value)
    with caplog.at_level(logging.INFO, logger="traceroot.instrumentation.registry"):
        initialize_integrations(
            provider, [Integration.OPENAI, Integration.LANGCHAIN], shared_provider=shared
        )
    OpenAIInstrumentor().uninstrument()
    LangChainInstrumentor().uninstrument()

    assert caplog.text.count("OPENINFERENCE_HIDE_INPUT_MESSAGES=false") == notices


def test_shared_provider_keeps_messages_for_the_hosts_exporter(provider, exporter, monkeypatch):
    monkeypatch.setattr(trace, "get_tracer_provider", lambda: provider)
    monkeypatch.setattr(OTLPSpanExporter, "export", lambda *_: SpanExportResult.SUCCESS)
    client = TracerootClient(api_key="test", integrations=[Integration.OPENAI])
    try:
        client._initialize()

        _chat(messages=1)
    finally:
        client.shutdown()

    (span,) = exporter.get_finished_spans()
    assert span.attributes["llm.input_messages.0.message.content"] == "turn-0-end"
    assert span.attributes["llm.output_messages.0.message.content"] == "final answer"


def test_reinitialized_client_still_hides_messages_on_its_own_provider(exporter, monkeypatch):
    global_provider = [trace.ProxyTracerProvider()]
    monkeypatch.setattr(trace, "get_tracer_provider", lambda: global_provider[0])
    monkeypatch.setattr(trace, "set_tracer_provider", lambda p: global_provider.__setitem__(0, p))
    monkeypatch.setattr(OTLPSpanExporter, "export", lambda *_: SpanExportResult.SUCCESS)
    TracerootClient(api_key="test").shutdown()
    client = TracerootClient(api_key="test", integrations=[Integration.OPENAI])
    global_provider[0].add_span_processor(SimpleSpanProcessor(exporter))
    try:
        _chat(messages=200)
    finally:
        client.shutdown()

    (span,) = exporter.get_finished_spans()
    assert "turn-0-end" in span.attributes["input.value"]
    assert "final answer" in span.attributes["output.value"]
    assert _message_keys(span.attributes) == set()


def test_short_dspy_call_keeps_messages(provider, exporter):
    dspy = pytest.importorskip("dspy")
    from openinference.instrumentation.dspy import DSPyInstrumentor

    class StubLM(dspy.LM):
        def forward(self, prompt=None, messages=None, **kwargs):
            from litellm import ModelResponse

            return ModelResponse(**_COMPLETION)

    initialize_integrations(provider, [Integration.DSPY])
    try:
        StubLM("openai/gpt-4o-mini", cache=False)(messages=[{"role": "user", "content": "hi"}])
    finally:
        DSPyInstrumentor().uninstrument()

    span = next(s for s in exporter.get_finished_spans() if "LM" in s.name)
    assert span.attributes["llm.input_messages.0.message.content"] == "hi"
    assert span.attributes["llm.output_messages.0.message.content"] == "final answer"
