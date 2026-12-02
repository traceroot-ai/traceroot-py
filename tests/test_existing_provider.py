"""Tests for initialize() when a TracerProvider is already installed globally (e.g. `adk web`).

The `memory_exporter` fixture installs such a host provider.
"""

import logging
from unittest.mock import patch

import pytest
from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SpanExportResult
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

import traceroot
from tests.utils import reset_traceroot
from traceroot import observe
from traceroot.transport.span_processor import LocalEvalSampler, mark_local_eval_run


@pytest.fixture
def traceroot_exported(monkeypatch):
    """Spans handed to traceroot's OTLP exporter (stubbed: nothing leaves the process)."""
    exported = []

    def capture(self, spans):
        exported.extend(spans)
        return SpanExportResult.SUCCESS

    monkeypatch.setattr(OTLPSpanExporter, "export", capture)
    return exported


def _init():
    return traceroot.initialize(api_key="test-key", host_url="http://127.0.0.1:9")


def test_initialize_applies_redact_to_auto_created_client(
    memory_exporter, traceroot_exported, monkeypatch, caplog
):
    monkeypatch.setenv("TRACEROOT_API_KEY", "test-key")
    monkeypatch.setenv("TRACEROOT_HOST_URL", "http://127.0.0.1:9")
    traceroot.get_client()  # what an @observe call before initialize() does
    with caplog.at_level(logging.WARNING):
        traceroot.initialize(redact=lambda a: dict.fromkeys(a, "<redacted>"))
    assert "were not redacted" in caplog.text

    @observe(name="op")
    def op(email):
        return "ok"

    op("a@b.com")
    traceroot.flush()

    attrs = traceroot_exported[0].attributes
    assert attrs["traceroot.redacted"] is True
    assert attrs["traceroot.span.input"] == "<redacted>"


def test_joins_existing_global_provider(memory_exporter, traceroot_exported, caplog):
    host_provider = trace.get_tracer_provider()

    with (
        patch("opentelemetry.trace.set_tracer_provider") as mock_set,
        caplog.at_level(logging.INFO, logger="traceroot.client"),
    ):
        client = _init()

    assert client._provider is host_provider
    mock_set.assert_not_called()
    assert "already installed globally" in caplog.text

    @observe(name="joined-op")
    def op():
        return "ok"

    op()
    traceroot.flush()

    assert [s.name for s in traceroot_exported] == ["joined-op"]
    assert traceroot_exported[0].attributes["traceroot.sdk.name"]
    assert [s.name for s in memory_exporter.get_finished_spans()] == ["joined-op"]


def test_local_run_spans_skip_traceroot_but_reach_host_for_early_and_late_tracers(
    memory_exporter, traceroot_exported
):
    host_provider = trace.get_tracer_provider()
    early_tracer = host_provider.get_tracer("host-early")
    _init()
    late_tracer = host_provider.get_tracer("host-late")

    with mark_local_eval_run():
        with early_tracer.start_as_current_span("early-local"):
            pass
        with late_tracer.start_as_current_span("late-local"):
            pass
    with late_tracer.start_as_current_span("control"):
        pass
    traceroot.flush()

    host_spans = [s.name for s in memory_exporter.get_finished_spans()]
    assert host_spans == ["early-local", "late-local", "control"]
    assert [s.name for s in traceroot_exported] == ["control"]


def test_joined_provider_sampler_is_left_alone(memory_exporter, traceroot_exported):
    host_provider = trace.get_tracer_provider()
    original = host_provider.sampler
    _init()
    reset_traceroot()
    _init()
    assert host_provider.sampler is original
    assert not isinstance(original, LocalEvalSampler)


def test_shutdown_leaves_host_provider_running(memory_exporter, traceroot_exported):
    _init()
    traceroot.shutdown()
    traceroot_exported.clear()

    with trace.get_tracer("host-app").start_as_current_span("after-shutdown"):
        pass

    spans = memory_exporter.get_finished_spans()
    assert [s.name for s in spans] == ["after-shutdown"]
    assert "traceroot.sdk.name" not in spans[0].attributes
    assert traceroot_exported == []


def test_shutdown_processor_does_not_block_host_force_flush(traceroot_exported):
    # The provider stops at the first processor whose force_flush() returns False.
    reset_traceroot()
    host_provider = TracerProvider()
    with patch("opentelemetry.trace.get_tracer_provider", return_value=host_provider):
        _init()
    traceroot.shutdown()
    host_exporter = InMemorySpanExporter()
    host_provider.add_span_processor(BatchSpanProcessor(host_exporter, schedule_delay_millis=60000))

    with host_provider.get_tracer("host-app").start_as_current_span("after-shutdown"):
        pass

    assert host_provider.force_flush() is True
    assert [s.name for s in host_exporter.get_finished_spans()] == ["after-shutdown"]
    reset_traceroot()
    host_provider.shutdown()


@pytest.mark.parametrize(
    ("existing", "warning"),
    [(trace.ProxyTracerProvider(), None), (trace.NoOpTracerProvider(), "NoOpTracerProvider")],
    ids=["no-global-provider", "non-sdk-provider"],
)
def test_creates_and_sets_own_provider_without_a_global_sdk_provider(existing, warning, caplog):
    reset_traceroot()
    with (
        patch("opentelemetry.trace.get_tracer_provider", return_value=existing),
        patch("opentelemetry.trace.set_tracer_provider") as mock_set,
        caplog.at_level(logging.WARNING, logger="traceroot.client"),
    ):
        client = _init()

    mock_set.assert_called_once_with(client._provider)
    assert isinstance(client._provider.sampler, LocalEvalSampler)
    assert ("cannot be shared" in caplog.text) == bool(warning)
    assert (warning or "") in caplog.text
    reset_traceroot()


def _init_own_provider():
    reset_traceroot()
    with (
        patch("opentelemetry.trace.get_tracer_provider", return_value=trace.ProxyTracerProvider()),
        patch("opentelemetry.trace.set_tracer_provider"),
    ):
        return _init()


def _llm_span_with_long_history(client, n_messages):
    """OpenAI Agents' on_span_end shape: output.value first, then one attribute per message field."""
    with client._provider.get_tracer("t").start_as_current_span("response") as span:
        span.set_attribute("output.value", "final answer")
        for i in range(n_messages):
            span.set_attribute(f"llm.input_messages.{i}.message.role", "user")
            span.set_attribute(f"llm.input_messages.{i}.message.content", "hi")
    client.flush()


def test_own_provider_keeps_output_on_attribute_heavy_llm_span(traceroot_exported, monkeypatch):
    monkeypatch.delenv("OTEL_SPAN_ATTRIBUTE_COUNT_LIMIT", raising=False)
    monkeypatch.delenv("OTEL_ATTRIBUTE_COUNT_LIMIT", raising=False)
    client = _init_own_provider()
    _llm_span_with_long_history(client, 100)  # OTel's default limit of 128 would evict output.value

    span = traceroot_exported[0]
    assert span.attributes["output.value"] == "final answer"
    assert span.dropped_attributes == 0
    reset_traceroot()


def test_own_provider_honours_otel_attribute_count_limit_env(traceroot_exported, monkeypatch):
    monkeypatch.delenv("OTEL_SPAN_ATTRIBUTE_COUNT_LIMIT", raising=False)  # would take precedence
    monkeypatch.setenv("OTEL_ATTRIBUTE_COUNT_LIMIT", "50")
    client = _init_own_provider()
    _llm_span_with_long_history(client, 100)

    assert traceroot_exported[0].dropped_attributes > 0
    reset_traceroot()


@pytest.mark.parametrize(
    "empty_vars",
    [
        ["OTEL_ATTRIBUTE_COUNT_LIMIT"],
        ["OTEL_SPAN_ATTRIBUTE_COUNT_LIMIT"],
        ["OTEL_SPAN_ATTRIBUTE_COUNT_LIMIT", "OTEL_ATTRIBUTE_COUNT_LIMIT"],
    ],
)
def test_own_provider_treats_empty_otel_limit_env_as_unset(
    traceroot_exported, monkeypatch, empty_vars
):
    monkeypatch.delenv("OTEL_SPAN_ATTRIBUTE_COUNT_LIMIT", raising=False)
    monkeypatch.delenv("OTEL_ATTRIBUTE_COUNT_LIMIT", raising=False)
    for var in empty_vars:
        monkeypatch.setenv(var, "")  # e.g. `OTEL_ATTRIBUTE_COUNT_LIMIT=` in a Docker .env
    client = _init_own_provider()
    _llm_span_with_long_history(client, 100)

    span = traceroot_exported[0]
    assert span.attributes["output.value"] == "final answer"
    assert client._provider._span_limits.max_span_attributes == 1024
    reset_traceroot()
