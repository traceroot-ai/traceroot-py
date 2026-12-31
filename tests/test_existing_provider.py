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
from traceroot.transport.span_processor import (
    LocalEvalSampler,
    mark_local_eval_run,
    mark_recorded_by,
)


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


def test_redact_sees_attributes_an_integration_processor_adds_after_end(
    memory_exporter, traceroot_exported, monkeypatch
):
    """PydanticAIInstrumentor's OpenInferenceSpanProcessor rewrites GenAI attributes
    into OpenInference ones in on_end. initialize() registers it before traceroot's
    own processor (see client.py for why -- it closes a race between the batch
    worker thread and a same-provider integration processor's on_end), but redact
    must see the rewrite regardless of registration order, since a host can also
    add a processor to its own provider after initialize() has already returned.
    """
    import sys
    from unittest.mock import MagicMock

    from traceroot.instrumentation._instrumentors import PydanticAIInstrumentor
    from traceroot.instrumentation.registry import Integration

    host_provider = trace.get_tracer_provider()
    monkeypatch.setitem(sys.modules, "pydantic_ai", MagicMock())
    PydanticAIInstrumentor._instrumented = False
    # instrument() adds OpenInferenceSpanProcessor straight to host_provider, which
    # memory_exporter reuses across every test in the process (OTel only allows
    # setting the global TracerProvider once). Resetting _instrumented above makes
    # a later test's instrument() call run again, but it does not detach a
    # processor already added here -- so without undoing that too, every test
    # after this one would silently run with pydantic-ai rewriting enabled.
    # Snapshot and restore the processor tuple so this test leaves no trace.
    processors_before = host_provider._active_span_processor._span_processors
    try:
        with patch("traceroot.instrumentation.registry._is_package_installed", return_value=True):
            traceroot.initialize(
                api_key="test-key",
                host_url="http://127.0.0.1:9",
                integrations=[Integration.PYDANTIC_AI],
                redact=lambda attrs: attrs,
            )

        # OpenInferenceSpanProcessor must run (on_end) before this client's own
        # TracerootSpanProcessor: the latter only enqueues for its own background
        # worker, which races the rest of this synchronous on_end chain if it
        # isn't last. Matched by identity, not isinstance -- prior tests in this
        # shared, never-detached provider (see the snapshot/restore above) can
        # leave their own stale instances of either type behind, which an
        # isinstance-only match could pick up instead of the ones this test
        # itself just installed.
        from openinference.instrumentation.pydantic_ai import OpenInferenceSpanProcessor

        this_processor = traceroot.get_client()._span_processor
        processors = host_provider._active_span_processor._span_processors
        oi_index = next(
            i
            for i, p in enumerate(processors)
            if isinstance(p, OpenInferenceSpanProcessor) and p not in processors_before
        )
        tr_index = processors.index(this_processor)
        assert oi_index < tr_index

        with host_provider.get_tracer("pydantic-ai").start_as_current_span("chat gpt-4o") as span:
            span.set_attribute("gen_ai.operation.name", "chat")
            span.set_attribute("gen_ai.request.model", "gpt-4o")
        traceroot.flush()
    finally:
        PydanticAIInstrumentor._instrumented = False
        host_provider._active_span_processor._span_processors = processors_before

    attrs = traceroot_exported[0].attributes
    assert attrs["traceroot.redacted"] is True
    assert attrs.get("llm.model_name") == "gpt-4o"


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


def test_native_spans_of_a_recorded_call_skip_traceroot_but_reach_host(
    memory_exporter, traceroot_exported
):
    host_provider = trace.get_tracer_provider()
    _init()
    app = host_provider.get_tracer("app")
    native = host_provider.get_tracer("com.anthropic.sdk.python")
    bedrock = host_provider.get_tracer("com.anthropic.sdk.python.bedrock")
    lookalike = host_provider.get_tracer("com.anthropic.sdk.pythonic")

    with app.start_as_current_span("llm") as llm, mark_recorded_by(llm):
        with native.start_as_current_span("native"):
            pass
        with bedrock.start_as_current_span("native-bedrock"):
            pass
        with lookalike.start_as_current_span("lookalike"):
            pass
        with app.start_as_current_span("app-child"):
            pass
    with native.start_as_current_span("native-unmarked"):
        pass
    traceroot.flush()

    host_spans = [s.name for s in memory_exporter.get_finished_spans()]
    assert host_spans == [
        "native",
        "native-bedrock",
        "lookalike",
        "app-child",
        "llm",
        "native-unmarked",
    ]
    assert [s.name for s in traceroot_exported] == [
        "lookalike",
        "app-child",
        "llm",
        "native-unmarked",
    ]


@pytest.mark.parametrize("span", [None, trace.INVALID_SPAN], ids=["none", "not-recording"])
def test_native_span_kept_when_the_marking_span_is_not_recorded(
    memory_exporter, traceroot_exported, span
):
    host_provider = trace.get_tracer_provider()
    _init()
    native = host_provider.get_tracer("com.anthropic.sdk.python")

    with mark_recorded_by(span), native.start_as_current_span("native"):
        pass
    traceroot.flush()

    assert [s.name for s in traceroot_exported] == ["native"]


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
