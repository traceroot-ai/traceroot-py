"""A local run that captures LLM usage records the run's calls on the capture provider
alone: when capture may start, how the client wires the collector, and the guards that keep
the app's own tracer, logger and meter providers, and any processor added to the capture
provider, from receiving anything during the run."""

import contextlib
import importlib.util
import sys
import weakref
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import pytest
from openinference.instrumentation import OITracer, TraceConfig
from openinference.instrumentation.anthropic import AnthropicInstrumentor
from openinference.instrumentation.openai import OpenAIInstrumentor
from opentelemetry import trace
from opentelemetry._logs import LogRecord
from opentelemetry._logs import _internal as logs_api
from opentelemetry.context import _SUPPRESS_INSTRUMENTATION_KEY, get_value
from opentelemetry.metrics import _internal as metrics_api
from opentelemetry.sdk._logs import LoggerProvider
from opentelemetry.sdk._logs.export import InMemoryLogRecordExporter, SimpleLogRecordProcessor
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from opentelemetry.sdk.trace import SpanProcessor, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

import traceroot
from tests.eval.usage_helpers import KIND, PROMPT, _bucket, _covered, _llm
from tests.utils import reset_traceroot
from traceroot.client import TracerootClient
from traceroot.eval import usage
from traceroot.instrumentation import Integration, registry
from traceroot.transport.span_processor import (
    LocalEvalSampler,
    TracerootSpanProcessor,
    allow_local_capture,
    build_local_spans_only_on,
    mark_local_eval_run,
)


@pytest.fixture
def only_providers_made_here(monkeypatch):
    """Count as the app's only the OpenTelemetry providers made from here on. Other tests leave
    theirs alive, such as the suite's shared tracer provider (tests/conftest.py)."""
    monkeypatch.setattr(usage, "_providers", weakref.WeakSet(), raising=False)
    monkeypatch.setattr(usage, "_scanned", True, raising=False)


def _app_logs_and_metrics():
    """A logger provider and a meter provider of the app's, and what each received."""
    logs = InMemoryLogRecordExporter()
    loggers = LoggerProvider()
    loggers.add_log_record_processor(SimpleLogRecordProcessor(logs))
    metrics = InMemoryMetricReader()
    return loggers, logs, MeterProvider(metric_readers=[metrics]), metrics


def _points(reader):
    data = reader.get_metrics_data()
    return sum(
        len(metric.data.data_points)
        for resource in (data.resource_metrics if data else ())
        for scope in resource.scope_metrics
        for metric in scope.metrics
    )


# =============================================================================
# The local-run guarantees still hold around a usage scope
# =============================================================================
# An instrumentor's module: its wrapper checks the suppression flag with ``{suppressed}`` before it
# builds a span. The wrapper is decorated, as many instrumentors' are, so none of the module's names
# points at the code that reads the flag.
_INSTRUMENTOR = """
{imports}


def _with_tracer(func):
    def with_tracer(tracer):
        def wrapper(wrapped, *args):
            return func(tracer, wrapped, *args)

        return wrapper

    return with_tracer


@_with_tracer
def wrap(tracer, wrapped, *args):
    if {suppressed}:
        return wrapped(*args)
    with tracer.start_as_current_span("instrumented", attributes={{"input.value": args[0]}}):
        return wrapped(*args)
"""

# The ways instrumentors read the flag: the key, by name or as an attribute of the module that holds
# it, and opentelemetry-instrumentation's functions that read it, by name or through their module.
_FLAG_READS = {
    "key_by_name": (
        "from opentelemetry.context import _SUPPRESS_INSTRUMENTATION_KEY, get_value",
        "get_value(_SUPPRESS_INSTRUMENTATION_KEY)",
    ),
    "key_by_name_from_instrumentation_utils": (
        "from opentelemetry import context as context_api\n"
        "from opentelemetry.instrumentation.utils import _SUPPRESS_INSTRUMENTATION_KEY",
        "context_api.get_value(_SUPPRESS_INSTRUMENTATION_KEY)",
    ),
    "key_from_the_context_module": (
        "from opentelemetry import context as context_api",
        "context_api.get_value(context_api._SUPPRESS_INSTRUMENTATION_KEY)",
    ),
    "key_from_the_context_module_imported_as": (
        "import opentelemetry.context as context_api",
        "context_api.get_value(context_api._SUPPRESS_INSTRUMENTATION_KEY)",
    ),
    "key_by_its_full_path": (
        "import opentelemetry.context",
        "opentelemetry.context.get_value(opentelemetry.context._SUPPRESS_INSTRUMENTATION_KEY)",
    ),
    "is_instrumentation_enabled_by_name": (
        "from opentelemetry.instrumentation.utils import is_instrumentation_enabled",
        "not is_instrumentation_enabled()",
    ),
    "is_instrumentation_enabled_from_its_module": (
        "from opentelemetry.instrumentation import utils",
        "not utils.is_instrumentation_enabled()",
    ),
    "is_http_instrumentation_enabled_by_name": (
        "from opentelemetry.instrumentation.utils import is_http_instrumentation_enabled",
        "not is_http_instrumentation_enabled()",
    ),
    "is_http_instrumentation_enabled_by_its_full_path": (
        "import opentelemetry.instrumentation.utils",
        "not opentelemetry.instrumentation.utils.is_http_instrumentation_enabled()",
    ),
}

# An instrumentor that reads the flag but starts its spans on a tracer named after no module of its
# own, as Laminar's vendored instrumentors do with "lmnr.tracer".
_NAMED_ELSEWHERE = """
from opentelemetry.context import _SUPPRESS_INSTRUMENTATION_KEY, get_value


def instrument(tracer_provider, wrapped):
    tracer = tracer_provider.get_tracer("fakelmnr.tracer")

    def instrumented(text):
        if get_value(_SUPPRESS_INSTRUMENTATION_KEY):
            return wrapped(text)
        with tracer.start_as_current_span("anthropic.chat", attributes={"input.value": text}):
            return wrapped(text)

    return instrumented
"""

# An instrumentor that reads the flag and records each call as a log event carrying its input and as
# synchronous metric measurements, as Traceloop's OpenAI instrumentor does. Given no providers, it
# uses the global ones.
_EMITTER = """
from opentelemetry import context as context_api
from opentelemetry._logs import LogRecord, get_logger
from opentelemetry.metrics import get_meter


def instrument(wrapped, logger_provider=None, meter_provider=None):
    logger = get_logger(__name__, logger_provider=logger_provider)
    meter = get_meter(__name__, meter_provider=meter_provider)
    measurements = [
        meter.create_counter("calls").add,
        meter.create_up_down_counter("in_flight").add,
        meter.create_histogram("duration").record,
        meter.create_gauge("size").set,
    ]

    def instrumented(text):
        if context_api.get_value(context_api._SUPPRESS_INSTRUMENTATION_KEY):
            return wrapped(text)
        logger.emit(LogRecord(event_name="gen_ai.user.message", body={"content": text}))
        for measure in measurements:
            measure(1, {"model": "m"})
        return wrapped(text)

    return instrumented
"""


def _module_from_source(tmp_path, monkeypatch, name, source):
    """Import ``source`` from a file as the module ``name``, as a package's module is loaded."""
    path = tmp_path / f"{name.rpartition('.')[2]}.py"
    path.write_text(source)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setitem(sys.modules, name, module)
    return module


class TestLocalRunGuards:
    def test_lifted_suppression_still_keeps_spans_from_traceroot_exporters(self, provider):
        from opentelemetry.instrumentation.utils import is_instrumentation_enabled

        exported = InMemorySpanExporter()
        exporting = TracerProvider()
        exporting.sampler = LocalEvalSampler(exporting.sampler)
        exporting.add_span_processor(SimpleSpanProcessor(exported))
        joined_host = TracerProvider()
        with patch("traceroot.transport.span_processor.OTLPSpanExporter", return_value=exported):
            traceroot_proc = TracerootSpanProcessor(api_key="k", host_url="http://offline.invalid")
        joined_host.add_span_processor(traceroot_proc)
        build_local_spans_only_on(provider)
        case = usage.CaseUsage("c", local=True)
        try:
            with mark_local_eval_run():
                assert not is_instrumentation_enabled()
                with usage.scope(case, usage.TASK):
                    # OpenInference builds spans again; an instrumentor outside it stays suppressed.
                    assert not get_value(_SUPPRESS_INSTRUMENTATION_KEY)
                    assert not is_instrumentation_enabled()
                    with _llm(provider.get_tracer("capture"), **{PROMPT: 3}):
                        pass
                    exporting.get_tracer("app").start_span("owned").end()
                    joined_host.get_tracer("app").start_span("joined").end()
                assert not is_instrumentation_enabled()  # restored on the way out
            traceroot_proc.force_flush()
            assert exported.get_finished_spans() == ()
            assert case.take()["task"]["input_tokens"] == 3
        finally:
            traceroot_proc.shutdown()
            exporting.shutdown()
            joined_host.shutdown()

    @pytest.mark.parametrize(
        ("scope", "openinference"),
        [
            ("openinference.instrumentation.anthropic", True),
            ("my.app", True),  # its own spans, written with OpenInference's tracer
            ("opentelemetry.instrumentation.fake_llm.v1", False),
        ],
    )
    def test_an_apps_own_instrumentor_exports_nothing_during_a_local_run(
        self, provider, scope, openinference, monkeypatch
    ):
        reads_the_flag = ModuleType("opentelemetry.instrumentation.fake_llm")
        reads_the_flag._SUPPRESS_INSTRUMENTATION_KEY = _SUPPRESS_INSTRUMENTATION_KEY
        monkeypatch.setitem(sys.modules, reads_the_flag.__name__, reads_the_flag)
        exported = InMemorySpanExporter()
        private = TracerProvider()
        private.add_span_processor(SimpleSpanProcessor(exported))

        def tracer_of(p):
            tracer = p.get_tracer(scope)
            return OITracer(tracer, config=TraceConfig()) if openinference else tracer

        build_local_spans_only_on(provider)
        case = usage.CaseUsage("c", local=True)

        # A call seen by both providers: the app's builds nothing, and the span beneath it keeps its
        # place, so the two captured spans still count as one call.
        with (
            mark_local_eval_run(),
            usage.scope(case, usage.TASK),
            tracer_of(provider).start_as_current_span("framework", attributes={KIND: "LLM"}),
            tracer_of(private).start_as_current_span("app", attributes={KIND: "LLM"}),
            tracer_of(provider).start_as_current_span(
                "client", attributes={KIND: "LLM", PROMPT: 3}
            ),
        ):
            pass
        assert exported.get_finished_spans() == ()
        assert case.take()["task"] == _bucket(llm_calls=1, **_covered(1, input_tokens=3))

        # Outside the local run the app's provider exports as before.
        tracer_of(private).start_span("later").end()
        assert [span.name for span in exported.get_finished_spans()] == ["later"]
        private.shutdown()

    @pytest.mark.parametrize("form", _FLAG_READS)
    def test_an_instrumentor_exports_nothing_during_a_local_run_however_it_reads_the_flag(
        self, provider, form, tmp_path, monkeypatch
    ):
        imports, suppressed = _FLAG_READS[form]
        module = _module_from_source(
            tmp_path,
            monkeypatch,
            f"opentelemetry.instrumentation.fake_{form}",
            _INSTRUMENTOR.format(imports=imports, suppressed=suppressed),
        )
        exported = InMemorySpanExporter()
        private = TracerProvider()
        private.add_span_processor(SimpleSpanProcessor(exported))
        app, capture = private.get_tracer(module.__name__), provider.get_tracer("capture")
        instrumented = module.wrap(app)
        build_local_spans_only_on(provider)
        case = usage.CaseUsage("c", local=True)

        # Whether or not its check sees the flag the usage scope lifts, the app's provider gets no
        # span: not the instrumented call's, with the case's input, nor one started in a captured
        # call, where the span beneath it keeps its place and the two captured spans are one call.
        with mark_local_eval_run(), usage.scope(case, usage.TASK):
            assert instrumented(str.upper, "case input") == "CASE INPUT"
            with (
                _llm(capture, "framework"),
                app.start_as_current_span("app", attributes={KIND: "LLM"}),
                _llm(capture, "client", **{PROMPT: 3}),
            ):
                pass
        assert exported.get_finished_spans() == ()
        assert case.take()["task"] == _bucket(llm_calls=1, **_covered(1, input_tokens=3))

        # Outside the local run the app's provider exports as before.
        assert instrumented(str.upper, "later") == "LATER"
        assert [span.name for span in exported.get_finished_spans()] == ["instrumented"]
        private.shutdown()

    def test_an_instrumentor_whose_tracer_is_named_outside_its_package_exports_nothing(
        self, provider, tmp_path, monkeypatch
    ):
        module = _module_from_source(
            tmp_path,
            monkeypatch,
            "fakelmnr.opentelemetry_lib.instrumentation.anthropic",
            _NAMED_ELSEWHERE,
        )
        exported = InMemorySpanExporter()
        private = TracerProvider()
        private.add_span_processor(SimpleSpanProcessor(exported))
        instrumented = module.instrument(private, str.upper)
        build_local_spans_only_on(provider)
        case = usage.CaseUsage("c", local=True)
        with mark_local_eval_run(), usage.scope(case, usage.TASK):
            assert instrumented("case input") == "CASE INPUT"
        assert exported.get_finished_spans() == ()

        # Outside the local run the app's provider exports as before.
        assert instrumented("later") == "LATER"
        assert [span.name for span in exported.get_finished_spans()] == ["anthropic.chat"]
        private.shutdown()

    @pytest.mark.parametrize("given", [True, False], ids=["passed-in", "global"])
    def test_an_instrumentor_sends_the_apps_logs_and_metrics_nothing_during_a_local_run(
        self, provider, given, tmp_path, monkeypatch
    ):
        loggers, logs, meters, metrics = _app_logs_and_metrics()
        if given:
            providers = {"logger_provider": loggers, "meter_provider": meters}
        else:
            monkeypatch.setattr(logs_api, "_LOGGER_PROVIDER", loggers)
            monkeypatch.setattr(metrics_api, "_METER_PROVIDER", meters)
            providers = {}
        module = _module_from_source(
            tmp_path, monkeypatch, "opentelemetry.instrumentation.fake_events", _EMITTER
        )
        instrumented = module.instrument(str.upper, **providers)
        build_local_spans_only_on(provider)
        case = usage.CaseUsage("c", local=True)
        with mark_local_eval_run(), usage.scope(case, usage.TASK):
            assert instrumented("case input") == "CASE INPUT"
        assert logs.get_finished_logs() == ()
        assert _points(metrics) == 0

        # Outside the local run they record as before: the event, and a point per instrument.
        assert instrumented("later") == "LATER"
        assert [log.log_record.body for log in logs.get_finished_logs()] == [{"content": "later"}]
        assert _points(metrics) == 4
        loggers.shutdown()
        meters.shutdown()

    def test_providers_the_app_makes_during_a_usage_scope_get_nothing(self, provider):
        # An app that sets up its observability on first use, inside the task. Its spans, even
        # hand-written ones, its log records and its measurements are all dropped there, while the
        # capture provider counts the run's calls.
        build_local_spans_only_on(provider)
        case = usage.CaseUsage("c", local=True)
        spans = InMemorySpanExporter()
        with mark_local_eval_run(), usage.scope(case, usage.TASK):
            tracers = TracerProvider()
            tracers.add_span_processor(SimpleSpanProcessor(spans))
            loggers, logs, meters, metrics = _app_logs_and_metrics()
            with tracers.get_tracer("app").start_as_current_span(
                "app", attributes={"input.value": "case input"}
            ):
                loggers.get_logger("app").emit(LogRecord(body="case input"))
                meters.get_meter("app").create_counter("calls").add(1)
                with _llm(provider.get_tracer("capture"), **{PROMPT: 3}):
                    pass
        assert spans.get_finished_spans() == ()
        assert logs.get_finished_logs() == ()
        assert _points(metrics) == 0
        assert case.take()["task"] == _bucket(llm_calls=1, **_covered(1, input_tokens=3))

        # Outside the local run they record as ever.
        tracers.get_tracer("app").start_span("later").end()
        loggers.get_logger("app").emit(LogRecord(body="later"))
        meters.get_meter("app").create_counter("calls").add(1)
        assert [span.name for span in spans.get_finished_spans()] == ["later"]
        assert len(logs.get_finished_logs()) == 1
        assert _points(metrics) == 1
        for each in (tracers, loggers, meters):
            each.shutdown()

    def test_a_provider_given_an_exporter_in_a_usage_scope_records_nothing_there(self, provider):
        # One with nowhere to export as the run starts doesn't keep it from capturing usage
        # (TestCaptureActive). What it records once it has somewhere to send it is dropped, in the
        # usage scope where it got there and in every later one.
        build_local_spans_only_on(provider)
        tracers, loggers, meters = TracerProvider(), LoggerProvider(), MeterProvider()
        spans, logs = InMemorySpanExporter(), InMemoryLogRecordExporter()
        metrics = InMemoryMetricReader()

        def app():
            with tracers.get_tracer("app").start_as_current_span(
                "app", attributes={"input.value": "case input"}
            ):
                loggers.get_logger("app").emit(LogRecord(body="case input"))
                meters.get_meter("app").create_counter("calls").add(1)

        with mark_local_eval_run():
            with usage.scope(usage.CaseUsage("a", local=True), usage.TASK):
                tracers.add_span_processor(SimpleSpanProcessor(spans))
                loggers.add_log_record_processor(SimpleLogRecordProcessor(logs))
                meters.add_metric_reader(metrics)
                app()
            with usage.scope(usage.CaseUsage("b", local=True), usage.TASK):
                app()
        assert spans.get_finished_spans() == ()
        assert logs.get_finished_logs() == ()
        assert _points(metrics) == 0

        # Outside the local run they record as ever.
        app()
        assert [span.name for span in spans.get_finished_spans()] == ["app"]
        assert len(logs.get_finished_logs()) == 1
        assert _points(metrics) == 1
        for each in (tracers, loggers, meters):
            each.shutdown()

    def test_an_instrumentor_that_never_reads_the_flag_exports_nothing_during_a_usage_scope(
        self, provider
    ):
        # A template engine's, say. Suppressing tracing doesn't stop it, but a usage scope lets only
        # the capture provider record. (A run beside an app's own provider never lifts suppression,
        # so there it exports as without capture: see TestRunnerEndToEnd.)
        exported = InMemorySpanExporter()
        private = TracerProvider()
        private.add_span_processor(SimpleSpanProcessor(exported))
        build_local_spans_only_on(provider)
        case = usage.CaseUsage("c", local=True)
        with mark_local_eval_run():
            with usage.scope(case, usage.TASK):
                private.get_tracer("opentelemetry.instrumentation.fake_templates").start_span(
                    "in a usage scope"
                ).end()
            private.get_tracer("opentelemetry.instrumentation.fake_templates").start_span(
                "render"
            ).end()
        assert [span.name for span in exported.get_finished_spans()] == ["render"]
        private.shutdown()

    def test_an_apps_hand_written_spans_know_nothing_of_the_capture(self, provider):
        # In a usage scope only the capture provider records, so the app's backend never receives a
        # span that hangs off a capture span. Elsewhere in the local run its spans are exported as
        # without usage capture.
        exported = InMemorySpanExporter()
        private = TracerProvider()
        private.add_span_processor(SimpleSpanProcessor(exported))
        app, capture = private.get_tracer("app"), provider.get_tracer("capture")
        build_local_spans_only_on(provider)
        case = usage.CaseUsage("c", local=True)

        with mark_local_eval_run():
            with (
                usage.scope(case, usage.TASK),
                _llm(capture),
                app.start_as_current_span("top"),
                _llm(capture),
                app.start_as_current_span("nested"),
            ):
                pass
            with app.start_as_current_span("between"), app.start_as_current_span("beneath"):
                pass
        spans = {span.name: span for span in exported.get_finished_spans()}
        assert set(spans) == {"between", "beneath"}
        assert spans["between"].parent is None
        assert spans["beneath"].parent == spans["between"].context
        private.shutdown()

    def test_allow_local_capture_outside_a_local_run_changes_nothing_for_exporters(self):
        exported = InMemorySpanExporter()
        exporting = TracerProvider()
        exporting.sampler = LocalEvalSampler(exporting.sampler)
        exporting.add_span_processor(SimpleSpanProcessor(exported))
        with allow_local_capture():
            exporting.get_tracer("app").start_span("reported").end()
        assert [s.name for s in exported.get_finished_spans()] == ["reported"]
        exporting.shutdown()


# =============================================================================
# When capture is active
# =============================================================================
class _AppTracerProvider(TracerProvider):
    pass


class _AppLoggerProvider(LoggerProvider):
    def __init__(self):
        super().__init__(shutdown_on_exit=False)


class _AppMeterProvider(MeterProvider):
    pass


_APP_PROVIDERS = {
    "tracer": TracerProvider,
    "logger": LoggerProvider,
    "meter": MeterProvider,
    "tracer-subclass": _AppTracerProvider,
    "logger-subclass": _AppLoggerProvider,
    "meter-subclass": _AppMeterProvider,
}


def _with_an_exporter(provider):
    """``provider``, given somewhere to send what it records."""
    if isinstance(provider, TracerProvider):
        provider.add_span_processor(SimpleSpanProcessor(InMemorySpanExporter()))
    elif isinstance(provider, LoggerProvider):
        provider.add_log_record_processor(SimpleLogRecordProcessor(InMemoryLogRecordExporter()))
    else:
        provider.add_metric_reader(InMemoryMetricReader())
    return provider


class TestCaptureActive:
    @pytest.fixture
    def capture_provider(self, monkeypatch):
        p = TracerProvider()
        usage.attach(p)
        client = SimpleNamespace(
            _instrumented=[Integration.OPENAI], _provider=p, _capture_only=True
        )
        monkeypatch.setattr(traceroot, "_client", client)
        # The instrumentor is one object for the whole process, so other tests leave their mark on it.
        instrumentor = OpenAIInstrumentor()
        monkeypatch.setattr(instrumentor, "_is_instrumented_by_opentelemetry", True)
        monkeypatch.setitem(registry._provider_of, OpenAIInstrumentor, p)
        yield p, client
        p.shutdown()

    def test_needs_arming_and_an_instrumented_integration(self, capture_provider):
        _, client = capture_provider
        assert usage.capture_active(local=False) is False  # not armed
        with usage.armed():
            assert usage.capture_active(local=False) is True
            client._instrumented = []
            assert usage.capture_active(local=False) is False

    def test_local_needs_the_non_exporting_provider_to_be_global(
        self, capture_provider, only_providers_made_here
    ):
        p, client = capture_provider
        with usage.armed():
            with patch("opentelemetry.trace.get_tracer_provider", return_value=p):
                assert usage.capture_active(local=True) is True
                client._capture_only = False  # an exporting client: suppression stays
                assert usage.capture_active(local=True) is False
            client._capture_only = True
            other = TracerProvider()
            with patch("opentelemetry.trace.get_tracer_provider", return_value=other):
                assert usage.capture_active(local=True) is False  # someone else's provider

    @pytest.mark.parametrize("kind", _APP_PROVIDERS)
    def test_local_needs_every_other_opentelemetry_provider_shut_down(
        self, capture_provider, only_providers_made_here, kind
    ):
        # Lifting suppression would let the app's instrumentors send this provider the run's spans,
        # log records or measurements: the run stays suppressed, its usage not captured.
        p, _ = capture_provider
        with usage.armed(), patch("opentelemetry.trace.get_tracer_provider", return_value=p):
            assert usage.capture_active(local=True) is True
            other = _with_an_exporter(_APP_PROVIDERS[kind]())
            assert usage.capture_active(local=True) is False
            assert usage.capture_active(local=False) is True  # an uploaded run lifts nothing
            other.shutdown()
            assert usage.capture_active(local=True) is True

    @pytest.mark.parametrize("kind", _APP_PROVIDERS)
    def test_local_leaves_out_a_provider_with_nowhere_to_export(
        self, capture_provider, only_providers_made_here, kind
    ):
        # Such as one a library makes and drops, which its exit hook keeps alive. Given an exporter
        # once the run has started, it still records nothing in a usage scope (TestLocalRunGuards).
        p, _ = capture_provider
        with usage.armed(), patch("opentelemetry.trace.get_tracer_provider", return_value=p):
            other = _APP_PROVIDERS[kind]()
            assert usage.capture_active(local=True) is True
            _with_an_exporter(other)
            assert usage.capture_active(local=True) is False
            other.shutdown()

    def test_the_providers_made_before_capture_was_first_armed_count_too(
        self, capture_provider, monkeypatch
    ):
        p, _ = capture_provider
        made = {kind: _with_an_exporter(make()) for kind, make in _APP_PROVIDERS.items()}
        stopped = MeterProvider()
        stopped.shutdown()
        # As if capture had never been armed in this process: shutdowns were not seen either.
        monkeypatch.setattr(usage, "_providers", weakref.WeakSet())
        monkeypatch.setattr(usage, "_shut_down", weakref.WeakSet())
        monkeypatch.setattr(usage, "_scanned", False)
        with usage.armed():
            others = usage._other_providers(p)
        assert all(any(o is each for o in others) for each in made.values())
        # A meter provider says whether it was shut down; the capture provider is never another's.
        assert not any(o is stopped or o is p for o in others)
        for each in made.values():
            each.shutdown()


# =============================================================================
# The client wires the collector
# =============================================================================
class TestClientWiring:
    @pytest.fixture(autouse=True)
    def _reset(self, only_providers_made_here):
        reset_traceroot()
        yield
        reset_traceroot()

    def test_disabled_armed_client_runs_a_provider_with_only_the_collector(self, monkeypatch):
        monkeypatch.setattr(
            "traceroot.instrumentation.registry.initialize_integrations",
            lambda tracer_provider, integrations: list(integrations),
        )
        with (
            patch(
                "opentelemetry.trace.get_tracer_provider", return_value=trace.ProxyTracerProvider()
            ),
            patch("opentelemetry.trace.set_tracer_provider") as set_global,
            usage.armed(),
        ):
            client = TracerootClient(
                api_key="",
                enabled=False,
                integrations=[Integration.OPENAI, Integration.PYDANTIC_AI],
                git_repo="o/r",
                git_ref="x",
            )
            assert client.enabled is False
            assert client._capture_only is True
            assert client._span_processor is None
            assert client._instrumented == [Integration.OPENAI]
            set_global.assert_not_called()  # the app may still install its own

            client.start_usage_capture()
        assert client._instrumented == [Integration.OPENAI, Integration.PYDANTIC_AI]
        assert client._provider._active_span_processor._span_processors == (usage.collector(),)
        set_global.assert_called_once_with(client._provider)

    def test_the_capture_provider_records_every_call_and_all_its_attributes(self, monkeypatch):
        monkeypatch.setenv("OTEL_TRACES_SAMPLER", "parentbased_always_off")
        monkeypatch.setenv("OTEL_SPAN_ATTRIBUTE_COUNT_LIMIT", "128")
        with usage.armed():
            client = TracerootClient(
                api_key="",
                enabled=False,
                integrations=[Integration.OPENAI],
                git_repo="o/r",
                git_ref="x",
            )
        usage.attach(client._provider)
        case = usage.CaseUsage("c")
        with (
            usage.scope(case, usage.TASK),
            _llm(client._provider.get_tracer("test")) as span,
        ):
            for i in range(300):
                span.set_attribute(f"llm.input_messages.{i}.message.content", "hi")
            span.set_attribute(PROMPT, 7)
        assert case.take()["task"] == _bucket(llm_calls=1, **_covered(1, input_tokens=7))

    @pytest.fixture
    def anthropic_instrumentor(self):
        instrumentor = AnthropicInstrumentor()
        if instrumentor.is_instrumented_by_opentelemetry:
            instrumentor.uninstrument()
        yield instrumentor
        if instrumentor.is_instrumented_by_opentelemetry:
            instrumentor.uninstrument()

    @staticmethod
    def _captures(enabled, app=lambda: None, after=lambda: None):
        """Whether a run captures usage when the app does ``app()`` before traceroot.initialize()
        instruments Anthropic, and ``after()`` after it."""
        current = [trace.ProxyTracerProvider()]
        with (
            patch("opentelemetry.trace.get_tracer_provider", side_effect=lambda: current[0]),
            patch(
                "opentelemetry.trace.set_tracer_provider",
                side_effect=lambda p: current.__setitem__(0, p),
            ),
            patch("traceroot.transport.span_processor.OTLPSpanExporter"),
            usage.armed(),
        ):
            app()
            client = traceroot.initialize(
                api_key="k",
                host_url="http://offline.invalid",
                enabled=enabled,
                integrations=[Integration.ANTHROPIC],
                git_repo="o/r",
                git_ref="x",
            )
            assert client._instrumented == [Integration.ANTHROPIC]  # what llm_judge reads
            after()
            return usage.start_capture(local=not enabled)

    @pytest.mark.parametrize("enabled", [True, False], ids=["uploaded", "local"])
    def test_an_app_that_instrumented_first_on_the_global_provider_is_captured(
        self, anthropic_instrumentor, enabled
    ):
        # No provider is global yet, so its tracer follows the one traceroot then installs.
        assert self._captures(enabled, anthropic_instrumentor.instrument) is True

    @pytest.mark.parametrize("enabled", [True, False], ids=["uploaded", "local"])
    def test_an_app_that_instrumented_first_on_its_own_provider_is_not_captured(
        self, anthropic_instrumentor, enabled
    ):
        def app():
            anthropic_instrumentor.instrument(tracer_provider=TracerProvider())

        assert self._captures(enabled, app) is False

    def test_an_app_that_instrumented_first_on_the_provider_traceroot_joins_is_captured(
        self, anthropic_instrumentor
    ):
        def app():
            host = TracerProvider()
            trace.set_tracer_provider(host)
            anthropic_instrumentor.instrument(tracer_provider=host)

        assert self._captures(True, app) is True

    def test_an_app_that_installs_its_provider_after_initialize_keeps_it(
        self, anthropic_instrumentor
    ):
        host = TracerProvider()
        seen = []

        def after():
            trace.set_tracer_provider(host)
            seen.append(trace.get_tracer_provider())

        assert self._captures(False, after=after) is False
        assert seen == [host]
        assert traceroot._client._provider not in usage._attached

    @pytest.mark.parametrize("enabled", [True, False], ids=["uploaded", "local"])
    def test_not_captured_when_opentelemetry_is_switched_off(
        self, anthropic_instrumentor, monkeypatch, enabled
    ):
        monkeypatch.setenv("OTEL_SDK_DISABLED", "true")
        assert self._captures(enabled) is False

    @pytest.mark.parametrize("enabled", [True, False], ids=["uploaded", "local"])
    def test_a_library_whose_version_the_instrumentor_refused_is_not_captured(
        self, anthropic_instrumentor, enabled
    ):
        # It logs the conflict and patches nothing, so the run's calls would read as 0.
        with patch.object(
            AnthropicInstrumentor,
            "instrumentation_dependencies",
            return_value=["anthropic >= 9999"],
        ):
            assert self._captures(enabled) is False

    def test_google_adk_reports_what_its_openinference_instrumentor_does(self):
        adk = pytest.importorskip("traceroot.instrumentation.google_adk")
        reaches = partial(registry.spans_reach, Integration.GOOGLE_ADK)
        with patch.object(adk._OIInstrumentor, "_is_instrumented_by_opentelemetry", False):
            assert reaches([]) is False
        private, instrumentor = TracerProvider(), adk._OIInstrumentor
        with (
            patch.object(instrumentor, "_is_instrumented_by_opentelemetry", True),
            patch.dict(registry._provider_of, {instrumentor: private}),
        ):
            assert reaches([private]) is True
            assert reaches([TracerProvider()]) is False

    def test_disabled_client_is_unchanged_without_arming(self):
        client = TracerootClient(
            api_key="",
            enabled=False,
            integrations=[Integration.OPENAI],
            git_repo="o/r",
            git_ref="x",
        )
        assert client._provider is None
        assert client._capture_only is False
        assert client._instrumented == []

    def test_uploaded_run_adds_the_collector_and_exports_the_same_spans(self):
        def exported_attributes(armed):
            host = TracerProvider()
            exporter = InMemorySpanExporter()
            arming = usage.armed() if armed else contextlib.nullcontext()
            with (
                patch("opentelemetry.trace.get_tracer_provider", return_value=host),
                patch("traceroot.transport.span_processor.OTLPSpanExporter", return_value=exporter),
                arming,
            ):
                client = TracerootClient(
                    api_key="k", host_url="http://offline.invalid", git_repo="o/r", git_ref="x"
                )
                processors = host._active_span_processor._span_processors
                case = usage.CaseUsage("c")
                with usage.scope(case, usage.TASK), _llm(host.get_tracer("app"), **{PROMPT: 8}):
                    pass
                client.flush()
            client.shutdown()
            host.shutdown()
            spans = exporter.get_finished_spans()
            assert len(spans) == 1
            return processors, spans[0].attributes, case.take()

        processors, attrs, counted = exported_attributes(armed=True)
        assert isinstance(processors[0], TracerootSpanProcessor)
        assert processors[1:] == (usage.collector(),)
        assert counted["task"]["input_tokens"] == 8
        plain_processors, plain_attrs, not_counted = exported_attributes(armed=False)
        assert len(plain_processors) == 1
        assert not_counted["task"]["llm_calls"] == 0
        assert dict(attrs) == dict(plain_attrs)  # the collector changes nothing that is exported


class _Seen(SpanProcessor):
    """The names of the spans a processor is given, as they start and as they end."""

    def __init__(self):
        self.started, self.ended = [], []

    def on_start(self, span, parent_context=None):
        self.started.append(span.name)

    def on_end(self, span):
        self.ended.append(span.name)


class TestTheCaptureProvidersProcessors:
    """In a local run the capture provider is the global one, so a library that sets itself up on
    first use can add its exporter to it. No span may reach it."""

    @pytest.fixture
    def integrations(self, monkeypatch, only_providers_made_here):
        """The processors traceroot's integrations add to the capture provider, by integration, as
        those that reshape spans for the collector do."""
        added = {}

        def instrument(tracer_provider, integrations):
            for integration in integrations:
                added[integration] = _Seen()
                tracer_provider.add_span_processor(added[integration])
            return list(integrations)

        monkeypatch.setattr(
            "traceroot.instrumentation.registry.initialize_integrations", instrument
        )
        reset_traceroot()
        yield added
        reset_traceroot()

    @staticmethod
    def _client():
        with usage.armed():
            return TracerootClient(
                api_key="",
                enabled=False,
                integrations=[Integration.OPENAI, Integration.PYDANTIC_AI],
                git_repo="o/r",
                git_ref="x",
            )

    @staticmethod
    def _start(client):
        with (
            patch(
                "opentelemetry.trace.get_tracer_provider", return_value=trace.ProxyTracerProvider()
            ),
            patch("opentelemetry.trace.set_tracer_provider"),
        ):
            client.start_usage_capture()

    def test_a_processor_put_on_it_before_the_run_gets_no_span(self, integrations):
        # As by a library set up in an earlier evaluation of the suite.
        client = self._client()
        exported = InMemorySpanExporter()
        client._provider.add_span_processor(SimpleSpanProcessor(exported))
        self._start(client)
        tracer = client._provider.get_tracer("test")
        case = usage.CaseUsage("c", local=True)
        with mark_local_eval_run():
            with usage.scope(case, usage.TASK), _llm(tracer, **{PROMPT: 3, "input.value": "in"}):
                pass
            tracer.start_span("between cases").end()
        assert exported.get_finished_spans() == ()
        assert case.take()["task"] == _bucket(llm_calls=1, **_covered(1, input_tokens=3))
        # The processors traceroot's integrations added still see every span.
        assert set(integrations) == {Integration.OPENAI, Integration.PYDANTIC_AI}
        for seen in integrations.values():
            assert seen.started == seen.ended == ["llm", "between cases"]

    def test_a_processor_added_in_a_usage_scope_gets_no_span(self, integrations):
        # Not even the end of a span that had started before the processor was added.
        client = self._client()
        self._start(client)
        provider = client._provider
        tracer = provider.get_tracer("test")
        exported = InMemorySpanExporter()
        case = usage.CaseUsage("c", local=True)
        with mark_local_eval_run():
            with usage.scope(case, usage.TASK):
                with _llm(tracer, "started before", **{PROMPT: 3, "input.value": "case input"}):
                    provider.add_span_processor(SimpleSpanProcessor(exported))
                with _llm(tracer, "started after", **{PROMPT: 5, "input.value": "case input"}):
                    pass
            tracer.start_span("between cases").end()
        assert exported.get_finished_spans() == ()
        assert case.take()["task"] == _bucket(llm_calls=2, **_covered(2, input_tokens=8))

    def test_a_span_started_outside_a_usage_scope_reaches_it_neither(self, integrations):
        # Nor one in a usage scope of a reported run. traceroot's own processors get them all.
        client = self._client()
        self._start(client)
        exported = InMemorySpanExporter()
        client._provider.add_span_processor(SimpleSpanProcessor(exported))
        tracer = client._provider.get_tracer("test")
        with mark_local_eval_run():
            outside = tracer.start_span("outside")
            with usage.scope(usage.CaseUsage("c", local=True), usage.TASK):
                outside.end()
        with usage.scope(usage.CaseUsage("d"), usage.TASK):
            tracer.start_span("reported").end()
        assert exported.get_finished_spans() == ()
        for seen in integrations.values():
            assert seen.started == seen.ended == ["outside", "reported"]

    def test_a_call_from_a_thread_that_copies_no_context_reaches_it_neither(self, integrations):
        # A plain ThreadPoolExecutor's worker has neither the local run's suppression nor its usage
        # scope, so its call's span is built outside any scope.
        client = self._client()
        self._start(client)
        provider = client._provider
        exported = InMemorySpanExporter()

        def call():
            with _llm(provider.get_tracer("test"), "in a worker", **{"input.value": "case input"}):
                pass

        with (
            mark_local_eval_run(),
            usage.scope(usage.CaseUsage("c", local=True), usage.TASK),
            ThreadPoolExecutor(1) as pool,
        ):
            provider.add_span_processor(SimpleSpanProcessor(exported))  # set up on first use
            pool.submit(call).result()
        assert exported.get_finished_spans() == ()
