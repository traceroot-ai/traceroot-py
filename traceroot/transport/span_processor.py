"""Span processor for traceroot OpenTelemetry integration.

This module defines the TracerootSpanProcessor class, which extends
OpenTelemetry's BatchSpanProcessor with traceroot-specific configuration.
"""

import logging
import os
import threading
from collections import OrderedDict
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

from openinference.instrumentation import suppress_tracing
from opentelemetry import trace as otel_trace
from opentelemetry.context import (
    _SUPPRESS_INSTRUMENTATION_KEY,
    attach,
    create_key,
    detach,
    get_current,
    get_value,
    set_value,
)
from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
    Compression,
    OTLPSpanExporter,
)
from opentelemetry.instrumentation.utils import is_instrumentation_enabled
from opentelemetry.sdk.trace import (
    Event,
    ReadableSpan,
    SpanProcessor,
    SynchronousMultiSpanProcessor,
)
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    SpanExporter,
    SpanExportResult,
)
from opentelemetry.sdk.trace.sampling import Decision, Sampler, SamplingResult
from opentelemetry.trace import NonRecordingSpan, Span, Status
from wrapt import wrap_function_wrapper

from traceroot.constants import (
    DEFAULT_FLUSH_AT,
    DEFAULT_FLUSH_INTERVAL,
    DEFAULT_TIMEOUT,
    SDK_NAME,
    SDK_VERSION,
)
from traceroot.env import (
    TRACEROOT_FLUSH_AT,
    TRACEROOT_FLUSH_INTERVAL,
    TRACEROOT_TIMEOUT,
)
from traceroot.span_attributes import SpanAttributes

logger = logging.getLogger(__name__)

_PATH_MAP_MAX: int = 1024
_PathMap = OrderedDict[str, list[str]]
Redact = Callable[[dict[str, Any]], dict[str, Any]]
_REDACTION_FAILED = "[redaction failed]"
# traceroot keys that carry user content, so redact sees them; other traceroot.* keys are held back.
_REDACTABLE_KEYS = frozenset(
    {
        SpanAttributes.SPAN_INPUT,
        SpanAttributes.SPAN_OUTPUT,
        SpanAttributes.SPAN_METADATA,
        SpanAttributes.TRACE_METADATA,
        SpanAttributes.LLM_PROMPT,
        SpanAttributes.LLM_FINISH_REASON,
        SpanAttributes.LLM_MODEL_PARAMETERS,
        SpanAttributes.EVAL_ERROR,
        SpanAttributes.EVAL_SCORE_COMMENT,
        SpanAttributes.EVAL_SCORE_VALUE,
    }
)
# Held back from redact: mirrors the user, session, model, token, cost, span-kind and error-type keys
# traceroot ingest reads.
_HELD_BACK_KEYS = frozenset(
    {
        "user.id",
        "session.user_id",
        "session.id",
        "gen_ai.system",
        "gen_ai.request.model",
        "llm.model_name",
        "decision.model_name",
        "embedding.model_name",
        "ai.model.id",
        SpanAttributes.LLM_COST_TOTAL,
        "openinference.span.kind",
        "gen_ai.operation.name",
        "ai.operationId",
        "operation.name",
        "exception.type",
    }
)
_HELD_BACK_PREFIXES = (
    "traceroot.",
    "llm.token_count.",
    "gen_ai.usage.",
    "decision.token_count.",
    "ai.usage.",
)
# Dropped, not marked, when redact fails: ingest expects a JSON object there.
_METADATA_KEYS = frozenset({SpanAttributes.SPAN_METADATA, SpanAttributes.TRACE_METADATA})
_STATUS_KEY = "otel.status_description"


def _blanked(theirs: dict[str, Any], ours: dict[str, Any]) -> dict[str, Any]:
    # Keep numbers and booleans, mark everything else, drop metadata.
    failed = {
        k: v if isinstance(v, int | float) else _REDACTION_FAILED
        for k, v in theirs.items()
        if k not in _METADATA_KEYS
    }
    return {**failed, **ours}


def redact_attributes(redact: Redact, attrs: Mapping[str, Any] | None) -> dict[str, Any]:
    """Run ``redact`` over ``attrs``, holding back the keys traceroot depends on.

    Held-back keys are not passed in and are merged back unchanged. If ``redact`` raises (or
    returns a non-dict), it fails closed: every value except numbers and booleans is withheld,
    and metadata is dropped.
    """
    attrs = dict(attrs or {})
    ours = {
        k: v
        for k, v in attrs.items()
        if (k in _HELD_BACK_KEYS or k.startswith(_HELD_BACK_PREFIXES)) and k not in _REDACTABLE_KEYS
    }
    theirs = {k: v for k, v in attrs.items() if k not in ours}
    try:
        return {**redact(theirs), **ours}
    except Exception as exc:
        # Type name only: the message may quote the value being redacted.
        logger.warning("traceroot: redact raised %s", type(exc).__name__)
        return _blanked(theirs, ours)


# --- Local-eval gate: OTel's own tracing-suppression flag, enforced at span CREATION -------------
# A local=True eval run must not let the spans it originates leave the process, even when the app
# already called initialize() and has a live exporting provider. _suppress_global_auto_init only
# stops a *lazy* provider coming up; it cannot stop an already-initialized one -- this is the
# other half.
#
# The marker is OpenTelemetry's own tracing-suppression context flag -- the exact mechanism the TS
# SDK uses (context.with(suppressTracing(...))) and the one the instrumentation ecosystem already
# honours. Setting it buys two things:
#   1. every OpenInference instrumentor short-circuits in its own tracer and returns INVALID_SPAN,
#      so an instrumented LLM/tool span is never even built (no attribute work at all); and
#   2. on a provider traceroot owns, LocalEvalSampler below returns DROP for anything else, so a raw
#      tracer.start_span() -- which no instrumentor mediates -- is non-recording too.
#
# Step 2 exists only because OTel-Python's SDK does not consult the flag in Tracer.start_span the
# way OTel-JS does (its _is_enabled() checks the per-scope tracer configurator and nothing else), so
# the sampler is the shim that teaches the Python SDK to honour the same flag. On a host provider
# traceroot merely joins, the sampler is left alone: wrapping it would change what the host's own
# exporters see, and only for tracers created after initialize(). There TracerootSpanProcessor
# drops local-run spans itself, so the boundary is the same either way -- a span born inside a local
# run never reaches traceroot. A joined host still exports every span; local-run spans are left
# untouched, others also carry traceroot's traceroot.* attributes.
#
# The flag is read through opentelemetry-instrumentation's public is_instrumentation_enabled(), so no
# private OTel constant sits in the guarantee path, and both the current and legacy key spellings are
# covered. It reads the AMBIENT context, which is what we want: the engine sets the flag ambiently for
# the run, so a caller passing an explicit parent Context (as the engine does for its per-case roots)
# cannot step around the gate. Same ambient read OpenInference's own tracer does.
#
# Alongside the flag, the run sets traceroot's own local-run marker. The flag is what instrumentors
# honour; the marker is what the sampler and the processor below honour. They differ only inside an
# eval usage scope (allow_local_capture), where the flag is lifted so the integrations build the LLM
# spans the usage collector counts, on a provider that exports nothing, while the marker keeps
# every traceroot exporter dropping them.
_LOCAL_EVAL_RUN_KEY = create_key("traceroot-local-eval-run")
# Set inside a local run's usage scope, where only the capture provider records.
_LOCAL_CAPTURE_KEY = create_key("traceroot-local-capture")


@contextmanager
def mark_local_eval_run() -> Iterator[None]:
    """Suppress tracing for the current context for the duration of a ``local=True`` eval run.

    Sets OTel's tracing suppression flag through OpenInference's ``suppress_tracing`` -- the Python
    counterpart of the TS SDK's ``suppressTracing(context.active())`` -- plus traceroot's local-run
    marker. Context-scoped, so it follows asyncio tasks and any worker whose context is copied in,
    and a concurrent *reported* run in its own context is untouched.
    """
    token = attach(set_value(_LOCAL_EVAL_RUN_KEY, True))
    try:
        with suppress_tracing():
            yield
    finally:
        detach(token)


def in_local_eval_run() -> bool:
    """True when the current context belongs to a local eval run (or tracing is suppressed)."""
    return not is_instrumentation_enabled() or bool(get_value(_LOCAL_EVAL_RUN_KEY))


@contextmanager
def allow_local_capture() -> Iterator[None]:
    """Lift the tracing suppression flag inside a local eval run, for the capture provider alone.

    Only for an eval usage scope. Instrumentors build their spans again, but for the block only the
    provider given to :func:`build_local_spans_only_on` records: a span started on any other
    OpenTelemetry SDK provider's tracer is non-recording, and every SDK log record and synchronous
    metric measurement (counter, up-down counter, histogram, gauge) is dropped. That holds for a
    provider the app makes inside the block too. The capture provider's spans, in the block or
    not, reach traceroot's own span processors alone (see :class:`CaptureSpanProcessors`). The
    local-run marker stays set, so the sampler and processor below still drop any span bound for a
    traceroot exporter. OpenTelemetry's older spelling of the flag stays set, so the instrumentors
    that read it through ``is_instrumentation_enabled``, such as HTTP and database clients', build
    nothing, as without capture.

    Outside a local run it lifts the flag and changes nothing else.
    """
    context = get_current()
    if get_value(_LOCAL_EVAL_RUN_KEY):
        _guard_the_sdk()
        context = set_value("suppress_instrumentation", True, context)
        context = set_value(_LOCAL_CAPTURE_KEY, True, context)
    token = attach(set_value(_SUPPRESS_INSTRUMENTATION_KEY, False, context))
    try:
        yield
    finally:
        detach(token)


# The span processor of the provider a local run counts LLM usage on. A tracer holds its provider's
# span processor, not the provider, so that is what tells one provider's tracers from another's.
_capture_processor: Any = None
_guards_lock = threading.Lock()
_guarded = False


def build_local_spans_only_on(provider: Any) -> None:
    """Make ``provider`` the one whose tracers record spans in a local run's usage scopes (see
    :func:`allow_local_capture`)."""
    global _capture_processor
    _capture_processor = provider._active_span_processor


def _guard_the_sdk() -> None:
    """Patch the SDK's tracer, logger and synchronous instruments, once, so that a local run's usage
    scope records nothing but the capture provider's spans."""
    global _guarded
    if _guarded:
        return
    with _guards_lock:
        if _guarded:
            return
        from opentelemetry.sdk import metrics
        from opentelemetry.sdk.trace import Tracer

        wrap_function_wrapper(Tracer, "start_span", _start_span)
        wrap_function_wrapper(sdk_logs().Logger, "emit", _dropped)
        for instrument, method in (
            (metrics.Counter, "add"),
            (metrics.UpDownCounter, "add"),
            (metrics.Histogram, "record"),
            (metrics._Gauge, "set"),
        ):
            wrap_function_wrapper(instrument, method, _dropped)
        _guarded = True


def sdk_logs() -> Any:
    """OpenTelemetry's SDK logs module: ``opentelemetry.sdk.logs`` from 1.46, ``_logs`` before."""
    try:
        from opentelemetry.sdk import logs
    except ImportError:
        from opentelemetry.sdk import _logs as logs
    return logs


def _start_span(wrapped: Callable[..., Any], instance: Any, args: Any, kwargs: Any) -> Any:
    """In a local run's usage scope, a tracer of any provider but the capture one returns a
    non-recording span with the context of the span it would have had as parent, so the spans
    started beneath it keep their place."""
    if not get_value(_LOCAL_CAPTURE_KEY) or instance.span_processor is _capture_processor:
        return wrapped(*args, **kwargs)
    return NonRecordingSpan(_parent(*args, **kwargs).get_span_context())


def _parent(name: str, context: Any = None, *args: Any, **kwargs: Any) -> Span:
    return otel_trace.get_current_span(context)


def _dropped(wrapped: Callable[..., Any], instance: Any, args: Any, kwargs: Any) -> Any:
    """In a local run's usage scope, drop the log record or the measurement."""
    if get_value(_LOCAL_CAPTURE_KEY):
        return None
    return wrapped(*args, **kwargs)


# True while traceroot adds its own span processors to a capture provider.
_adding_traceroot_processors: ContextVar[bool] = ContextVar(
    "traceroot_adding_span_processors", default=False
)


@contextmanager
def traceroot_processors() -> Iterator[None]:
    """Mark the span processors added to a capture provider in this block as traceroot's own (see
    :class:`CaptureSpanProcessors`)."""
    token = _adding_traceroot_processors.set(True)
    try:
        yield
    finally:
        _adding_traceroot_processors.reset(token)


class CaptureSpanProcessors(SynchronousMultiSpanProcessor):
    """The span processors of the provider an evaluation runner counts LLM usage on.

    That provider exists only in a process where the runner armed usage capture, and only for the
    usage collector, so every one of its spans reaches only the processors added inside
    :func:`traceroot_processors`: the collector, and those traceroot's integrations add to reshape
    spans for it. Any other processor added to it gets no span at all, only ``force_flush`` and
    ``shutdown``. A library that adds its exporter to the global provider on first use does that,
    and in a local run the global provider is this one.
    """

    def __init__(self) -> None:
        super().__init__()
        self._traceroot_lock = threading.Lock()
        self._traceroot: tuple[SpanProcessor, ...] = ()

    def add_span_processor(self, span_processor: SpanProcessor) -> None:
        if _adding_traceroot_processors.get():
            with self._traceroot_lock:
                self._traceroot += (span_processor,)
        super().add_span_processor(span_processor)

    def on_start(self, span: Any, parent_context: Any = None) -> None:
        for processor in self._traceroot:
            processor.on_start(span, parent_context=parent_context)

    def _on_ending(self, span: Any) -> None:
        for processor in self._traceroot:
            processor._on_ending(span)

    def on_end(self, span: ReadableSpan) -> None:
        for processor in self._traceroot:
            processor.on_end(span)


# Anthropic's SDK (>=1.14.0) starts a span of its own for each API call, on the global tracer
# provider. An integration above the client (e.g. LangChain's ChatAnthropic) records the same call,
# and traceroot would price both. Nothing in either span links them, and equal token counts do not
# prove they are one call, so the integration says so while the call runs, with mark_recorded_by.
# Platform clients add a suffix to the scope, e.g. "com.anthropic.sdk.python.bedrock".
_ANTHROPIC_SCOPE = "com.anthropic.sdk.python"
_recording_span: ContextVar[Span | None] = ContextVar("traceroot_recording_span", default=None)


@contextmanager
def mark_recorded_by(span: Span | None) -> Iterator[None]:
    """Keep Anthropic's native spans started in the block out of traceroot's export.

    ``span`` records the call.

    Keep the block to the code that makes the call: it must not span a ``yield`` to the application,
    whose own API calls are not the recorded one. ``None`` marks nothing. Other processors on the
    provider still get the native span.
    """
    token = _recording_span.set(span)
    try:
        yield
    finally:
        _recording_span.reset(token)


def is_duplicate_native_span(span: ReadableSpan) -> bool:
    recording = _recording_span.get()
    # A call whose integration span is not recorded keeps its native span: it is the only record.
    if recording is None or not recording.is_recording():
        return False
    scope = span.instrumentation_scope
    return scope is not None and (
        scope.name == _ANTHROPIC_SCOPE or scope.name.startswith(f"{_ANTHROPIC_SCOPE}.")
    )


class LocalEvalSampler(Sampler):
    """Makes OTel-Python honour the tracing-suppression flag that OTel-JS honours natively.

    Delegates to the provider's real sampler unless tracing is suppressed for this context or it
    belongs to a local eval run, in which case the span is DROPped and OTel returns a
    NonRecordingSpan.
    """

    def __init__(self, inner: Sampler):
        self._inner = inner

    def should_sample(
        self,
        parent_context=None,
        trace_id=0,
        name="",
        kind=None,
        attributes=None,
        links=None,
        trace_state=None,
    ) -> SamplingResult:
        if in_local_eval_run():
            return SamplingResult(Decision.DROP, None, trace_state)
        return self._inner.should_sample(
            parent_context, trace_id, name, kind, attributes, links, trace_state
        )

    def get_description(self) -> str:
        return f"LocalEvalSampler({self._inner.get_description()})"


class _RedactingSpanExporter(SpanExporter):
    """Wraps an exporter to redact each span immediately before it's sent.

    BatchSpanProcessor.on_end only enqueues a span; the wrapped exporter's export()
    runs later, on the batch worker thread, after span.end() -- and therefore every
    processor's on_end, in registration order -- has already finished. Redacting here
    instead of in on_end lets redact see attributes any later-registered processor
    adds, not just the ones set before TracerootSpanProcessor's own on_end ran.
    """

    def __init__(self, inner: SpanExporter, redact_span: Callable[[ReadableSpan], ReadableSpan]):
        self._inner = inner
        self._redact_span = redact_span

    def export(self, spans) -> SpanExportResult:
        return self._inner.export([self._redact_span(span) for span in spans])

    def shutdown(self) -> None:
        self._inner.shutdown()

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return self._inner.force_flush(timeout_millis)


class TracerootSpanProcessor(BatchSpanProcessor):
    """OpenTelemetry span processor that exports spans to traceroot API.

    This processor extends OpenTelemetry's BatchSpanProcessor with
    traceroot-specific
    configuration and defaults. It uses the standard OTLPSpanExporter to send
    OTLP-formatted trace data (protobuf) to the traceroot backend.

    The API layer handles protobuf → JSON conversion before storing to S3.

    Features:
    - Configurable batch size and flush interval via constructor or env vars
    - Automatic batching and periodic flushing
    - Graceful shutdown with final flush
    - OTLP HTTP-based span export with gzip compression
    """

    def __init__(
        self,
        *,
        api_key: str,
        host_url: str,
        flush_at: int | None = None,
        flush_interval: float | None = None,
        timeout: float | None = None,
        git_repo: str | None = None,
        git_ref: str | None = None,
        redact: Redact | None = None,
    ):
        """Initialize the span processor.

        Args:
            api_key: traceroot API key for authentication.
            host_url: traceroot API host URL.
            flush_at: Max batch size before flush. Falls back to
                TRACEROOT_FLUSH_AT
                env var, then DEFAULT_FLUSH_AT.
            flush_interval: Seconds between automatic flushes. Falls back to
                TRACEROOT_FLUSH_INTERVAL env var, then DEFAULT_FLUSH_INTERVAL.
            timeout: HTTP request timeout in seconds. Falls back to
                TRACEROOT_TIMEOUT env var, then DEFAULT_TIMEOUT.
            git_repo: Repository in "owner/repo" format. When provided, stamped
                as ``traceroot.git.repo`` on every recording span.
            git_ref: Git reference (commit SHA, tag, branch). When provided,
                stamped as ``traceroot.git.ref`` on every recording span.
            redact: Rewrites each finished span's attributes before export, so
                personal data never reaches traceroot (other exporters still see
                the original span). Also runs on event attributes and the status
                message. traceroot's own bookkeeping keys are not passed in;
                recorded input, output, metadata and prompt are. Eval results
                are redacted too; datasets and scorer definitions are not. A
                raising function fails closed: every value except numbers and
                booleans is withheld, and recorded metadata is dropped.
        """
        # Resolve flush_at with env var fallback
        if flush_at is None:
            env_flush_at = os.environ.get(TRACEROOT_FLUSH_AT)
            flush_at = int(env_flush_at) if env_flush_at else DEFAULT_FLUSH_AT

        # Resolve flush_interval with env var fallback
        if flush_interval is None:
            env_flush_interval = os.environ.get(TRACEROOT_FLUSH_INTERVAL)
            flush_interval = (
                float(env_flush_interval) if env_flush_interval else DEFAULT_FLUSH_INTERVAL
            )

        # Resolve timeout with env var fallback
        if timeout is None:
            env_timeout = os.environ.get(TRACEROOT_TIMEOUT)
            timeout = float(env_timeout) if env_timeout else DEFAULT_TIMEOUT

        # Build endpoint URL
        endpoint = f"{host_url.rstrip('/')}/api/v1/public/traces"

        # Create the standard OTLP exporter (protobuf format)
        exporter = OTLPSpanExporter(
            endpoint=endpoint,
            headers={
                "Authorization": f"Bearer {api_key}",
                "x-traceroot-sdk-name": SDK_NAME,
                "x-traceroot-sdk-version": SDK_VERSION,
            },
            timeout=int(timeout),
            compression=Compression.Gzip,
        )
        self._redact = redact
        # Wrapped unconditionally, even when redact is None here: an @observe call can
        # auto-create the client before initialize(redact=...) runs, which then sets
        # self._redact on this already-constructed processor directly (see
        # traceroot/__init__.py) rather than rebuilding it. _redacted() below passes a
        # span through unchanged while self._redact is None, so that retrofit still
        # takes effect on the next export.
        #
        # Redacting here instead of in on_end also means every processor on the host's
        # TracerProvider -- including ones an integration adds after this one, and
        # anyone's own processor added after initialize() -- has already run by the
        # time redact sees the span. on_end runs synchronously in processor-
        # registration order within the same span.end() call, so redacting there
        # would only see attributes set by processors registered before this one.
        exporter = _RedactingSpanExporter(exporter, self._redacted)

        # Initialize parent BatchSpanProcessor
        super().__init__(
            span_exporter=exporter,
            max_export_batch_size=flush_at,
            schedule_delay_millis=int(flush_interval * 1000),
        )

        self._flush_at = flush_at
        self._flush_interval = flush_interval
        self._git_repo = git_repo
        self._git_ref = git_ref
        self._paths_lock = threading.RLock()
        # Bounded OrderedDict: evicts oldest entry when capacity is exceeded,
        # eliminating the on_end race where a parent was removed before a
        # concurrent sibling's on_start could look it up.
        self._ids_path_by_span_id: _PathMap = OrderedDict()
        self._name_path_by_span_id: _PathMap = OrderedDict()
        # OTel can't remove a processor from a provider, so on a joined host provider this one
        # stays registered after shutdown() and goes inert (best-effort: a callback already in
        # flight may still stamp attributes).
        self._shut_down = False
        # Recording spans started inside a local=True eval run (joined host provider, whose sampler
        # is left alone): drop them at on_end so they never reach traceroot. Also holds the native
        # spans of a model call an integration records (see mark_recorded_by).
        self._local_eval_span_ids: OrderedDict[int, None] = OrderedDict()

    def on_start(self, span, parent_context=None):
        if self._shut_down:
            return
        if in_local_eval_run() or is_duplicate_native_span(span):
            with self._paths_lock:
                self._local_eval_span_ids[span.context.span_id] = None
            return
        if span.is_recording():
            span.set_attribute("traceroot.sdk.name", SDK_NAME)
            span.set_attribute("traceroot.sdk.version", SDK_VERSION)
            if self._git_repo:
                span.set_attribute("traceroot.git.repo", self._git_repo)
            if self._git_ref:
                span.set_attribute("traceroot.git.ref", self._git_ref)

            try:
                # span.parent is the SpanContext of the parent (set by the SDK at
                # creation time from the active context). It is always correct even
                # when the parent is a remote/NonRecordingSpan with no attributes.
                parent_ctx = getattr(span, "parent", None)
                parent_id_hex = (
                    format(parent_ctx.span_id, "016x")
                    if parent_ctx and parent_ctx.is_valid
                    else None
                )

                with self._paths_lock:
                    # Prefer the in-process map: OpenInference creates LangGraph node
                    # spans with a remote/NonRecordingSpan parent that carries no
                    # attributes, so reading parent_span.attributes would give None
                    # and break the ancestry chain.
                    parent_ids_path: list | None = (
                        self._ids_path_by_span_id.get(parent_id_hex) if parent_id_hex else None
                    )
                    parent_path: list | None = (
                        self._name_path_by_span_id.get(parent_id_hex) if parent_id_hex else None
                    )

                    # Fall back to reading from the active parent span's attributes.
                    if parent_ids_path is None or parent_path is None:
                        if parent_context is not None:
                            parent_span = otel_trace.get_current_span(parent_context)
                        else:
                            parent_span = otel_trace.get_current_span()

                        attrs = getattr(parent_span, "attributes", None)
                        if attrs is not None:
                            raw_path = attrs.get("traceroot.span.path")
                            if raw_path is not None:
                                parent_path = list(raw_path)
                            raw_ids = attrs.get("traceroot.span.ids_path")
                            if raw_ids is not None:
                                parent_ids_path = list(raw_ids)

                    span_name = getattr(span, "name", "") or ""

                    # path: [root_name, ..., current_name]
                    span_path = (
                        (parent_path + [span_name]) if parent_path is not None else [span_name]
                    )

                    # ids_path: [root_id, ..., direct_parent_id]
                    if parent_id_hex:
                        span_ids_path = (
                            parent_ids_path + [parent_id_hex]
                            if parent_ids_path is not None
                            else [parent_id_hex]
                        )
                    else:
                        span_ids_path = []

                    # Store in map so descendant spans can inherit via lookup.
                    # Evict the oldest entry if we're at capacity.
                    span_id_hex = format(span.context.span_id, "016x")
                    if len(self._ids_path_by_span_id) >= _PATH_MAP_MAX:
                        self._ids_path_by_span_id.popitem(last=False)
                        self._name_path_by_span_id.popitem(last=False)
                    self._ids_path_by_span_id[span_id_hex] = span_ids_path
                    self._name_path_by_span_id[span_id_hex] = span_path

                span.set_attribute("traceroot.span.path", span_path)
                span.set_attribute("traceroot.span.ids_path", span_ids_path)

            except Exception as exc:
                logger.debug("TracerootSpanProcessor: failed to set path attributes: %s", exc)

        super().on_start(span, parent_context)

    def on_end(self, span):
        if self._shut_down:
            return
        with self._paths_lock:
            if self._local_eval_span_ids and span.context.span_id in self._local_eval_span_ids:
                del self._local_eval_span_ids[span.context.span_id]
                return
            span_id_hex = format(span.context.span_id, "016x")
            self._ids_path_by_span_id.pop(span_id_hex, None)
            self._name_path_by_span_id.pop(span_id_hex, None)
        # Redaction (if configured) happens later, in _RedactingSpanExporter.export --
        # not here. See the comment in __init__ for why.
        super().on_end(span)

    def _redacted(self, span) -> ReadableSpan:
        # self._redact can still be None here: the exporter wraps unconditionally (see
        # __init__), to support redact being set onto an already-constructed processor
        # after the fact. Nothing to do yet in that case.
        if self._redact is None:
            return span
        # Only traceroot's exporter gets this copy; other processors see the original span.
        # Attributes are a plain dict here, so dropped-attribute counts read 0 on the copy.
        # The status message rides along with the attributes and is popped back out.
        status = span.status
        attrs = dict(span.attributes or {})
        if status.description:
            attrs[_STATUS_KEY] = status.description
        attrs = redact_attributes(self._redact, attrs)
        description = attrs.pop(_STATUS_KEY, None)
        if status.description:
            status = Status(
                status.status_code, description if isinstance(description, str) else None
            )
        return ReadableSpan(
            name=span.name,
            context=span.context,
            parent=span.parent,
            resource=span.resource,
            attributes={**attrs, "traceroot.redacted": True},
            events=[
                Event(e.name, redact_attributes(self._redact, e.attributes), e.timestamp)
                for e in span.events
            ],
            links=span.links,
            kind=span.kind,
            status=status,
            start_time=span.start_time,
            end_time=span.end_time,
            instrumentation_scope=span.instrumentation_scope,
        )

    def shutdown(self):
        self._shut_down = True
        super().shutdown()

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        # Still registered on a joined host provider after shutdown(): a False here would stop the
        # provider from flushing the processors registered after this one.
        if self._shut_down:
            return True
        return super().force_flush(timeout_millis)

    @property
    def flush_at(self) -> int:
        """Get the configured batch size."""
        return self._flush_at

    @property
    def flush_interval(self) -> float:
        """Get the configured flush interval in seconds."""
        return self._flush_interval
