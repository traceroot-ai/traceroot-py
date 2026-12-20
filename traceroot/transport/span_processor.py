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

from openinference.instrumentation import get_attributes_from_context, suppress_tracing
from opentelemetry import trace as otel_trace
from opentelemetry.context import Context
from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
    Compression,
    OTLPSpanExporter,
)
from opentelemetry.instrumentation.utils import is_instrumentation_enabled
from opentelemetry.sdk.trace import Event, ReadableSpan
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.sdk.trace.sampling import Decision, Sampler, SamplingResult
from opentelemetry.trace import Span, Status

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


def mark_local_eval_run():
    """Suppress tracing for the current context for the duration of a ``local=True`` eval run.

    Returns OpenInference's ``suppress_tracing`` context manager, which sets OTel's tracing
    suppression flag -- the Python counterpart of the TS SDK's ``suppressTracing(context.active())``.
    Context-scoped, so it follows asyncio tasks and any worker whose context is copied in, and a
    concurrent *reported* run in its own context is untouched.
    """
    return suppress_tracing()


# A model client's own spans: Anthropic's SDK (>=1.14.0) starts one for each API call, on the global
# tracer provider, and so do the OPENAI, GROQ, ANTHROPIC, GOOGLE_GENAI, MISTRAL and BEDROCK
# integrations. An integration above the client (e.g. LangChain's ChatAnthropic, ChatOpenAI or
# ChatGroq, or Google ADK's model classes) records the same call, and traceroot would price both.
# Nothing in either span links them, and equal token counts do not prove they are one call, so the
# integration says so while the call runs, with mark_recorded_by, naming the client scopes the call
# goes through.
# Platform clients add a suffix to the scope, e.g. "com.anthropic.sdk.python.bedrock".
_ANTHROPIC_SCOPE = "com.anthropic.sdk.python"
_OPENAI_SCOPE = "openinference.instrumentation.openai"
_GOOGLE_GENAI_SCOPE = "openinference.instrumentation.google_genai"
_CLIENT_SCOPES = frozenset((_OPENAI_SCOPE, "openinference.instrumentation.groq", _ANTHROPIC_SCOPE))
ANTHROPIC_CLIENT_SCOPES = frozenset((_ANTHROPIC_SCOPE, "openinference.instrumentation.anthropic"))
OPENAI_CLIENT_SCOPES = frozenset((_OPENAI_SCOPE,))
GROQ_CLIENT_SCOPES = frozenset(("openinference.instrumentation.groq",))
_BEDROCK_SCOPE = "openinference.instrumentation.bedrock"
BEDROCK_CLIENT_SCOPES = frozenset((_BEDROCK_SCOPE,))
# Mistral's SDK also traces its calls by itself when MISTRAL_SDK_TELEMETRY (or telemetry=) asks it to.
MISTRAL_CLIENT_SCOPES = frozenset(
    ("openinference.instrumentation.mistralai", "mistralai_sdk_tracer")
)
GOOGLE_GENAI_CLIENT_SCOPES = frozenset((_GOOGLE_GENAI_SCOPE,))
# Model calls only, for clients whose other spans are other requests: Gemini's context cache
# creation, or Bedrock's knowledge-base retrieval, guardrails and agents. Gemini's Interactions API
# spans are left too: their usage may not be on the framework's span.
_MODEL_CALL_NAMES = {
    _GOOGLE_GENAI_SCOPE: frozenset(
        f"{prefix}GenerateContent{suffix}" for prefix in ("", "Async") for suffix in ("", "Stream")
    ),
    _BEDROCK_SCOPE: frozenset(
        f"bedrock.{call}"
        for call in (
            "converse",
            "converse_stream",
            "invoke_model",
            "invoke_model_with_response_stream",
        )
    ),
}
# A provider SDK that traces its own calls does so inside OpenInference's span of the same call when
# both are on. Only that span, under that parent, is the same request; any other span there (a tool
# a Gemini call runs by itself, calling OpenAI) is a call of its own.
_SDK_SPAN_UNDER = {
    "openinference.instrumentation.mistralai": "mistralai_sdk_tracer",
    "openinference.instrumentation.anthropic": _ANTHROPIC_SCOPE,
}
_ALL_CLIENT_SCOPES = (
    _CLIENT_SCOPES
    | ANTHROPIC_CLIENT_SCOPES
    | GOOGLE_GENAI_CLIENT_SCOPES
    | MISTRAL_CLIENT_SCOPES
    | BEDROCK_CLIENT_SCOPES
)
# Frameworks whose model call span is current while the model runs, so the client span of the same
# call starts as its direct child, and only it does: tools run outside it. Each entry says how to
# tell that span from the framework's other spans when the client span starts.
#
# The OpenAI Agents SDK (generation and response spans) and Agno (OpenAIChat.invoke and the other
# model classes) mark their LLM spans before the call.
#
# Pydantic AI's own span is converted to an OpenInference LLM span only when it ends. It opens with
# gen_ai.operation.name "chat" before the request hooks run, and gets gen_ai.request.model only once
# they are done, just before the request: a client call made by a hook is the hook's own.
#
# LlamaIndex sets the span kind when the span ends too. Its spans are named "<class>.<method>". Only
# its OpenAI classes are matched: they always report the response's usage, while a custom LLM that
# calls the client itself may not, and its client span is then the only record of the tokens.
# openinference-instrumentation-llama-index makes its spans current from 4.7.0 (the floor).
_LLAMA_INDEX_MODEL_METHODS = frozenset(
    f"{prefix}{method}"
    for prefix in ("", "a", "stream_", "astream_")
    for method in ("chat", "complete")
)
_LLAMA_INDEX_OPENAI_CLASSES = frozenset(("OpenAI", "AzureOpenAI", "OpenAILike"))
_PYDANTIC_AI_SCOPE = "pydantic-ai"
_TRACE_CONTEXT_KEYS = {
    "user.id": SpanAttributes.TRACE_USER_ID,
    "session.id": SpanAttributes.TRACE_SESSION_ID,
}


def _is_llm_kind(parent: Any) -> bool:
    return (getattr(parent, "attributes", None) or {}).get("openinference.span.kind") == "LLM"


def _is_pydantic_ai_chat(parent: Any) -> bool:
    attributes = getattr(parent, "attributes", None) or {}
    return (
        attributes.get("gen_ai.operation.name") == "chat" and "gen_ai.request.model" in attributes
    )


def _is_llama_index_model_method(parent: Any) -> bool:
    cls, _, method = getattr(parent, "name", "").rpartition(".")
    return cls in _LLAMA_INDEX_OPENAI_CLASSES and method in _LLAMA_INDEX_MODEL_METHODS


_FRAMEWORK_MODEL_CALL: dict[str, Callable[[Any], bool]] = {
    "openinference.instrumentation.openai_agents": _is_llm_kind,
    "openinference.instrumentation.agno": _is_llm_kind,
    _PYDANTIC_AI_SCOPE: _is_pydantic_ai_chat,
    "openinference.instrumentation.llama_index": _is_llama_index_model_method,
}
_recording_span: ContextVar[tuple[Span, frozenset[str]] | None] = ContextVar(
    "traceroot_recording_span", default=None
)


@contextmanager
def mark_recorded_by(
    span: Span | None, client_scopes: frozenset[str] = _CLIENT_SCOPES
) -> Iterator[None]:
    """Keep model client spans started in the block out of traceroot's export.

    ``span`` records the call, and ``client_scopes`` are the instrumentation scopes of the clients it
    goes through: other clients' spans in the block (a callback's own call) are kept.

    Keep the block to the code that makes the call: it must not span a ``yield`` to the application,
    whose own API calls are not the recorded one. ``None`` marks nothing. Other processors on the
    provider still get the native span.
    """
    token = _recording_span.set(None if span is None else (span, client_scopes))
    try:
        yield
    finally:
        _recording_span.reset(token)


def _is_duplicate_native_span(span: ReadableSpan, parent_context: Context | None = None) -> bool:
    # A non-recording span has no scope.
    scope = getattr(span, "instrumentation_scope", None)
    if scope is None:
        return False
    # Anthropic's SDK traces every call by itself, so a framework's Claude call is stored twice with
    # only the framework's integration on.
    if _is_client_span(span, scope.name, _ALL_CLIENT_SCOPES) and _is_in_framework_model_call(
        span, parent_context
    ):
        return True
    recording = _recording_span.get()
    if recording is None:
        return False
    recorded_by, client_scopes = recording
    # A call whose integration span is not recorded keeps its native span: it is the only record.
    if not recorded_by.is_recording():
        return False
    return _is_client_span(span, scope.name, client_scopes)


def _is_client_span(span: ReadableSpan, scope_name: str, client_scopes: frozenset[str]) -> bool:
    if scope_name.startswith(f"{_ANTHROPIC_SCOPE}."):
        scope_name = _ANTHROPIC_SCOPE
    if scope_name not in client_scopes:
        return False
    names = _MODEL_CALL_NAMES.get(scope_name)
    return names is None or span.name in names


def _is_in_framework_model_call(span: ReadableSpan, parent_context: Context | None) -> bool:
    parent = otel_trace.get_current_span(parent_context)
    parent_scope = getattr(parent, "instrumentation_scope", None)
    is_model_call = _FRAMEWORK_MODEL_CALL.get(parent_scope.name) if parent_scope else None
    if is_model_call is None:
        return False
    # A recorded parent only: an unrecorded one leaves the client span as the only record.
    if not parent.is_recording() or span.parent is None:
        return False
    return parent.get_span_context().span_id == span.parent.span_id and is_model_call(parent)


class LocalEvalSampler(Sampler):
    """Makes OTel-Python honour the tracing-suppression flag that OTel-JS honours natively.

    Delegates to the provider's real sampler unless tracing is suppressed for this context, in
    which case the span is DROPped and OTel returns a NonRecordingSpan.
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
        if not is_instrumentation_enabled():
            return SamplingResult(Decision.DROP, None, trace_state)
        return self._inner.should_sample(
            parent_context, trace_id, name, kind, attributes, links, trace_state
        )

    def get_description(self) -> str:
        return f"LocalEvalSampler({self._inner.get_description()})"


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
        self._redact = redact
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
        # The value is the scope of a dropped client span, for its provider SDK's span beneath it.
        self._local_eval_span_ids: OrderedDict[int, str | None] = OrderedDict()

    def _is_under_dropped_client_span(self, span: ReadableSpan) -> bool:
        # A provider SDK's own span inside OpenInference's span of the same call, which was left out
        # here: Mistral's SDK traces a call by itself (MISTRAL_SDK_TELEMETRY) inside it.
        scope = getattr(span, "instrumentation_scope", None)
        if scope is None or span.parent is None:
            return False
        with self._paths_lock:
            parent_scope = self._local_eval_span_ids.get(span.parent.span_id)
        name = _ANTHROPIC_SCOPE if scope.name.startswith(f"{_ANTHROPIC_SCOPE}.") else scope.name
        return parent_scope is not None and _SDK_SPAN_UNDER.get(parent_scope) == name

    def on_start(self, span, parent_context=None):
        if self._shut_down:
            return
        if (
            not is_instrumentation_enabled()
            or _is_duplicate_native_span(span, parent_context)
            or self._is_under_dropped_client_span(span)
        ):
            scope = getattr(span, "instrumentation_scope", None)
            with self._paths_lock:
                self._local_eval_span_ids[span.context.span_id] = scope.name if scope else None
            return
        if span.is_recording():
            span.set_attribute("traceroot.sdk.name", SDK_NAME)
            span.set_attribute("traceroot.sdk.version", SDK_VERSION)
            scope = getattr(span, "instrumentation_scope", None)
            if scope is not None and scope.name == _PYDANTIC_AI_SCOPE:
                # Pydantic AI's own spans do not read using_attributes. A model call's client span,
                # which does, is left out of the export, so its user and session go here instead,
                # under traceroot's keys: OpenInference's converter overwrites session.id on these
                # spans with Pydantic AI's conversation id when they end.
                for key, value in get_attributes_from_context():
                    span.set_attribute(_TRACE_CONTEXT_KEYS.get(key, key), value)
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
        super().on_end(self._redacted(span) if self._redact else span)

    def _redacted(self, span) -> ReadableSpan:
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
