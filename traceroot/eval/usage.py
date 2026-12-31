"""LLM usage per evaluation case, read from the LLM spans the SDK's own instrumentation creates.

The engine opens a scope around the task call and around each scorer call. ``UsageCollector`` (a
span processor) hands every span started in that scope to the case, which sums its LLM calls into
its ``task`` and ``scorers`` buckets once it completes. Usage is never inferred from what a task
returns.

Capture is opt-in per process: the evaluation runner arms it around a suite (``armed()``). An armed
client adds the collector to its provider, and a client that does not export (a local run) builds a
provider whose only job is to feed the collector, used from the run's start (``start_capture()``).
``capture_active()`` says whether a run can see its LLM calls at all; when it can't, every usage
field is ``None`` ("not captured"), never zeros, since 0 would read as "made no LLM calls".
"""

from __future__ import annotations

import contextlib
import contextvars
import gc
import json
import math
import threading
import weakref
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping
from functools import partial
from typing import Any

from opentelemetry import context as otel_context
from opentelemetry import trace
from opentelemetry.sdk.trace import SpanProcessor
from wrapt import wrap_function_wrapper

from traceroot.span_attributes import SpanAttributes
from traceroot.transport.span_processor import (
    HeldSpans,
    allow_local_capture,
    held_spans,
    is_duplicate_native_span,
    sdk_logs,
    traceroot_processors,
)

# Attribute names, first valid one wins per field (never summed across conventions). They are the
# ones TraceRoot reads, in its order, less the ``ai.usage.*`` names only the Vercel AI SDK (a
# TypeScript library) writes. ``llm.token_count.total`` is read here only: TraceRoot stores input
# plus output as a call's total. TraceRoot's ``cache_write_1h`` names aren't read, on purpose: they
# split the price within cache writes and add no tokens.
_INPUT_KEYS = (
    "llm.token_count.prompt",
    "gen_ai.usage.input_tokens",
    "gen_ai.usage.prompt_tokens",
    "decision.token_count.input",
)
_OUTPUT_KEYS = (
    "llm.token_count.completion",
    "gen_ai.usage.output_tokens",
    "gen_ai.usage.completion_tokens",
    "decision.token_count.output",
)
_TOTAL_KEYS = ("llm.token_count.total",)
_CACHE_READ_KEYS = (
    "llm.token_count.prompt_details.cache_read",
    "gen_ai.usage.cache_read.input_tokens",
    "gen_ai.usage.cache_read_input_tokens",
    "gen_ai.usage.input_cached_tokens",
    "gen_ai.usage.details.cache_read_tokens",
    "gen_ai.usage.cache_read_tokens",
    "gen_ai.usage.details.cache_read_input_tokens",
)
_CACHE_WRITE_KEYS = (
    "llm.token_count.prompt_details.cache_write",
    "llm.token_count.prompt_details.cache_creation",
    "gen_ai.usage.cache_write.input_tokens",
    "gen_ai.usage.cache_creation.input_tokens",
    "gen_ai.usage.cache_creation_input_tokens",
    "gen_ai.usage.cache_write_input_tokens",
    "gen_ai.usage.details.cache_write_tokens",
    "gen_ai.usage.details.cache_creation_input_tokens",
)
_REASONING_KEYS = (
    "llm.token_count.completion_details.reasoning",
    "gen_ai.usage.reasoning.output_tokens",
    "gen_ai.usage.reasoning_tokens",
    "gen_ai.usage.output_details.reasoning_tokens",
    "gen_ai.usage.details.reasoning_tokens",
)
_COST_KEY = "llm.cost.total"

_TOKEN_FIELDS = (
    "input_tokens",
    "output_tokens",
    "total_tokens",
    "cache_read_tokens",
    "cache_write_tokens",
    "reasoning_tokens",
)
# The counts ``update_current_span(usage=...)`` takes. It has no total.
_MANUAL_FIELDS = tuple(field for field in _TOKEN_FIELDS if field != "total_tokens")
# Each token sum and the cost carry the number of calls they cover, so a sum over fewer calls than
# llm_calls reads as a lower bound instead of a complete figure.
_COVERAGE = {field: f"llm_calls_with_{field}" for field in (*_TOKEN_FIELDS, "cost")}
_COUNT_FIELDS = ("llm_calls", *_COVERAGE.values())

TASK = "task"
SCORER = "scorer"
_BUCKET_OF_ROLE = {TASK: "task", SCORER: "scorers"}


# =============================================================================
# Reading one call and summing buckets
# =============================================================================
def _token(value: Any) -> int | None:
    """A token count, or None when the value is not a finite non-negative number. A float is
    rounded half up, the same as JavaScript's Math.round for non-negative values."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value >= 0 else None
    if isinstance(value, float) and math.isfinite(value) and value >= 0:
        return math.floor(value + 0.5)
    return None


def _cost(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    try:
        amount = float(value)
    except OverflowError:
        return None
    return amount if math.isfinite(amount) and amount >= 0 else None


def _first_token(attrs: Mapping[str, Any], keys: tuple[str, ...]) -> int | None:
    for key in keys:
        value = _token(attrs.get(key))
        if value is not None:
            return value
    return None


def _manual_usage(attrs: Mapping[str, Any]) -> dict[str, int]:
    """The counts given to ``update_current_span(usage=...)``, which are stored as JSON. Empty
    unless they have an input or an output."""
    try:
        usage = json.loads(attrs.get(SpanAttributes.LLM_USAGE) or "{}")
    except (TypeError, ValueError, RecursionError):
        return {}
    if not isinstance(usage, dict):
        return {}
    counts = {field: _token(usage.get(field)) for field in _MANUAL_FIELDS}
    reported = {field: count for field, count in counts.items() if count is not None}
    return reported if reported.keys() & {"input_tokens", "output_tokens"} else {}


def read_call(attrs: Mapping[str, Any]) -> dict[str, Any]:
    """The usage one LLM span reports: each token field and the cost, None where absent. The total
    is the reported one, else input + output when both are reported; a missing count is never
    filled with 0. An embedding has no output, so its output is 0 once it reports its input.

    The counts given to ``update_current_span(usage=...)`` are read last, for a span with neither
    an input nor an output count among its attributes. A span for an agent or one of its steps
    repeats the usage of the calls beneath it, so it reads as having reported nothing."""
    if str(attrs.get("gen_ai.operation.name")).lower() in ("invoke_agent", "agent_step"):
        attrs = {}
    call: dict[str, Any] = {
        "input_tokens": _first_token(attrs, _INPUT_KEYS),
        "output_tokens": _first_token(attrs, _OUTPUT_KEYS),
        "total_tokens": _first_token(attrs, _TOTAL_KEYS),
        "cache_read_tokens": _first_token(attrs, _CACHE_READ_KEYS),
        "cache_write_tokens": _first_token(attrs, _CACHE_WRITE_KEYS),
        "reasoning_tokens": _first_token(attrs, _REASONING_KEYS),
        "cost": _cost(attrs.get(_COST_KEY)),
    }
    if call["input_tokens"] is None and call["output_tokens"] is None:
        call.update(_manual_usage(attrs))
    if call["output_tokens"] is None and call["input_tokens"] is not None and _is_embedding(attrs):
        call["output_tokens"] = 0
    if call["total_tokens"] is None and None not in (call["input_tokens"], call["output_tokens"]):
        call["total_tokens"] = call["input_tokens"] + call["output_tokens"]
    return call


def _has_usage(call: Mapping[str, Any]) -> bool:
    """Whether a call reported input, output or total tokens (a 0 is not a report)."""
    return any(call[field] for field in ("input_tokens", "output_tokens", "total_tokens"))


def _price(call: Mapping[str, Any]) -> float | None:
    """The call's cost if it is a real price, else None. A cost of 0 on a call that reported no
    usage is missing telemetry, not a free call; a 0 on one that reported usage is a real price.
    TraceRoot reads a span's cost the same way when it derives a run's usage."""
    cost = call["cost"]
    if cost is None or (not cost and not _has_usage(call)):
        return None
    return cost


def empty_bucket() -> dict[str, Any]:
    """A bucket for a role that made no instrumented LLM call. Each sum is followed by the number
    of calls that reported it: 0 exactly when the sum is None, never above ``llm_calls``."""
    return {
        "llm_calls": 0,
        "input_tokens": None,
        "llm_calls_with_input_tokens": 0,
        "output_tokens": None,
        "llm_calls_with_output_tokens": 0,
        "total_tokens": None,
        "llm_calls_with_total_tokens": 0,
        "cache_read_tokens": None,
        "llm_calls_with_cache_read_tokens": 0,
        "cache_write_tokens": None,
        "llm_calls_with_cache_write_tokens": 0,
        "reasoning_tokens": None,
        "llm_calls_with_reasoning_tokens": 0,
        "cost": None,
        "llm_calls_with_cost": 0,
        "currency": None,
    }


def _plus(a: Any, b: Any) -> Any:
    """Sum of two optional amounts: None only when both are None."""
    if a is None:
        return b
    if b is None:
        return a
    return a + b


def _add_call(bucket: dict[str, Any], call: Mapping[str, Any]) -> None:
    bucket["llm_calls"] += 1
    for field, coverage in _COVERAGE.items():
        if call[field] is not None:
            bucket[field] = _plus(bucket[field], call[field])
            bucket[coverage] += 1
    bucket["currency"] = "USD" if bucket["cost"] is not None else None


def bucket_of(calls: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """The bucket for a sequence of calls (each as returned by ``read_call``)."""
    bucket = empty_bucket()
    for call in calls:
        _add_call(bucket, call)
    return bucket


def merge_buckets(a: Mapping[str, Any], b: Mapping[str, Any]) -> dict[str, Any]:
    """Two buckets added together: sums and the counts of calls they cover."""
    merged = empty_bucket()
    for field in _COUNT_FIELDS:
        merged[field] = a[field] + b[field]
    for field in _COVERAGE:
        merged[field] = _plus(a[field], b[field])
    merged["currency"] = "USD" if merged["cost"] is not None else None
    return merged


def sum_usage(case_usages: Iterable[Mapping[str, Any] | None]) -> dict[str, Any]:
    """A run's usage: each role's buckets summed over its cases (cases without usage skipped)."""
    task, scorers = empty_bucket(), empty_bucket()
    for usage in case_usages:
        if usage is None:
            continue
        task = merge_buckets(task, usage["task"])
        scorers = merge_buckets(scorers, usage["scorers"])
    return {"task": task, "scorers": scorers}


# =============================================================================
# Per-case scope
# =============================================================================
def _counted(call: Mapping[str, Any], wrapper: Mapping[str, Any] | None) -> dict[str, Any]:
    """What a counted call adds, given ``wrapper``, the reading of the LLM span that wraps it alone
    (if any). What the call reported itself stands. It takes the wrapper's tokens, all together,
    when it reported no usage and the wrapper did, and the wrapper's price when it has none."""
    lent = wrapper is not None and not _has_usage(call) and _has_usage(wrapper)
    cost = _price(call)
    if cost is None and wrapper is not None:
        cost = _price(wrapper)
    return {**(wrapper if lent else call), "cost": cost}


class CaseUsage:
    """Records the spans one case starts, from its creation until ``take()``, which closes the case
    and sums its LLM calls, split by role.

    Each model call counts once, embeddings and decisions included. A model-call span wraps a call
    only when that call is reached without passing a TOOL or AGENT span. A span that wraps a call is
    not a call of its own: two instrumentors on one call count once, and a step around several calls
    counts as those calls. A call beneath a tool or an agent is another call, made while the span
    above it stayed open (Google ADK runs its tools and sub-agents that way), so that span is a call
    of its own if it reported usage or a price, and isn't counted if it reported neither. AGENT,
    CHAIN and TOOL spans never count, whatever token totals they carry.

    A counted call keeps the usage it reported. One that reported no tokens, or no price, takes them
    from its sole wrapper: its nearest LLM ancestor in the same role, provided that ancestor wraps
    this call and no other. A wrapper around several calls has a total for all of them, so it lends
    nothing. TraceRoot derives a run's usage from the same spans by this rule, and the TypeScript
    SDK counts the same way.

    A span still running when the case is taken is not counted, as a call or as a wrapper.
    """

    def __init__(self, case_id: str, *, local: bool = False) -> None:
        self.case_id = case_id
        self.local = local
        self._lock = threading.Lock()
        self._closed = False
        # Every span started in this case, with its role and, when its parent started in the same
        # role, that parent: the ancestry the rules above walk, through non-LLM spans too.
        self._roles: dict[int, str] = {}
        self._parents: dict[int, int | None] = {}
        self._open: set[int] = set()
        # What each ended LLM span reported, and the ended tool and agent spans.
        self._calls: dict[int, dict[str, Any]] = {}
        self._nested_work: set[int] = set()

    def started(self, span_id: int, parent_id: int | None, role: str) -> bool:
        """Record a span started under ``role``. False once the case has been taken."""
        with self._lock:
            if self._closed:
                return False
            same_role = parent_id is not None and self._roles.get(parent_id) == role
            self._parents[span_id] = parent_id if same_role else None
            self._roles[span_id] = role
            self._open.add(span_id)
            return True

    def ended(self, span_id: int, attrs: Mapping[str, Any]) -> None:
        with self._lock:
            self._open.discard(span_id)
            if self._closed:
                return
            kind = _span_kind(attrs)
            if kind == "LLM":
                self._calls[span_id] = read_call(attrs)
            elif kind in ("TOOL", "AGENT"):
                self._nested_work.add(span_id)

    def take(self) -> dict[str, Any]:
        with self._lock:
            self._closed = True
            still_open, self._open = self._open, set()
        collector().forget(still_open)
        # Nothing is recorded any more, so the rest needs no lock.
        # A span is recorded after its parent, so this order takes it before its parent.
        # ``calls_under`` is how many calls each span wraps, so a call only takes figures from an
        # ancestor whose figures are that call's alone. ``above_a_call`` also has the spans whose
        # calls are all beneath a tool or an agent.
        counted: set[int] = set()
        calls_under: Counter[int] = Counter()
        above_a_call: set[int] = set()
        for i in reversed(self._parents):
            call, parent = self._calls.get(i), self._parents[i]
            if (
                call is not None
                and not calls_under[i]
                and (i not in above_a_call or _has_usage(call) or _price(call) is not None)
            ):
                counted.add(i)
            if parent is None:
                continue
            if i in counted:
                calls_under[parent] += 1
            elif i not in self._nested_work:
                calls_under[parent] += calls_under[i]
            if i in counted or i in above_a_call:
                above_a_call.add(parent)
        calls: dict[str, list[dict[str, Any]]] = {"task": [], "scorers": []}
        for i, call in self._calls.items():
            if i in counted:
                usage = _counted(call, self._sole_wrapper(i, calls_under))
                calls[_BUCKET_OF_ROLE[self._roles[i]]].append(usage)
        return {bucket: bucket_of(of_role) for bucket, of_role in calls.items()}

    def _sole_wrapper(self, span_id: int, calls_under: Mapping[int, int]) -> dict[str, Any] | None:
        """What the counted call's nearest LLM ancestor reported when it wraps this call alone, else
        None. The walk stops at the first ancestor above another counted call too, and at a tool or
        an agent. The nearest LLM ancestor decides: nothing above it is this call's alone."""
        ancestor = self._parents[span_id]
        while ancestor is not None and calls_under[ancestor] == 1:
            if ancestor in self._calls:
                return self._calls[ancestor]
            if ancestor in self._nested_work:
                return None
            ancestor = self._parents[ancestor]
        return None


_SCOPE: contextvars.ContextVar[tuple[CaseUsage, str] | None] = contextvars.ContextVar(
    "traceroot_eval_usage_scope", default=None
)
# The same scope in the OpenTelemetry context, for a thread that carries over only that context
# (OpenTelemetry's threading instrumentor, or a hand-written context.attach()).
_SCOPE_KEY = otel_context.create_key("traceroot-eval-usage-scope")


@contextlib.contextmanager
def scope(case: CaseUsage | None, role: str) -> Iterator[None]:
    """Attribute the LLM spans started in this block (and in tasks or threads that copy its
    context) to ``case`` under ``role`` ("task" or "scorer"). A no-op when ``case`` is None. The
    scope is in the OpenTelemetry context too, so a thread that carries over only that context, such
    as one under OpenTelemetry's threading instrumentor, attributes its spans the same way.

    In a local run the block also lets instrumentation build spans again, on the capture provider
    alone: the run suppresses tracing, so without this the integrations would never create the LLM
    spans counted here. Nothing started in the block reaches another provider or a traceroot
    exporter (see ``allow_local_capture``).
    """
    if case is None:
        yield
        return
    token = _SCOPE.set((case, role))
    otel_token = otel_context.attach(otel_context.set_value(_SCOPE_KEY, (case, role)))
    try:
        if case.local:
            with allow_local_capture():
                yield
        else:
            yield
    finally:
        otel_context.detach(otel_token)
        _SCOPE.reset(token)


# =============================================================================
# Span processor
# =============================================================================
# The kinds TraceRoot tells apart here: a model call, work of its own, and any other span. It stores
# an embedding as an LLM call, and a decision is a model call too.
_TYPE_KINDS = {
    "LLM": "LLM",
    "DECISION": "LLM",
    "TOOL": "TOOL",
    "AGENT": "AGENT",
    **dict.fromkeys(("SPAN", "EVALUATION", "TASK", "SCORER"), "SPAN"),
}
_OPENINFERENCE_KINDS = {
    "LLM": "LLM",
    "EMBEDDING": "LLM",
    "DECISION": "LLM",
    "TOOL": "TOOL",
    "AGENT": "AGENT",
    "CHAIN": "SPAN",
}
_OPERATION_KINDS = {
    "chat": "LLM",
    "text_completion": "LLM",
    "embeddings": "LLM",
    "execute_tool": "TOOL",
    "invoke_agent": "AGENT",
}
_MODEL_KEYS = ("gen_ai.system", "gen_ai.request.model", "llm.model_name", "traceroot.llm.model")
_TOOL_KEYS = ("gen_ai.tool.call.arguments", "gen_ai.tool.call.result")


def _span_kind(attrs: Mapping[str, Any]) -> str:
    """The span's kind, read from the attributes TraceRoot reads it from, in the same order."""
    kind = (
        _TYPE_KINDS.get(str(attrs.get("traceroot.span.type")).upper())
        or _OPENINFERENCE_KINDS.get(str(attrs.get("openinference.span.kind")).upper())
        # An MCP tool call, on either side of the connection.
        or ("TOOL" if str(attrs.get("mcp.method.name")).lower() == "tools/call" else None)
        or _OPERATION_KINDS.get(str(attrs.get("gen_ai.operation.name")).lower())
    )
    if kind is None and any(attrs.get(key) for key in _MODEL_KEYS):
        kind = "LLM"
    if kind is None and any(attrs.get(key) is not None for key in _TOOL_KEYS):
        kind = "TOOL"
    return kind or "SPAN"


def _is_embedding(attrs: Mapping[str, Any]) -> bool:
    return (
        str(attrs.get("openinference.span.kind")).upper() == "EMBEDDING"
        or str(attrs.get("gen_ai.operation.name")).lower() == "embeddings"
    )


class UsageCollector(SpanProcessor):
    """Hands every span started inside a usage scope to that scope's case, which decides what counts
    (see ``CaseUsage``). Exports nothing."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cases: dict[int, tuple[CaseUsage, HeldSpans | None]] = {}

    def on_start(self, span: Any, parent_context: Any = None) -> None:
        current = _SCOPE.get() or otel_context.get_value(_SCOPE_KEY, parent_context)
        if current is None:
            return
        # A client's own span for a call an integration records is left out of TraceRoot too, unless
        # it is held and then exported.
        is_duplicate = is_duplicate_native_span(span)
        held = held_spans() if is_duplicate else None
        if is_duplicate and held is None:
            return
        case, role = current
        span_id = span.context.span_id
        parent = getattr(span, "parent", None)
        parent_id = parent.span_id if parent is not None and parent.is_valid else None
        if case.started(span_id, parent_id, role):
            if held is not None:
                held.start()
            with self._lock:
                self._cases[span_id] = (case, held)

    def on_end(self, span: Any) -> None:
        with self._lock:
            case, held = self._cases.pop(span.context.span_id, (None, None))
        if case is None:
            return
        ended = partial(case.ended, span.context.span_id, span.attributes or {})
        if held is not None:
            held.add(span, ended)
        else:
            ended()

    def forget(self, span_ids: Iterable[int]) -> None:
        """Drop the spans a taken case no longer waits for."""
        with self._lock:
            for span_id in span_ids:
                self._cases.pop(span_id, None)

    def shutdown(self) -> None:
        return None

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return True


# =============================================================================
# Arming and attaching
# =============================================================================
_armed_depth = 0
_collector: UsageCollector | None = None
_collector_lock = threading.Lock()
_attached: weakref.WeakSet[Any] = weakref.WeakSet()


def collector() -> UsageCollector:
    """The process-wide collector (one per process, shared by every provider it is added to)."""
    global _collector
    with _collector_lock:
        if _collector is None:
            _collector = UsageCollector()
        return _collector


def is_armed() -> bool:
    return _armed_depth > 0


def attach(provider: Any) -> None:
    """Add the collector to ``provider`` once. It is added after the processors already there,
    so it reads a span after any processor that rewrites spans into OpenInference attributes."""
    with _collector_lock:
        if provider in _attached:
            return
        _attached.add(provider)
    with traceroot_processors():
        provider.add_span_processor(collector())


# =============================================================================
# The process's OpenTelemetry pipelines
# =============================================================================
# Every OpenTelemetry SDK tracer, logger and meter provider in the process, subclasses included:
# those already made when capture is first armed, found by one scan of the objects the garbage
# collector tracks, and each one made after, recorded by the SDK class's constructor. A provider
# shut down from then on is recorded by the SDK class's ``shutdown``; of those shut down before, only
# a meter provider says so. One no longer referenced anywhere drops out once it is collected. One
# with nowhere to send what it records (no span or log record processor, no metric reader) is
# left out when providers are counted: given one later, in a usage scope it still records nothing.
_providers_lock = threading.RLock()
_providers: weakref.WeakSet[Any] = weakref.WeakSet()
_shut_down: weakref.WeakSet[Any] = weakref.WeakSet()
_hooked = False
_scanned = False


def _provider_classes() -> tuple[type, ...]:
    from opentelemetry.sdk.metrics import MeterProvider
    from opentelemetry.sdk.trace import TracerProvider

    return TracerProvider, sdk_logs().LoggerProvider, MeterProvider


def _track_providers() -> None:
    global _hooked, _scanned
    with _providers_lock:
        if not _hooked:
            for cls in _provider_classes():
                wrap_function_wrapper(cls, "__init__", _made)
                wrap_function_wrapper(cls, "shutdown", _stopped)
            _hooked = True
        if not _scanned:
            kinds = _subclasses(_provider_classes())
            _providers.update(obj for obj in gc.get_objects() if type(obj) in kinds)
            _scanned = True


def _made(wrapped: Any, instance: Any, args: Any, kwargs: Any) -> None:
    wrapped(*args, **kwargs)
    with _providers_lock:
        _providers.add(instance)


def _stopped(wrapped: Any, instance: Any, args: Any, kwargs: Any) -> Any:
    try:
        return wrapped(*args, **kwargs)
    finally:
        with _providers_lock:
            _shut_down.add(instance)


def _subclasses(classes: Iterable[type]) -> set[type]:
    found: set[type] = set()
    pending = list(classes)
    while pending:
        cls = pending.pop()
        if cls not in found:
            found.add(cls)
            pending.extend(cls.__subclasses__())
    return found


def _other_providers(provider: Any) -> list[Any]:
    """The process's OpenTelemetry SDK providers other than ``provider`` that can export, less those
    known to be shut down (see above)."""
    from opentelemetry.sdk.metrics import MeterProvider

    _track_providers()
    with _providers_lock:
        others = [p for p in _providers if p is not provider and p not in _shut_down]
    return [
        p
        for p in others
        if _can_export(p) and not (isinstance(p, MeterProvider) and p._shutdown is True)
    ]


def _can_export(provider: Any) -> bool:
    """Whether ``provider`` has a span or log record processor, or a metric reader. A provider whose
    internals aren't the SDK's known ones counts as one that can."""
    from opentelemetry.sdk.metrics import MeterProvider
    from opentelemetry.sdk.trace import TracerProvider

    if isinstance(provider, MeterProvider):
        consumer = getattr(provider, "_measurement_consumer", None)
        return bool(getattr(consumer, "_reader_storages", True))
    if isinstance(provider, TracerProvider):
        processors = getattr(provider, "_active_span_processor", None)
        return getattr(processors, "_span_processors", None) != ()
    processors = getattr(provider, "_multi_log_record_processor", None)
    return getattr(processors, "_log_record_processors", None) != ()


@contextlib.contextmanager
def armed() -> Iterator[None]:
    """Capture usage for the evaluations run in this block. A client initialized inside it adds
    the collector to its provider; one already running gets it now."""
    global _armed_depth
    _track_providers()
    _armed_depth += 1
    try:
        import traceroot
        from traceroot.instrumentation.registry import record_providers

        record_providers()
        client = getattr(traceroot, "_client", None)
        provider = getattr(client, "_provider", None)
        if provider is not None:
            attach(provider)
        yield
    finally:
        _armed_depth -= 1


def start_capture(local: bool) -> bool:
    """Called as a run starts, once the evaluation and the app have set up what they need. Returns
    ``capture_active``.

    A local run's capture starts only when no other OpenTelemetry SDK provider that can export is in
    the process (see ``capture_active``). Otherwise the capture provider isn't made the global one
    either, and the run is left as without usage capture.
    """
    import traceroot

    client = getattr(traceroot, "_client", None)
    if (
        local
        and is_armed()
        and client is not None
        and not _other_providers(getattr(client, "_provider", None))
    ):
        client.start_usage_capture()
    return capture_active(local)


def capture_active(local: bool) -> bool:
    """Whether a run can see its LLM calls: capture is armed, the client instrumented at least one
    integration, the collector is on that client's provider, the spans of every library it was
    asked to instrument reach a provider the collector is on, and OpenTelemetry isn't switched off
    (``OTEL_SDK_DISABLED``).

    A local run suppresses tracing, which stops the integrations from building spans. The
    suppression is lifted inside a usage scope only when the client exports nothing (it built a
    provider just for the collector), that provider is the global one, and no other OpenTelemetry
    SDK tracer, logger or meter provider that can export is in the process (``_other_providers``:
    one counts until it is shut down, and a tracer or logger provider shut down before capture was
    first armed still counts). Otherwise lifting it would let the app's own instrumentors send its
    pipeline the run's spans, log records and measurements; the run stays suppressed instead, as
    without capture, and its usage is reported as not captured.
    """
    if not is_armed():
        return False
    import traceroot
    from traceroot.instrumentation.registry import spans_reach

    client = getattr(traceroot, "_client", None)
    if client is None or not getattr(client, "_instrumented", None):
        return False
    provider = getattr(client, "_provider", None)
    if provider is None or provider not in _attached:
        return False
    if isinstance(provider.get_tracer(__name__), trace.NoOpTracer):
        return False
    if not all(spans_reach(integration, _attached) for integration in client._instrumented):
        return False
    if local:
        return (
            bool(getattr(client, "_capture_only", False))
            and trace.get_tracer_provider() is provider
            and not _other_providers(provider)
        )
    return True
