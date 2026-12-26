"""Core evaluation runner.

Runs a task over every case, scores each result, isolates failures, aggregates,
and emits a trace-native span tree (evaluation-item -> task -> scorer). Sync and
async tasks/scorers are unified; concurrency is bounded; results are returned in
input order; the executed cases are snapshotted for an immutable run record.

This module is the internal engine (``_run`` / ``_run_async``); the public API is
``Evaluation`` and ``evaluate`` / ``evaluate_async`` in ``evaluation.py``.
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import dataclasses
import inspect
import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from opentelemetry.context import Context
from opentelemetry.trace import Status, StatusCode

from traceroot.constants import SpanKind
from traceroot.eval import usage as _usage
from traceroot.eval.canonical import CanonicalizationError
from traceroot.eval.ids import new_run_id
from traceroot.eval.results import (
    EvalItemResult,
    EvalRunResult,
    RunDatasetRef,
    UploadState,
    aggregate_scores,
)
from traceroot.eval.scorers import scorer_name
from traceroot.eval.tracer import eval_tracer as _eval_tracer  # span-export tracer (own module)
from traceroot.eval.transport import (
    EvalCompletionError,
    EvalTransport,
    FakeTransport,
    RunHandle,
    _takes_parameter,
)
from traceroot.eval.types import (
    Dataset,
    DatasetSnapshot,
    DeferredScore,
    EvalCase,
    Score,
    ScorerContext,
    _content_revision,
)
from traceroot.span_attributes import SpanAttributes
from traceroot.utils import serialize_value, set_span_attribute

_INLINE_DATASET = "<inline>"

# local=True already answers "where does this run report", so a sink alongside it is a
# contradiction rather than a precedence question -- say so instead of silently picking one.
_LOCAL_AND_TRANSPORT = (
    "pass local=True OR transport= (report_to=), not both — local=True already means "
    "'do not report'."
)

_CASE_FIELDS = {f.name for f in dataclasses.fields(EvalCase)}


class _CaseTimeoutError(Exception):
    """A per-case deadline expiry. A distinct type so the scorer loop can tell a budget overrun
    (which errors the whole case) apart from an ordinary per-scorer failure (which is isolated),
    and so a task/scorer raising ``TimeoutError`` itself is never mistaken for one."""


def _fmt_error(exc: BaseException) -> str:
    # A deadline expiry reads as a TimeoutError (same wording as the TS engine), not as the
    # internal marker class.
    if isinstance(exc, _CaseTimeoutError):
        return f"TimeoutError: {exc}"
    return f"{type(exc).__name__}: {exc}"


def _coerce_case(item: Any) -> EvalCase:
    """Coerce a list item into an EvalCase. Dicts must contain 'input' and only
    known EvalCase fields; anything else is a configuration error."""
    if isinstance(item, EvalCase):
        return item
    if isinstance(item, dict):
        if "input" not in item:
            raise ValueError("dataset dict item is missing required 'input' key")
        unknown = set(item) - _CASE_FIELDS
        if unknown:
            raise ValueError(f"dataset dict item has unknown key(s): {sorted(unknown)}")
        return EvalCase(**item)
    raise TypeError(f"cannot coerce {type(item).__name__} into an EvalCase")


def _normalize_data(data: Dataset | Sequence[EvalCase | dict]) -> list[EvalCase]:
    raw = list(data) if isinstance(data, Dataset) else [_coerce_case(it) for it in data]
    cases: list[EvalCase] = []
    for i, case in enumerate(raw):
        if case.id is None:
            case = dataclasses.replace(case, id=f"case-{i}")
        cases.append(case)
    return cases


def _normalize_score_like(raw: Any, default_name: str) -> list[Score]:
    """Normalize a scorer's return value into a list of Score."""
    if raw is None:
        return []
    if isinstance(raw, DeferredScore):
        # A deferred/human score is pending, never a numeric zero.
        return [
            Score(name=raw.name, value="pending", comment=raw.reason, metadata={"deferred": True})
        ]
    if isinstance(raw, Score):
        return [raw]
    if isinstance(raw, (list, tuple)):
        for s in raw:
            if not isinstance(s, Score):
                raise TypeError(
                    f"scorer returned a sequence containing a non-Score: {type(s).__name__}"
                )
        return list(raw)
    if isinstance(raw, dict):
        if "name" in raw or "value" in raw:
            # Single named Score: {"name", "value", comment?, metadata?}. Presence of EITHER reserved
            # key means the single-Score shape is intended, so both are required (a {"value": ...}
            # without a name stays an error, not a metric named "value").
            if "name" not in raw or "value" not in raw:
                raise ValueError("scorer dict result must contain 'name' and 'value'")
            unknown = set(raw) - {"name", "value", "comment", "metadata"}
            if unknown:
                raise ValueError(f"scorer dict result has unknown key(s): {sorted(unknown)}")
            return [Score(**raw)]
        # Neither 'name' nor 'value' -> a metric->value mapping; one Score per entry, keyed by the
        # metric name. (A metric literally named "name"/"value" must use the single-Score form.)
        scores: list[Score] = []
        for k, v in raw.items():
            if not isinstance(v, (bool, int, float, str)):
                raise TypeError(
                    f"metric-map value for {k!r} must be a scalar (bool/int/float/str), "
                    f"got {type(v).__name__}"
                )
            scores.append(Score(name=str(k), value=v))
        return scores
    # bool is a subclass of int; str is categorical - all valid scalars.
    if isinstance(raw, (bool, int, float, str)):
        return [Score(name=default_name, value=raw)]
    raise TypeError(f"scorer returned an unsupported type: {type(raw).__name__}")


# Process-wide bounded thread pool for sync tasks/scorers, reused across every run. A task
# orphaned by a timeout can't be cancelled (Python threads), so it keeps a slot until it finishes;
# sharing ONE bounded pool means those orphans occupy bounded, shared slots instead of a fresh
# per-run pool leaking threads on every evaluation.
_SYNC_EXECUTOR: ThreadPoolExecutor | None = None


def _sync_executor(max_workers: int) -> ThreadPoolExecutor:
    global _SYNC_EXECUTOR
    if _SYNC_EXECUTOR is None:
        _SYNC_EXECUTOR = ThreadPoolExecutor(
            max_workers=max(max_workers, 8), thread_name_prefix="traceroot-eval-sync"
        )
    return _SYNC_EXECUTOR


async def _await_or_run(
    fn: Callable[..., Any],
    args: tuple,
    kwargs: dict | None = None,
    executor: ThreadPoolExecutor | None = None,
) -> Any:
    """Call fn(*args, **kwargs) whether it is sync or async.

    Coroutine functions — and callable *instances* whose ``__call__`` is async — are awaited on
    the loop. Plain sync callables run in ``executor`` (a bounded per-run thread pool) so that a
    task orphaned by a timeout occupies a bounded slot instead of an unbounded ``to_thread``
    worker, keeping true concurrency within ``max_concurrency``. The current contextvars Context
    is copied into the worker so the OTel span active at the call site still parents any spans the
    sync callable creates.
    """
    kwargs = kwargs or {}
    if inspect.iscoroutinefunction(fn):
        return await fn(*args, **kwargs)
    loop = asyncio.get_running_loop()
    ctx = contextvars.copy_context()
    result = await loop.run_in_executor(executor, lambda: ctx.run(fn, *args, **kwargs))
    # A callable *instance* whose __call__ is async is NOT a coroutine function, so it ran in the
    # thread and returned an un-awaited coroutine; await it on the loop so the coroutine is never
    # surfaced as the task/scorer output.
    if inspect.isawaitable(result):
        result = await result
    return result


# How long a cancelled, overrunning future is given to actually settle before the timeout error
# is raised anyway. Cancellation is delivered on the NEXT loop tick, so a well-behaved future
# settles far inside this, and a cancelled SYNC task settles immediately at its executor await (its
# orphaned thread is abandoned, not waited on). The bound only exists for the adversarial case of a
# coroutine that swallows its own CancelledError and keeps running; keep it SHORT so such a case
# adds at most this to a timed-out case rather than a multi-second stall. (A future that overruns
# it is observed via callback and abandoned, so cleanup still completes — it just isn't awaited.)
_CANCEL_GRACE_S = 1.0


def _observe(fut: Any) -> None:
    """Retrieve a settled future's outcome so asyncio doesn't report it as never-retrieved."""
    if not fut.cancelled():
        fut.exception()


def _abandon(fut: Any) -> None:
    """Drop a still-pending, uncancellable task from the loop's task registry.

    Walking away from the task is not enough to bound the run: it was created on the run's own
    loop, and ``asyncio.run`` cancels and then AWAITS every task still registered on that loop
    before closing it. A task that ignores its cancellation therefore blocks loop shutdown, so
    ``evaluate()`` hangs for as long as the runaway work lasts even though the case already timed
    out. Unregistering it makes ``asyncio.all_tasks()`` -- and so the shutdown gather -- not see
    it; it keeps running normally while the run lasts (its ``_observe`` callback still fires) and
    is simply discarded, unfinished, when the loop closes.
    """
    for name in ("_unregister_task", "_unregister_eager_task"):
        unregister = getattr(asyncio.tasks, name, None)  # private asyncio bookkeeping
        if unregister is not None:
            with contextlib.suppress(Exception):
                unregister(fut)
    # Being pending at loop close is the point here, so don't let asyncio warn "Task was destroyed
    # but it is pending!" about a task we abandoned deliberately.
    with contextlib.suppress(AttributeError):
        fut._log_destroy_pending = False


async def _off_loop(call: Callable[[], Any]) -> Any:
    """Run one BLOCKING transport call off the event loop.

    The reporting transport is synchronous (urllib, 30s timeout). Awaited straight from a per-case
    coroutine it blocks the loop THREAD, so per-case POSTs serialize behind one another, one slow
    backend inflates every other case's wall clock, and the ``asyncio.wait`` that enforces their
    deadlines can't run. Dispatch it to a worker the same way task/scorer code is -- but to the
    loop's default executor rather than the bounded sync pool, so reporting never queues behind an
    orphaned timed-out task that is still holding a slot there.
    """
    loop = asyncio.get_running_loop()
    ctx = contextvars.copy_context()
    return await loop.run_in_executor(None, lambda: ctx.run(call))


# How long a cancelled run waits for the replies to result uploads already sent before it is
# finalized without them. A case still computing is cancelled at once; a case whose result is
# uploading is kept either way, because the upload can't be stopped and TraceRoot may have saved the
# result before replying. The wait only decides whether that upload is confirmed, and lets the run
# close after its results rather than before them. traceroot-cli kills the runner 10s after Ctrl+C:
# the first half lets an ordinary reply arrive, and the second is left for finalizing, including
# closing the run as incomplete (its retries back off 0.5s + 1s), writing the run file and flushing
# spans. The TypeScript SDK's CANCEL_DRAIN_MS is the same bound.
_CANCEL_DRAIN_S = 5.0

# How long after its cancellation a cancelled run is saved by. Closing the run on TraceRoot gets
# what the drain left of it; a close TraceRoot hasn't acknowledged by then is left running and the
# run is saved with close_confirmed=False. traceroot-cli kills the runner 10s after the signal,
# which leaves 2s for writing the run file, flushing spans and exiting. The TypeScript SDK's
# CANCEL_SAVE_MS is the same bound.
_CANCEL_SAVE_S = 8.0

# How long a run cancelled a second time still waits for TraceRoot to acknowledge closing it,
# counted from the second cancellation, whether the close had started by then or not. A second
# Ctrl+C, or a SIGTERM or SIGHUP after one, means "save now": traceroot-cli kills the runner 2 s
# after a second signal, so the run stops waiting for result replies at once, and is saved with
# close_confirmed=False if TraceRoot hasn't answered the close by then. The TypeScript SDK's
# SAVE_NOW_CLOSE_MS is the same bound.
_SAVE_NOW_CLOSE_S = 1.0


def _start_upload(call: Callable[[], Any]) -> asyncio.Future:
    """Run one BLOCKING upload request (a result, or closing the run) on a daemon thread; the
    returned future settles with it.

    Not ``_off_loop``: a cancelled run stops waiting for an upload after ``_CANCEL_DRAIN_S``, and
    for closing the run at ``_CANCEL_SAVE_S``, but ``asyncio.run`` waits for the default executor's
    threads when it closes the loop, and the interpreter waits for any executor's threads at exit.
    A request whose reply is held for the whole 30s timeout would then keep the run from being
    saved, and the runner from exiting, past the point where traceroot-cli kills it. Nothing waits
    for a daemon thread: a request still running at exit ends with the process, already recorded
    as unconfirmed.
    """
    loop = asyncio.get_running_loop()
    future: asyncio.Future = loop.create_future()
    ctx = contextvars.copy_context()

    def settle(value: Any, error: BaseException | None) -> None:
        if future.done():
            return
        if error is None:
            future.set_result(value)
        else:
            future.set_exception(error)

    def upload() -> None:
        value: Any = None
        error: BaseException | None = None
        try:
            value = ctx.run(call)
        except BaseException as exc:
            error = exc
        # The loop is closed if the run was saved without waiting for this upload.
        with contextlib.suppress(RuntimeError):
            loop.call_soon_threadsafe(settle, value, error)

    threading.Thread(target=upload, name="traceroot-eval-upload", daemon=True).start()
    return future


async def _close_cancelled_run(
    transport: EvalTransport, close: Callable[..., Any], deadline: float
) -> Any:
    """Close a cancelled run on TraceRoot, waiting for its answer until ``deadline`` (a
    ``time.monotonic()`` mark) and no longer.

    A transport whose ``finish_run`` takes a ``timeout``, as PlatformTransport's does, is given the
    time left, so it neither waits on a reply nor retries past it. The run's own wait ends at the
    same moment either way, for a transport that can't bound itself (see ``_close_outcome``).
    """
    bound = (
        {"timeout": max(0.0, deadline - time.monotonic())}
        if _takes_parameter(transport.finish_run, "timeout")
        else {}
    )
    return await _close_outcome(_start_upload(lambda: close(**bound)), deadline)


async def _close_outcome(closing: asyncio.Future, deadline: float) -> Any:
    """What a close started with ``_start_upload`` returns, waiting for it until ``deadline`` (a
    ``time.monotonic()`` mark) and no longer.

    Returns ``UploadState(close_confirmed=False)`` when TraceRoot hasn't answered by then. The close
    runs on a daemon thread, so one left waiting holds up neither saving the run nor the process
    exit; when it ends, only its outcome is retrieved. A close that fails raises, as on any run.

    The run was cancelled before this wait began, so a cancellation during it is a second one:
    the wait then ends ``_SAVE_NOW_CLOSE_S`` later at most, and the close's outcome is returned as
    usual. One more cancellation ends it at once.
    """
    try:
        try:
            await asyncio.wait({closing}, timeout=max(0.0, deadline - time.monotonic()))
        except asyncio.CancelledError:
            deadline = min(deadline, time.monotonic() + _SAVE_NOW_CLOSE_S)
            await asyncio.wait({closing}, timeout=max(0.0, deadline - time.monotonic()))
    finally:
        left_running = not closing.done()
        if left_running:
            closing.add_done_callback(_observe)
    if left_running:
        return UploadState(close_confirmed=False)
    return closing.result()


async def _bounded(coro: Any, deadline: float | None, timeout: float | None) -> Any:
    """Await ``coro`` within the case's SHARED deadline (one budget for task + scorers, so a
    hung judge cannot outlive ``timeout=``). ``deadline`` is an absolute ``time.monotonic()``
    mark; expiry raises ``_CaseTimeoutError``. The awaitable is raced rather than wrapped in
    ``wait_for`` so a TimeoutError the user's own code raises stays their error."""
    if deadline is None:
        return await coro
    fut = asyncio.ensure_future(coro)
    done, _pending = await asyncio.wait({fut}, timeout=max(0.0, deadline - time.monotonic()))
    if not done:
        fut.cancel()  # an uncancellable sync call keeps its bounded pool slot until it returns
        # Cancelling only REQUESTS cancellation; the task settles on a later tick. Raising here
        # without waiting for that leaves a live task nobody observes -- "Task exception was never
        # retrieved" on every timed-out case, and worse noise when the coroutine turns its own
        # cancellation into a different error. Wait for it to settle (it does so immediately in
        # the ordinary case) and read its outcome.
        settled, unsettled = await asyncio.wait({fut}, timeout=_CANCEL_GRACE_S)
        for f in settled:
            _observe(f)
        for f in unsettled:  # ignoring its cancellation: observe it whenever it does finish
            f.add_done_callback(_observe)
            _abandon(f)  # ... and never let it hold the run's loop open past this timeout
        raise _CaseTimeoutError(f"case exceeded {timeout}s")
    return fut.result()


_PLAIN_FIELDS = ("input", "output", "expected", "metadata")


def _scorer_target(scorer: Any) -> Any:
    if inspect.isfunction(scorer) or inspect.ismethod(scorer) or inspect.isbuiltin(scorer):
        return scorer
    return scorer.__call__ if callable(scorer) else scorer


def _scorer_call_plan(scorer: Any) -> tuple[str, tuple[str, ...]]:
    """Decide how to invoke a scorer, by PARAMETER NAME (never by bare arity, so a closure default
    like ``def fn(ctx, _cfg=X)`` is not mistaken for a two-arg plain scorer):

      - a parameter named ``input`` or ``output`` -> PLAIN form; called by keyword with the declared
        subset of (input, output, expected, metadata);
      - otherwise -> the ScorerContext form ``scorer(ctx)`` (any extra parameters keep their defaults).

    Returns ``("plain", fields)`` or ``("ctx", ())``. Raises an actionable error for a signature that
    fits neither (e.g. a plain scorer with an undeclared required parameter, or a ctx scorer that
    requires more than the single context argument). Un-introspectable callables default to ctx."""
    try:
        params = list(inspect.signature(_scorer_target(scorer)).parameters.values())
    except (ValueError, TypeError):
        return ("ctx", ())
    pos = [p for p in params if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
    names = [p.name for p in pos]
    has_kwargs = any(p.kind == p.VAR_KEYWORD for p in params)
    has_varargs = any(p.kind == p.VAR_POSITIONAL for p in params)
    label = scorer_name(scorer)
    if "input" in names or "output" in names:
        unsupported = [p.name for p in pos if p.default is p.empty and p.name not in _PLAIN_FIELDS]
        if unsupported and not has_kwargs:
            raise TypeError(
                f"scorer {label!r} declares unsupported required parameter(s) {unsupported}; a plain "
                f"scorer may take only {list(_PLAIN_FIELDS)} (e.g. "
                f"def scorer(input, output, expected=None, metadata=None))."
            )
        return ("plain", tuple(nm for nm in _PLAIN_FIELDS if nm in names))
    required = [p for p in pos if p.default is p.empty]
    if len(required) > 1 and not has_varargs:
        raise TypeError(
            f"scorer {label!r} has an unsupported signature: {len(required)} required positional "
            f"parameters. Use `def scorer(ctx)` or "
            f"`def scorer(input, output, expected=None, metadata=None)`."
        )
    if not pos and not has_varargs:
        raise TypeError(
            f"scorer {label!r} takes no arguments; a scorer must accept a ScorerContext or "
            f"(input, output, ...)."
        )
    return ("ctx", ())


def _bind_scorer_args(scorer: Any, ctx: ScorerContext) -> tuple[tuple, dict]:
    """(args, kwargs) to invoke a scorer for one case, per its call plan (see _scorer_call_plan)."""
    kind, fields = _scorer_call_plan(scorer)
    if kind == "plain":
        by = {
            "input": ctx.input,
            "output": ctx.output,
            "expected": ctx.expected,
            "metadata": ctx.metadata,
        }
        return ((), {f: by[f] for f in fields})
    return ((ctx,), {})


@dataclasses.dataclass(frozen=True)
class _RunIdentity:
    """Immutable identity stamped on every evaluation trace (see the attribute
    contract note). Built once per run; the same values mark each per-case root."""

    name: str
    dataset_name: str
    dataset_id: str
    dataset_version_id: str | None
    candidate_version: str | None
    environment: str
    run_id: str | None
    local_run_id: str


# Version of the evaluation trace attribute contract emitted on the root span.
_EVAL_ATTR_CONTRACT_VERSION = "1"


def _set_root_attrs(span, identity: _RunIdentity, case: EvalCase) -> None:
    attr = SpanAttributes
    span.set_attribute(attr.SPAN_TYPE, SpanKind.EVALUATION)  # eval-trace marker
    span.set_attribute(attr.EVAL_CONTRACT_VERSION, _EVAL_ATTR_CONTRACT_VERSION)
    span.set_attribute(attr.ENVIRONMENT, identity.environment)
    span.set_attribute(attr.EVAL_ENVIRONMENT, identity.environment)
    span.set_attribute(attr.EVAL_NAME, identity.name)
    span.set_attribute(attr.EVAL_RUN_NAME, identity.name)  # retained alias
    span.set_attribute(attr.EVAL_DATASET_NAME, identity.dataset_name)
    span.set_attribute(attr.EVAL_CASE_ID, case.id)  # type: ignore[arg-type]
    span.set_attribute(attr.EVAL_HAS_EXPECTED, case.expected is not None)
    # set_span_attribute no-ops on None, so optional identity/provenance is only
    # stamped when present (dataset_version_id/candidate_version/run_id, source ids).
    set_span_attribute(span, attr.EVAL_DATASET_ID, identity.dataset_id)
    set_span_attribute(span, attr.EVAL_DATASET_VERSION_ID, identity.dataset_version_id)
    set_span_attribute(span, attr.EVAL_CANDIDATE_VERSION, identity.candidate_version)
    set_span_attribute(span, attr.EVAL_RUN_ID, identity.run_id)
    set_span_attribute(span, attr.EVAL_LOCAL_RUN_ID, identity.local_run_id)
    set_span_attribute(span, attr.EVAL_SOURCE_TRACE_ID, case.source_trace_id)
    set_span_attribute(span, attr.EVAL_SOURCE_SPAN_ID, case.source_span_id)
    set_span_attribute(span, attr.EVAL_SCORE_TARGET_SPAN_ID, case.score_target_span_id)


def _stamp_scorer_version(scores: list[Score], scorer: Any) -> list[Score]:
    """Apply a scorer's EXPLICITLY declared version (a ``version`` attribute on the
    scorer) to produced scores that did not set their own. Absent a declaration the
    version stays None -- V1 never invents a version. A score that already carries an
    explicit version (e.g. returned as ``Score(..., version="2")``) is left untouched.
    """
    from traceroot.eval.scorers import declared_version

    declared = declared_version(scorer)
    if declared is None:
        return scores
    return [
        s if s.version is not None else dataclasses.replace(s, version=declared) for s in scores
    ]


def _scorer_output_repr(scores: list[Score]) -> list[dict[str, Any]]:
    """The scorer span's span.output: each produced score's value + explanation."""
    return [{"name": s.name, "value": s.value, "explanation": s.comment} for s in scores]


def _record_scorer_span(span, scores: list[Score]) -> None:
    """Stamp the produced score(s) onto the scorer span (first score for convenience)."""
    if not scores:
        return
    first = scores[0]
    span.set_attribute(SpanAttributes.EVAL_SCORE_VALUE, first.value)
    if first.comment is not None:
        span.set_attribute(SpanAttributes.EVAL_SCORE_COMMENT, first.comment)


async def _run_case(
    case: EvalCase,
    task: Callable[[Any], Any],
    scorers: Sequence[Callable[[ScorerContext], Any]],
    semaphore: asyncio.Semaphore,
    identity: _RunIdentity,
    transport: EvalTransport,
    run: RunHandle,
    timeout: float | None = None,
    on_case_start: Callable[[EvalCase], None] | None = None,
    on_case_complete: Callable[[EvalItemResult, float], None] | None = None,
    executor: ThreadPoolExecutor | None = None,
    emitted_ownership: dict[str, set[str]] | None = None,
    dropped_results: list[str] | None = None,
    local: bool = False,
    capture_usage: bool = False,
    unconfirmed_results: list[str] | None = None,
    cancelled_at: list[float] | None = None,
) -> EvalItemResult:
    # A local run gets a NON-EXPORTING tracer: swapping the transport alone would still ship the
    # case input/output out of the process on the per-case spans.
    tracer = _eval_tracer(local=local)
    async with semaphore:
        started = time.perf_counter()
        # The LLM calls the task and the scorers make, read from their spans (None: not captured).
        case_usage = _usage.CaseUsage(str(case.id), local=local) if capture_usage else None
        # ONE deadline for the whole case (task + scorers), so a hung scorer cannot outlive it.
        deadline = time.monotonic() + timeout if timeout is not None else None
        output: Any = None
        error: str | None = None
        scores: list[Score] = []
        scorer_errors: dict[str, str] = {}

        if on_case_start is not None:
            on_case_start(case)
        # Pre-register the item (before execution) so a future live UI can show it.
        try:
            await _off_loop(lambda: transport.register_item(run, case))
        except Exception:
            pass  # reporting is best-effort; a transport blip must not drop the case

        # Root span opened INSIDE this per-case coroutine (its own asyncio Task via
        # gather), so concurrent cases never share a current-span and never tangle.
        with tracer.start_as_current_span("evaluation-item", context=Context()) as root:
            _set_root_attrs(root, identity, case)
            # Standard span I/O on the root so the trace viewer renders trace-level and
            # root-span Input/Output (output is set below, once the candidate output/error
            # is known). See offline-eval/contract-notes/eval-span-io.md.
            set_span_attribute(root, SpanAttributes.SPAN_INPUT, serialize_value(case.input))
            sc = root.get_span_context()
            # A reported run exports its per-case spans, so the result carries the platform
            # trace id for the item->trace link.
            trace_id = format(sc.trace_id, "032x") if sc.is_valid else None

            # Task span current while the user's task runs -> user @observe spans nest here.
            with tracer.start_as_current_span("task") as task_span:
                task_span.set_attribute(SpanAttributes.SPAN_TYPE, SpanKind.TASK)
                task_span.set_attribute(SpanAttributes.EVAL_RUN_NAME, identity.name)
                task_span.set_attribute(SpanAttributes.EVAL_CASE_ID, case.id)  # type: ignore[arg-type]
                task_span.set_attribute(
                    SpanAttributes.EVAL_TASK_NAME,
                    getattr(task, "__name__", task.__class__.__name__),
                )
                set_span_attribute(
                    task_span, SpanAttributes.SPAN_INPUT, serialize_value(case.input)
                )
                try:
                    with _usage.scope(case_usage, _usage.TASK):
                        output = await _bounded(
                            _await_or_run(task, (case.input,), executor=executor), deadline, timeout
                        )
                    set_span_attribute(
                        task_span, SpanAttributes.SPAN_OUTPUT, serialize_value(output)
                    )
                except Exception as exc:  # per-case isolation (incl. asyncio.TimeoutError)
                    error = _fmt_error(exc)
                    task_span.set_status(Status(StatusCode.ERROR, str(exc)))
                    task_span.record_exception(exc)
                    task_span.set_attribute(SpanAttributes.EVAL_ERROR, error)

            if error is not None:
                root.set_status(Status(StatusCode.ERROR, error))
                root.set_attribute(SpanAttributes.EVAL_ERROR, error)
                set_span_attribute(root, SpanAttributes.SPAN_OUTPUT, error)  # task error as output
            else:
                # Root output = the candidate output (mirrors the task span's output).
                set_span_attribute(root, SpanAttributes.SPAN_OUTPUT, serialize_value(output))
                # Scorer spans opened from the root (task 'with' has exited) -> siblings of task.
                ctx = ScorerContext(
                    input=case.input, output=output, expected=case.expected, metadata=case.metadata
                )
                case_timeout: _CaseTimeoutError | None = None
                for scorer in scorers:
                    # The DECLARED name (same resolver the manifest uses) -- the emitted Score,
                    # the ownership key and the registered definition must agree or the platform
                    # drops the metric's policy.
                    name = scorer_name(scorer)
                    # Record scorer->metric ownership AT THE POINT OF PRODUCTION (never inferred
                    # afterward by matching names). Seed the definition now so a scorer that errors
                    # before emitting still appears in the completion manifest with no metrics.
                    if emitted_ownership is not None:
                        emitted_ownership.setdefault(name, set())
                    with tracer.start_as_current_span(name) as scorer_span:
                        scorer_span.set_attribute(SpanAttributes.SPAN_TYPE, SpanKind.SCORER)
                        scorer_span.set_attribute(SpanAttributes.EVAL_RUN_NAME, identity.name)
                        scorer_span.set_attribute(SpanAttributes.EVAL_SCORER_NAME, name)
                        # span.input = what the scorer compared (candidate + expected,
                        # plus the scored span target when present).
                        scorer_input: dict[str, Any] = {
                            "candidate": output,
                            "expected": case.expected,
                        }
                        if case.score_target_span_id is not None:
                            scorer_input["target_span_id"] = case.score_target_span_id
                        set_span_attribute(
                            scorer_span, SpanAttributes.SPAN_INPUT, serialize_value(scorer_input)
                        )
                        try:
                            s_args, s_kwargs = _bind_scorer_args(scorer, ctx)
                            with _usage.scope(case_usage, _usage.SCORER):
                                raw = await _bounded(
                                    _await_or_run(scorer, s_args, s_kwargs, executor),
                                    deadline,
                                    timeout,
                                )
                            produced = _stamp_scorer_version(
                                _normalize_score_like(raw, name), scorer
                            )
                            scores.extend(produced)
                            if emitted_ownership is not None:
                                emitted_ownership[name].update(s.name for s in produced if s.name)
                            _record_scorer_span(scorer_span, produced)
                            if produced:  # span.output = the score value(s) + explanation
                                set_span_attribute(
                                    scorer_span,
                                    SpanAttributes.SPAN_OUTPUT,
                                    serialize_value(_scorer_output_repr(produced)),
                                )
                        except _CaseTimeoutError as exc:
                            # A deadline hit is a case-level budget overrun, not an isolated
                            # scorer failure: record it on the span, stop scoring, and error the
                            # whole case below.
                            case_timeout = exc
                            scorer_span.set_status(Status(StatusCode.ERROR, str(exc)))
                            scorer_span.set_attribute(SpanAttributes.EVAL_ERROR, _fmt_error(exc))
                            set_span_attribute(
                                scorer_span, SpanAttributes.SPAN_OUTPUT, _fmt_error(exc)
                            )
                        except Exception as exc:  # per-scorer isolation
                            scorer_errors[name] = _fmt_error(exc)
                            scorer_span.set_status(Status(StatusCode.ERROR, str(exc)))
                            scorer_span.record_exception(exc)
                            scorer_span.set_attribute(
                                SpanAttributes.EVAL_ERROR, scorer_errors[name]
                            )
                            set_span_attribute(
                                scorer_span, SpanAttributes.SPAN_OUTPUT, scorer_errors[name]
                            )
                    if case_timeout is not None:
                        break  # (outside the span 'with' so the scorer span still closes)

                if case_timeout is not None:
                    # Scoring exceeded the case deadline -> the same isolated per-case error path
                    # as a task timeout (errored case, not scored). Scores collected before the
                    # timeout are dropped so a timed-out case is truly "not scored" and cannot
                    # contaminate the summaries.
                    error = _fmt_error(case_timeout)
                    scores.clear()
                    root.set_status(Status(StatusCode.ERROR, error))
                    root.set_attribute(SpanAttributes.EVAL_ERROR, error)
                    set_span_attribute(root, SpanAttributes.SPAN_OUTPUT, error)

        item_result = EvalItemResult(
            case_id=case.id,  # type: ignore[arg-type]  (id assigned in _normalize_data)
            input=case.input,
            output=output,
            expected=case.expected,
            scores=scores,
            scorer_errors=scorer_errors,
            error=error,
            trace_id=trace_id,
            duration_ms=(time.perf_counter() - started) * 1000.0,
            # Includes the calls a task made before it raised. A call still running now (a
            # timed-out task) is not counted.
            usage=case_usage.take() if case_usage is not None else None,
        )

        def upload() -> None:
            transport.record_item_result(run, item_result)
            transport.record_scores(run, item_result.case_id, item_result.scores)

        uploading = _start_upload(upload)
        interrupted: asyncio.CancelledError | None = None
        try:
            await asyncio.wait({uploading})
        except asyncio.CancelledError as cancel:
            # The run was cancelled while this result was uploading. TraceRoot may already have
            # saved it, so the case is kept rather than dropped; its reply gets until the drain
            # bound to arrive. A second cancellation ends that wait at once, and the case is kept
            # all the same.
            interrupted = cancel
            if cancelled_at is not None:
                cancelled_at.append(time.monotonic())
            try:
                await asyncio.wait({uploading}, timeout=_CANCEL_DRAIN_S)
            except asyncio.CancelledError as again:
                interrupted = again
        if not uploading.done():
            # Kept without a reply: counted as unconfirmed. When the upload settles later it only
            # has its outcome retrieved, so the case is never reported a second time.
            uploading.add_done_callback(_observe)
            if unconfirmed_results is not None:
                unconfirmed_results.append(item_result.case_id)
        else:
            try:
                uploading.result()
            except Exception as exc:
                # Reporting is best-effort; the computed result is still returned. But a dropped
                # result must not be invisible -- it is counted onto the run's upload state, so a
                # run that completes "uploaded" with missing results can be told from a clean one.
                if dropped_results is not None:
                    dropped_results.append(_fmt_error(exc))
        if on_case_complete is not None:
            on_case_complete(item_result, item_result.duration_ms)
        if interrupted is not None:
            raise interrupted
        return item_result


def _auto_transport(
    data: Dataset | DatasetSnapshot | Sequence[EvalCase | dict],
    scorers: Sequence[Callable[[ScorerContext], Any]],
    dataset_id: str | None,
    candidate_version: str | None,
    environment: str,
) -> EvalTransport | None:
    """Build the reporting transport from credentials + a synced dataset. Returns None when
    it cannot (no synced dataset, or no credentials); the caller turns that into a clear error
    (evaluation is cloud-only).

    A synced dataset means an explicit ``dataset_id`` OR a Dataset that was pulled/pushed
    (``dataset_version_id`` stamped). A locally-created ``ds_`` id is not one.
    """
    effective_id = dataset_id
    version_id: str | None = None
    if isinstance(data, Dataset):
        version_id = data.dataset_version_id
        if effective_id is None and version_id is not None:
            effective_id = data.dataset_id
    elif isinstance(data, DatasetSnapshot):
        # A snapshot taken from a synced dataset carries base_version_id; treat it like a synced
        # Dataset so `evaluate(dataset.snapshot())` reports instead of failing "no synced dataset".
        version_id = data.base_version_id
        if effective_id is None and version_id is not None:
            effective_id = data.dataset_id
    if effective_id is None:
        return None  # inline/unsynced dataset -> nothing to report against

    from traceroot.eval.platform import PlatformTransport, _resolve_credentials

    key, _host = _resolve_credentials(None, None)
    if not key:  # no credentials
        return None
    names = [scorer_name(s) for s in scorers]
    return PlatformTransport(
        effective_id,
        scorer_names=names,
        candidate_version=candidate_version,
        environment=environment,
        dataset_version_id=version_id,
    )


def _auto_publish(data: Dataset) -> None:
    """Publish ``data``'s current content as the version this run will pin.

    Runs BEFORE the first case, so anything it raises aborts the whole evaluation. A raw
    ``DatasetConflictError`` (or a socket timeout) surfaces there as an SDK crash with no hint of
    what to do, so the failure is restated as what actually happened plus the ways out.
    """
    from traceroot.eval.dataset_sync import PlatformDatasetSync
    from traceroot.eval.platform import remember_pinned_content

    try:
        # The base for optimistic concurrency is whatever version this dataset is standing on: its
        # push base, or the version it was pulled at (a pull pins dataset_version_id only).
        #
        # Auto-approve the new version instead of falling through to the interactive confirmation:
        # a versioning decision must never block a run waiting on [y/N]. The run's content is
        # authoritative -- publishing it is what lets the run pin exactly what it scored. The
        # explicit, user-initiated Dataset.push() keeps the prompt; that is where deliberate
        # version management lives.
        data.push(
            PlatformDatasetSync(),
            base_version_id=data.base_version_id or data.dataset_version_id,
            on_existing=lambda info: True,
        )
        # What is now pinned is exactly what was published, so the NEXT run can tell a mutation
        # from an untouched dataset without another round trip.
        remember_pinned_content(data)
    except Exception as exc:
        raise RuntimeError(
            f"could not auto-publish dataset {data.name!r} before the run: {_fmt_error(exc)}. "
            "Pull the latest version and retry (pull_dataset(...)), or pass a dataset that is "
            "already synced, or pass transport= / local=True to run without publishing."
        ) from exc


def _validate_config(name, task, scorers, max_concurrency) -> None:
    if not name or not str(name).strip():
        raise ValueError("evaluate() requires a non-empty 'name'")
    if not callable(task):
        raise TypeError("'task' must be callable")
    if not scorers:
        raise ValueError("evaluate() requires at least one scorer")
    for s in scorers:
        if not callable(s):
            raise TypeError(f"scorer {s!r} is not callable")
        _scorer_call_plan(s)  # fail fast on an unsupported scorer signature (not a per-case error)
    # A Score row's identity IS its emitted-metric name, and the platform keys that metric's
    # direction/threshold on the name. Two scorers resolving to the same name make the policy
    # ambiguous, so the platform drops the metric to non-directional. Catch the static case here,
    # before a single case runs.
    seen: dict[str, int] = {}
    for s in scorers:
        n = scorer_name(s)
        seen[n] = seen.get(n, 0) + 1
    duplicated = sorted(n for n, count in seen.items() if count > 1)
    if duplicated:
        listed = ", ".join(repr(n) for n in duplicated)
        raise ValueError(
            f"two or more scorers report the same metric name ({listed}); metric names must be "
            # Only the NAME resolves this -- the check and the emitted metric both key off it, so
            # suggesting a distinct `key` would send the author down a path that cannot help.
            "unique within a run. Give each scorer a distinct name."
        )
    if max_concurrency < 1:
        raise ValueError("'max_concurrency' must be >= 1")


def _to_snapshot(
    data: Dataset | DatasetSnapshot | Sequence[EvalCase | dict],
    cases: list[EvalCase],
) -> DatasetSnapshot:
    """The immutable description of exactly which cases ran (post-select).

    Its revision is always computed from those cases. A DatasetSnapshot's own ``revision`` can't
    stand in for it: a copy given other cases (``dataclasses.replace``) keeps the old one, and the
    run would pass for one over the dataset it was copied from.
    """
    cases_t = tuple(cases)
    if isinstance(data, DatasetSnapshot):
        try:
            revision = _content_revision(cases_t)
        except Exception as exc:  # a snapshot built by hand: nothing has checked its cases yet
            raise CanonicalizationError(
                f"can't compute the revision of dataset snapshot {data.name!r}: {exc}"
            ) from exc
        return dataclasses.replace(data, revision=revision, cases=cases_t)
    if isinstance(data, Dataset):
        name, description, dataset_id = data.name, data.description, data.dataset_id
        base_version_id = data.dataset_version_id
        key = data.key
    else:
        name, description, dataset_id, base_version_id = _INLINE_DATASET, None, "ds_inline", None
        key = None
    return DatasetSnapshot(
        dataset_id=dataset_id,
        name=name,
        description=description,
        revision=_content_revision(cases_t),
        cases=cases_t,
        base_version_id=base_version_id,
        key=key,
    )


async def _run_async(**kwargs: Any) -> EvalRunResult:
    """Core async runner and the single chokepoint for the local export guard.

    Every entry path funnels through here -- ``_run`` (sync, via ``asyncio.run`` on this thread or a
    worker thread) and ``Evaluation.run_async`` (direct ``await``) -- so applying the ``local=True``
    guard here covers all of them. The guard sets the origin marker in THIS coroutine's context;
    per-case asyncio tasks copy it automatically and sync tasks copy it into their thread-pool
    worker, so every span the run originates is stamped and dropped. Reported runs pass straight
    through. See ``_run_async_inner`` for the body.
    """
    with _local_run_guards(bool(kwargs.get("local"))):
        return await _run_async_inner(**kwargs)


async def _run_async_inner(
    *,
    name: str,
    data: Dataset | DatasetSnapshot | Sequence[EvalCase | dict],
    task: Callable[[Any], Any],
    scorers: Sequence[Callable[[ScorerContext], Any]],
    max_concurrency: int = 10,
    transport: EvalTransport | None = None,
    local: bool = False,
    dataset_id: str | None = None,
    candidate_version: str | None = None,
    environment: str = "evaluation",
    evaluation_key: str | None = None,
    select: Callable[[EvalCase], bool] | None = None,
    timeout: float | None = None,
    metadata: dict[str, Any] | None = None,
    progress: bool | None = None,
    on_case_start: Callable[[EvalCase], None] | None = None,
    on_case_complete: Callable[[EvalItemResult, float], None] | None = None,
    on_run_start: Callable[[str, str | None], None] | None = None,
    on_run_finish: Callable[[UploadState], None] | None = None,
    on_run_result: Callable[[EvalRunResult], None] | None = None,
) -> EvalRunResult:
    """Core async runner body. Public entry is ``evaluate``/``Evaluation`` (evaluation.py).

    ``timeout`` bounds each task (seconds; a timeout is an isolated per-case error).
    ``local`` runs fully but reports nowhere (see the transport block below).
    ``on_case_start``/``on_case_complete`` are internal hooks the runner uses to
    stream per-case events; ``on_case_complete(item, duration_ms)``.
    ``on_run_finish(upload_state)`` is called once the run is finalized on the platform, also
    when it was cancelled and so returns no result. A cancelled run is finalized also when
    TraceRoot didn't acknowledge closing it, with ``close_confirmed=False``, and so is one
    cancelled again before TraceRoot answered its registration.
    ``on_run_result(result)`` gets the result of a run that ran every case and was cancelled only
    while it was closing. That run keeps the status its close sent, and the cancellation is raised
    all the same. It also gets the result of a run that ran every case but couldn't be finalized on
    the platform, recorded with ``close_confirmed=False``, before ``EvalCompletionError`` is raised.
    Its upload ``status`` still reads ``"uploaded"``: its results were sent, only the close failed.
    """
    if local and transport is not None:
        raise ValueError(_LOCAL_AND_TRANSPORT)
    _validate_config(name, task, scorers, max_concurrency)
    cases = _normalize_data(data)
    if select is not None:
        cases = [c for c in cases if select(c)]
    if not cases:
        raise ValueError("evaluate() requires at least one case to run")

    snapshot = _to_snapshot(data, cases)

    # A run is not identified by which SDK produced it, so no SDK-language identity is reported.
    # But git/CI provenance (commit/branch/dirty, CI build) is NON-IDENTITY reproducibility
    # metadata — it rides the wire as free-form run metadata (user keys win on conflict), so the
    # platform can tie a run to the exact commit + dataset version. Same combined view backs the
    # local artifact.
    from traceroot.eval.provenance import collect_run_provenance

    run_metadata = collect_run_provenance(metadata, detect_dirty=False)

    dataset_name = snapshot.name
    # Cloud-only by default: an explicit transport wins; otherwise build a reporting transport
    # from credentials + the synced dataset.
    if local:
        # local=True IS transport=FakeTransport(), spelled as intent rather than as a class the
        # user has to import: the run executes in full and records itself in memory, but nothing
        # leaves the process. Selected ahead of the auto path so it also short-circuits the
        # auto-publish below -- a local run needs no credentials and versions no dataset, even
        # one that is already synced.
        active_transport: EvalTransport = FakeTransport()
    elif transport is not None:
        active_transport = transport
    else:
        # Auto-provision a locally-authored, unsynced Dataset: publish it once so the run has a
        # server-side version to attach to -- the user never writes a manual "sync then run" step.
        # Idempotent: unchanged content reuses
        # the current version. Only for a local Dataset with credentials; an explicit dataset_id
        # or an explicit transport skip this.
        #
        # A dataset that IS pinned republishes only once it has drifted from the version it is
        # pinned to. A Dataset is mutable and evaluate() is re-runnable, so pinning the version
        # from a previous run (or from the pull) would attribute the cases this run actually
        # scored to content that never contained them.
        if isinstance(data, Dataset) and dataset_id is None:
            from traceroot.eval.platform import _resolve_credentials, pinned_content_changed

            api_key, _ = _resolve_credentials(None, None)
            if api_key and (data.dataset_version_id is None or pinned_content_changed(data)):
                _auto_publish(data)
        active_transport = _auto_transport(
            data, scorers, dataset_id, candidate_version, environment
        )
        if active_transport is None:
            # _auto_transport returns None for two unrelated reasons; saying "no credentials" for
            # both misdirects a user who HAS a key but passed inline cases or an unsynced snapshot.
            from traceroot.eval.platform import _resolve_credentials as _creds

            if _creds(None, None)[0]:
                raise RuntimeError(
                    "evaluate() reports to the traceroot platform, but this run has no synced "
                    "dataset to report against. Pass a Dataset that was pulled or pushed "
                    "(pull_dataset(...) / Dataset.push(...)), or pass dataset_id=..., or pass "
                    "local=True to run without reporting."
                )
            raise RuntimeError(
                "evaluate() reports to the traceroot platform, but no credentials were found. "
                "Set TRACEROOT_API_KEY (initialize traceroot or set the env var), or pass "
                "local=True to run without reporting."
            )

    # Built AFTER the transport block so it sees any version the auto-publish just created: the
    # run must report the version it actually scored, not the null the dataset carried on entry.
    dataset_ref = RunDatasetRef(
        # dataset_id is identity only: an explicit dataset_id= associates this run
        # with a platform dataset without authorizing any upload.
        dataset_id=dataset_id or snapshot.dataset_id,
        revision=snapshot.revision,
        dataset_version_id=data.dataset_version_id
        if isinstance(data, Dataset)
        else snapshot.base_version_id,
        case_count=len(cases),
    )

    # Forward scorer comparison metadata (value_type/direction/threshold) from the actual
    # scorer callables when the transport accepts specs and the caller did not pre-set them.
    # Must happen BEFORE create_run so the descriptors reach registration (each emitted score's
    # per-score ``passed`` is derived from its owning scorer's declared threshold/direction).
    from traceroot.eval.scorers import describe_scorers

    resolved_scorer_specs = describe_scorers(scorers)
    if getattr(active_transport, "scorer_specs", "unset") is None:
        active_transport.scorer_specs = resolved_scorer_specs

    # Same seam for the evaluation's stable identity: fill it only when the transport has the
    # field and nothing has set it, so a transport constructed with an explicit key keeps it.
    if evaluation_key is not None and getattr(active_transport, "evaluation_key", "unset") is None:
        active_transport.evaluation_key = evaluation_key

    # Client-side run id: the idempotency key for run registration AND the id carried on
    # the result (the platform run_id is separate, assigned by the backend).
    local_run_id = new_run_id()

    # When the run's cancellation was seen (time.monotonic()): by the registration below, by a case
    # whose result was uploading, which holds the cancellation back for up to _CANCEL_DRAIN_S, or
    # by the gather. The earliest is when the run was cancelled; _CANCEL_SAVE_S counts from it.
    cancelled_at: list[float] = []
    # The deadline a second cancellation sets for saving the run (see _SAVE_NOW_CLOSE_S).
    save_now_by: float | None = None
    # A cancellation that arrived while the dataset was publishing, which blocks this thread, is
    # delivered here: a run cancelled before it registers is never registered.
    await asyncio.sleep(0)

    # Register the run up front so scorer descriptors + the run_id are available before the
    # per-case traces are stamped.
    registering = asyncio.ensure_future(
        _off_loop(
            lambda: active_transport.create_run(
                name=name,
                dataset_name=dataset_name,
                metadata=run_metadata,
                client_run_id=local_run_id,
            )
        )
    )
    interrupted: asyncio.CancelledError | None = None
    try:
        await asyncio.wait({registering})
    except asyncio.CancelledError as cancel:
        # Cancelled while the run was registering. The registration isn't cut short (TraceRoot
        # may already have created the run), but the budget counts from now. A run that registered
        # runs no case and is closed as incomplete below, within what is left of it.
        cancelled_at.append(time.monotonic())
        try:
            await asyncio.wait({registering})
        except asyncio.CancelledError:
            # Cancelled again before TraceRoot answered: the run is given up without its answer.
            # TraceRoot may still create a run that nothing closes, so the close is unconfirmed.
            if on_run_finish is not None:
                on_run_finish(UploadState(close_confirmed=False))
            raise
        if registering.cancelled() or registering.exception() is not None:
            raise  # never registered: nothing to close
        interrupted = cancel
    run_handle = registering.result()
    # Surface the registered ids immediately so a caller that is interrupted mid-run (e.g. the runner
    # runner on SIGINT) can finalize its partial artifact under the SAME ids the run registered
    # with, keeping it reconcilable with the cloud run.
    if on_run_start is not None:
        on_run_start(local_run_id, getattr(active_transport, "run_id", None))

    # One immutable identity stamped on every per-case evaluation trace (attribute
    # contract). run_id is available now (post create_run) when reported.
    identity = _RunIdentity(
        name=name,
        dataset_name=dataset_name,
        dataset_id=dataset_ref.dataset_id,
        dataset_version_id=dataset_ref.dataset_version_id,
        candidate_version=candidate_version,
        environment=environment,
        run_id=getattr(active_transport, "run_id", None),
        local_run_id=local_run_id,
    )

    # Live console progress bar (local presentation only; auto-on for an
    # interactive terminal, off when piped/CI). It composes with any caller
    # hooks rather than replacing them.
    reporter = None
    case_start_hook = on_case_start
    case_complete_hook = on_case_complete
    from traceroot.eval.progress import should_show_progress

    if should_show_progress(progress):
        from traceroot.eval.progress import ConsoleProgress

        reporter = ConsoleProgress(len(cases), name)
        reporter.start()

        def case_complete_hook(item, duration_ms, _next=on_case_complete):
            reporter.on_case_complete(item, duration_ms)
            if _next is not None:
                _next(item, duration_ms)

    # Usage is recorded only when this run can see its LLM calls; otherwise every usage is None.
    capture_usage = _usage.start_capture(local)

    semaphore = asyncio.Semaphore(max_concurrency)
    # Reuse the process-wide bounded pool (not a fresh per-run one) so timed-out, uncancellable sync
    # tasks can't accumulate leaked threads across repeated evaluations.
    sync_executor = _sync_executor(max_concurrency)
    results_list: list[EvalItemResult] = []
    summary: dict[str, Any] = {}
    # definition name -> the metric names it emitted, accumulated across cases (union: a metric
    # emitted by only some cases still counts). Recorded during execution, sent at completion.
    emitted_ownership: dict[str, set[str]] = {}
    # Per-case result POSTs the transport dropped (best-effort reporting), surfaced on the
    # upload state so a green run with silently-missing results is detectable.
    dropped_results: list[str] = []
    # Results a cancelled run kept although TraceRoot hadn't acknowledged their upload (see
    # _CANCEL_DRAIN_S), surfaced the same way: TraceRoot may or may not have them.
    unconfirmed_results: list[str] = []
    body_error: BaseException | None = None
    # A cancellation that arrived while the run was closing as usual. A run that ran every case is
    # handed to on_run_result first, with the status its close sent.
    cancelled_while_closing: asyncio.CancelledError | None = None
    # A run that ran every case but whose close failed. It's handed to on_run_result too, and then
    # this is raised.
    unfinalized: EvalCompletionError | None = None
    case_tasks = [
        asyncio.ensure_future(
            _run_case(
                c,
                task,
                scorers,
                semaphore,
                identity,
                active_transport,
                run_handle,
                timeout=timeout,
                on_case_start=case_start_hook,
                on_case_complete=case_complete_hook,
                executor=sync_executor,
                emitted_ownership=emitted_ownership,
                dropped_results=dropped_results,
                local=local,
                capture_usage=capture_usage,
                unconfirmed_results=unconfirmed_results,
                cancelled_at=cancelled_at,
            )
        )
        for c in (cases if interrupted is None else ())
    ]
    try:
        if interrupted is not None:
            raise interrupted  # cancelled while registering: closed as incomplete below
        item_results = await asyncio.gather(*case_tasks)
        results_list = list(item_results)
        summary = aggregate_scores(results_list)
    except BaseException as exc:  # remembered, then re-raised untouched
        body_error = exc
        if isinstance(exc, asyncio.CancelledError):
            cancelled_at.append(time.monotonic())
            # gather() raises as soon as one cancelled case settles, but a case cancelled while
            # its result was uploading waits up to _CANCEL_DRAIN_S for the reply before reporting
            # (see _run_case). Finish the run only once the cases this cancellation reached have
            # settled, so the run is closed after their results and its counts include them.
            # _CANCEL_GRACE_S only bounds a case whose own code ignores its cancellation.
            reached = [t for t in case_tasks if not t.done() and t.cancelling()]
            # Cancelled again, while the gather waited for a case's reply (the task counts each
            # cancellation) or while waiting for the cases below: save now (see
            # _SAVE_NOW_CLOSE_S). The cases stop waiting for their result replies, and one
            # still without a reply is kept, counted as unconfirmed.
            again = asyncio.current_task().cancelling() > 1
            if reached and not again:
                try:
                    await asyncio.wait(reached, timeout=_CANCEL_DRAIN_S + _CANCEL_GRACE_S)
                except asyncio.CancelledError:
                    again = True
            if again:
                save_now_by = time.monotonic() + _SAVE_NOW_CLOSE_S
                for t in reached:
                    t.cancel()
        raise
    finally:
        # The shared executor is intentionally NOT shut down here — it's reused across runs so
        # orphaned timed-out threads stay bounded to its fixed worker count.
        if reporter is not None:
            reporter.finish()
        # Finish inside finally so a mid-run failure never leaves the run open; a registered run
        # is never left orphaned in 'running'. Completion is the LAST thing to run, so it must
        # never become the story: if the run already failed, the original error keeps propagating
        # and the completion failure rides along as a note (it used to REPLACE the real cause --
        # a /complete 400 buried the actual exception under a second traceback).
        try:
            # A run whose body did not get through its cases is INCOMPLETE, whatever stopped it
            # (Ctrl-C, cancellation, a crash in the gather). Left to derive its own status the
            # transport would report 'completed' for an evaluation that scored two cases out of
            # five -- green on the platform, 'incomplete' in the local artifact, and disagreeing
            # with the TypeScript SDK. An errored CASE is not an unfinished run: that path leaves
            # status None so the error counts decide.
            terminal_status = "incomplete" if body_error is not None else None

            def close(**bound: Any) -> Any:
                return active_transport.finish_run(
                    run_handle,
                    status=terminal_status,
                    emitted_metrics={k: sorted(v) for k, v in emitted_ownership.items()},
                    **bound,
                )

            if cancelled_at:
                # Bounded, so a TraceRoot slow to answer can't keep the cancelled run from being
                # saved (see _CANCEL_SAVE_S), and sooner once the run was cancelled again.
                deadline = min(cancelled_at) + _CANCEL_SAVE_S
                if save_now_by is not None:
                    deadline = min(deadline, save_now_by)
                upload = await _close_cancelled_run(active_transport, close, deadline)
            else:
                # Waited for as long as it takes, unless the run is cancelled meanwhile. The close
                # already sent can't be stopped, so from then on it gets what is left of
                # _CANCEL_SAVE_S, as a cancelled run's close does, and the run keeps the status
                # the close sent. On a daemon thread (see _start_upload), so a close left waiting
                # holds up neither saving the run nor the exit.
                closing = _start_upload(close)
                try:
                    await asyncio.wait({closing})
                except asyncio.CancelledError as cancel:
                    cancelled_at.append(time.monotonic())
                    cancelled_while_closing = cancel
                    upload = await _close_outcome(closing, cancelled_at[0] + _CANCEL_SAVE_S)
                else:
                    upload = closing.result()
        except BaseException as completion_exc:
            # A run saved all the same is saved as one TraceRoot didn't close.
            unclosed = UploadState(
                failed_result_count=len(dropped_results),
                unconfirmed_result_count=len(unconfirmed_results),
                close_confirmed=False,
            )
            # What already stops the run: its body's error, or a cancellation while it closed.
            stopping = body_error if body_error is not None else cancelled_while_closing
            if stopping is None:
                # The run itself succeeded: one clear error naming the completion failure, with
                # the transport exception carried as data (`from None`) rather than chained into
                # a double traceback. It's raised once the finished run is handed over (below).
                unfinalized = EvalCompletionError(
                    "the evaluation ran but the run could not be finalized on the platform: "
                    f"{_fmt_error(completion_exc)}. The run stays 'running' until a retry "
                    "completes it.",
                    completion_exc,
                )
                upload = unclosed
            else:
                stopping.add_note(
                    f"run completion also failed: {_fmt_error(completion_exc)} "
                    "(the run may stay 'running' on the platform)"
                )
                if cancelled_at:
                    upload = unclosed
                    if on_run_finish is not None:
                        on_run_finish(upload)
        else:
            if (dropped_results or unconfirmed_results) and isinstance(upload, UploadState):
                upload = dataclasses.replace(
                    upload,
                    failed_result_count=len(dropped_results),
                    unconfirmed_result_count=len(unconfirmed_results),
                )
            # A cancelled run returns no result, so this is how its caller gets the upload state
            # (and the counts above) to save with the partial run.
            if on_run_finish is not None:
                on_run_finish(upload)

    result = EvalRunResult(
        name=name,
        item_results=results_list,
        score_summary=summary,
        upload_state=upload,
        local_run_id=local_run_id,
        candidate_version=candidate_version,
        dataset=dataset_ref,
        run_id=getattr(active_transport, "run_id", None),
        metadata=run_metadata,
        # Retain the declared scorer policy so an explicit result.upload() can re-declare each
        # metric's threshold/direction rather than re-register policy-less. It must be the policy
        # the run ACTUALLY registered under: a caller who pre-set transport.scorer_specs declared
        # that one, and a re-upload under the callable-derived specs would silently flip per-score
        # `passed`. Transports without the field (FakeTransport, i.e. a local "run now, upload
        # later" run) fall back to the specs derived from the scorers.
        scorer_specs=getattr(active_transport, "scorer_specs", None) or resolved_scorer_specs,
        # Retain the scorer -> emitted-metric ownership so an explicit result.upload() re-declares it
        # on finish_run (the same manifest this run sent below). None when nothing was emitted.
        emitted_metrics={k: sorted(v) for k, v in emitted_ownership.items()} or None,
        usage=_usage.sum_usage(it.usage for it in results_list) if capture_usage else None,
    )

    if cancelled_while_closing is not None:
        # Every case ran and the close told TraceRoot the run finished; only the wait for its reply
        # was cut short. The caller gets the finished run, and the cancellation, since it was asked
        # to stop.
        if on_run_result is not None:
            on_run_result(result)
        raise cancelled_while_closing

    if unfinalized is not None:
        # Every case ran but TraceRoot didn't close the run. The caller gets the finished run, then
        # the error.
        if on_run_result is not None:
            on_run_result(result)
        raise unfinalized from None

    # When the bar was shown (interactive), print the run's summary too — so calling evaluate() on
    # a terminal SHOWS its result (metric means + counts) without the caller writing
    # print(run.summary()). Gated on the reporter, so piped/CI/programmatic callers keep clean
    # stdout and read result.summary() / result.upload_state themselves.
    if reporter is not None:
        print(result.summary())

    # When the bar was shown (interactive), surface the clickable run link if the
    # backend returned one. Off-terminal callers read result.upload_state instead.
    # (Candidate-vs-baseline comparison is the backend's job, not the SDK's.)
    if reporter is not None and getattr(upload, "dashboard_url", None):
        from traceroot.eval.progress import print_run_url

        print_run_url(upload.dashboard_url)

    return result


@contextlib.contextmanager
def _local_run_guards(local: bool):
    """Guards a ``local=True`` run so NOTHING it originates leaves the process for its duration.

    Two independent leaks are closed together:
    - ``_suppress_global_auto_init``: a task/judge ``@observe`` (or lazy auto-instrumentation)
      must not bring up an exporting provider mid-run.
    - ``mark_local_eval_run``: an app that ALREADY called ``initialize()`` has a live exporting
      provider; the library spans its task creates (OpenAI/Anthropic/...) flow through it. They are
      ORIGIN-stamped at creation and dropped at the exporter boundary, so nothing this run
      originates is exported -- while a concurrent *reported* run's spans, born outside this
      context, still export. Applied at the ``_run_async`` chokepoint, so the marker rides the
      contextvar into every per-case asyncio task and thread-pool worker.
    Reported (non-local) runs are unaffected. Mirrors the TS SDK's local guards.
    """
    if not local:
        yield
        return
    from traceroot.decorators import _suppress_global_auto_init
    from traceroot.transport.span_processor import mark_local_eval_run

    with _suppress_global_auto_init(), mark_local_eval_run():
        yield


def _run(**kwargs: Any) -> EvalRunResult:
    """Synchronous core runner. Always returns a completed EvalRunResult."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(_run_async(**kwargs))
    # A loop is already running in this thread: run to completion in a worker thread. A bare
    # ThreadPoolExecutor.submit drops the caller's contextvars, so run the work through a copy of
    # the current context -- the local-eval marker (set inside _run_async) and any active parent
    # context then survive the thread hop instead of starting from a blank context.
    ctx = contextvars.copy_context()
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(lambda: ctx.run(lambda: asyncio.run(_run_async(**kwargs)))).result()
