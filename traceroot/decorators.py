"""Decorator-based instrumentation using OpenTelemetry."""

import contextlib
import functools
import inspect
import logging
from collections.abc import Callable, Iterator
from typing import Any, TypeVar

from openinference.instrumentation import get_attributes_from_context
from opentelemetry import context as otel_context
from opentelemetry import trace
from opentelemetry.trace import Status, StatusCode

from traceroot.constants import SDK_VERSION, TRACEROOT_TRACER_NAME, SpanKind
from traceroot.git_context import capture_source_location
from traceroot.span_attributes import SpanAttributes
from traceroot.update import _record_finish_reason
from traceroot.utils import serialize_value, set_span_attribute

logger = logging.getLogger(__name__)

F = TypeVar("F", bound=Callable[..., Any])


# Local-eval guard: while a local evaluation runs, suppress LAZY global auto-init so a task's or
# judge's @observe (or auto-instrumentation) cannot bring up an exporting provider and ship case
# inputs/outputs off-process. A module-level, re-entrant depth counter. This blocks only *lazy*
# bring-up; a provider the app has already initialized is left as-is. Mirrors the TS SDK seam.
_suppress_global_auto_init_depth = 0


def _push_suppress_global_auto_init() -> None:
    global _suppress_global_auto_init_depth
    _suppress_global_auto_init_depth += 1


def _pop_suppress_global_auto_init() -> None:
    global _suppress_global_auto_init_depth
    _suppress_global_auto_init_depth = max(0, _suppress_global_auto_init_depth - 1)


def _is_global_auto_init_suppressed() -> bool:
    return _suppress_global_auto_init_depth > 0


@contextlib.contextmanager
def _suppress_global_auto_init() -> Iterator[None]:
    _push_suppress_global_auto_init()
    try:
        yield
    finally:
        _pop_suppress_global_auto_init()


def _ensure_initialized() -> None:
    """Ensure traceroot client is initialized (for auto-init from env vars).

    This enables lazy initialization - the @observe decorator works
    without explicit traceroot.initialize() if env vars are set.

    Note: This doesn't block tracing if client is disabled. The decorator
    always creates spans using whatever TracerProvider is configured. During a local
    evaluation the lazy bring-up is suppressed so nothing exports off-process.
    """
    if _is_global_auto_init_suppressed():
        return
    # Import here to avoid circular import
    from traceroot import get_client

    get_client()  # auto-initializes if needed


def observe(
    name: str | None = None,
    type: SpanKind = SpanKind.SPAN,
    metadata: dict[str, Any] | None = None,
    tags: list[str] | None = None,
    capture_input: bool = True,
    capture_output: bool = True,
    session_id: str | None = None,
    user_id: str | None = None,
) -> Callable[[F], F]:
    """Decorator to create an OpenTelemetry span for a function.

    Args:
        name: Span name. Defaults to function name.
        type: Span kind. Valid values: 'llm', 'span', 'agent', 'tool'.
            - 'llm': For LLM/generation calls
            - 'span': General span (default)
            - 'agent': For agent operations
            - 'tool': For tool/function calls
        metadata: Static metadata to attach.
        tags: Tags to attach.
        capture_input: Whether to capture function arguments.
        capture_output: Whether to capture return value.
        session_id: Session identifier attached to the trace.
        user_id: User identifier attached to the trace.

    Note:
        For async generator functions, breaking out of a bare ``async for``
        loop in Python does not immediately run generator cleanup or end the
        span until ``await gen.aclose()``, ``contextlib.aclosing(...)``, or
        event-loop shutdown closes the generator.

    Returns:
        Decorated function.

    Example:
        @observe(name="my_agent", type="agent")
        def my_agent(query: str) -> str:
            return process(query)

        @observe(type="tool")
        def search_web(query: str) -> list[str]:
            return results

        @observe(type="llm")
        def call_openai(messages: list) -> str:
            return response
    """
    # Validate type parameter — accept raw strings too
    try:
        validated_kind = SpanKind(type)
    except ValueError:
        valid = ", ".join(m.value for m in SpanKind)
        logger.warning(
            f"Invalid span kind '{type}'. Valid kinds are: {valid}. Defaulting to 'span'."
        )
        validated_kind = SpanKind.SPAN

    def decorator(func: F) -> F:
        span_name = name or func.__name__

        if inspect.isasyncgenfunction(func):

            @functools.wraps(func)
            async def async_gen_wrapper(*args: Any, **kwargs: Any) -> Any:
                span, span_ctx, gen = _start_generator_span(
                    span_name,
                    validated_kind,
                    metadata,
                    tags,
                    args,
                    kwargs,
                    func,
                    capture_input,
                    session_id,
                    user_id,
                )
                collected: list[Any] = []
                try:
                    sent: Any = None
                    pending_exc: BaseException | None = None
                    while True:
                        token = otel_context.attach(span_ctx)
                        try:
                            if pending_exc is not None:
                                exc = pending_exc
                                pending_exc = None
                                item = await gen.athrow(exc)
                            else:
                                item = await gen.asend(sent)
                        except StopAsyncIteration:
                            break
                        finally:
                            otel_context.detach(token)

                        collected.append(item)
                        try:
                            sent = yield item
                        except GeneratorExit:
                            raise
                        except BaseException as exc:
                            pending_exc = exc

                    if capture_output and collected:
                        _set_output(span, collected)
                except GeneratorExit:
                    raise
                except Exception as e:
                    _record_span_error(span, e)
                    raise
                finally:
                    try:
                        aclose_fn = getattr(gen, "aclose", None)
                        if callable(aclose_fn):
                            token = otel_context.attach(span_ctx)
                            try:
                                await aclose_fn()
                            except Exception as e:
                                _record_span_error(span, e)
                                raise
                            finally:
                                otel_context.detach(token)
                    finally:
                        span.end()

            return async_gen_wrapper  # type: ignore[return-value]

        elif inspect.isgeneratorfunction(func):

            @functools.wraps(func)
            def sync_gen_wrapper(*args: Any, **kwargs: Any) -> Any:
                span, _, gen = _start_generator_span(
                    span_name,
                    validated_kind,
                    metadata,
                    tags,
                    args,
                    kwargs,
                    func,
                    capture_input,
                    session_id,
                    user_id,
                )
                yield from _wrap_sync_generator(gen, span, capture_output)

            return sync_gen_wrapper  # type: ignore[return-value]

        elif inspect.iscoroutinefunction(func):

            @functools.wraps(func)
            async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
                _ensure_initialized()
                tracer = trace.get_tracer(TRACEROOT_TRACER_NAME, SDK_VERSION)
                with tracer.start_as_current_span(span_name) as span:
                    _set_span_attributes(
                        span,
                        validated_kind,
                        metadata,
                        tags,
                        args,
                        kwargs,
                        func,
                        capture_input,
                        session_id,
                        user_id,
                    )
                    _set_source_context(span)

                    try:
                        result = await func(*args, **kwargs)
                        if capture_output and result is not None:
                            _set_output(span, result)
                        return result
                    except Exception as e:
                        span.set_status(Status(StatusCode.ERROR, str(e)))
                        span.record_exception(e)
                        raise

            return async_wrapper  # type: ignore[return-value]

        else:

            @functools.wraps(func)
            def sync_wrapper(*args: Any, **kwargs: Any) -> Any:
                _ensure_initialized()
                tracer = trace.get_tracer(TRACEROOT_TRACER_NAME, SDK_VERSION)
                with tracer.start_as_current_span(span_name) as span:
                    _set_span_attributes(
                        span,
                        validated_kind,
                        metadata,
                        tags,
                        args,
                        kwargs,
                        func,
                        capture_input,
                        session_id,
                        user_id,
                    )
                    _set_source_context(span)

                    try:
                        result = func(*args, **kwargs)
                        if capture_output and result is not None:
                            _set_output(span, result)
                        return result
                    except Exception as e:
                        span.set_status(Status(StatusCode.ERROR, str(e)))
                        span.record_exception(e)
                        raise

            return sync_wrapper  # type: ignore[return-value]

    return decorator


def _wrap_sync_generator(
    gen: Any,
    span: trace.Span,
    capture_output: bool,
) -> Any:
    """Yield items from a sync generator, keeping the span open and active per step."""
    collected: list[Any] = []
    span_ctx = trace.set_span_in_context(span)
    try:
        sent: Any = None
        pending_exc: BaseException | None = None
        while True:
            token = otel_context.attach(span_ctx)
            try:
                if pending_exc is not None:
                    exc = pending_exc
                    pending_exc = None
                    item = gen.throw(exc)
                else:
                    item = gen.send(sent)
            except StopIteration:
                break
            finally:
                otel_context.detach(token)

            collected.append(item)
            try:
                sent = yield item
            except GeneratorExit:
                raise
            except BaseException as exc:
                pending_exc = exc

        if capture_output and collected:
            _set_output(span, collected)
    except GeneratorExit:
        raise
    except Exception as e:
        _record_span_error(span, e)
        raise
    finally:
        try:
            close_fn = getattr(gen, "close", None)
            if callable(close_fn):
                token = otel_context.attach(span_ctx)
                try:
                    close_fn()
                except Exception as e:
                    _record_span_error(span, e)
                    raise
                finally:
                    otel_context.detach(token)
        finally:
            span.end()


def _record_span_error(span: trace.Span, exc: Exception) -> None:
    """Mark a span as errored and attach the exception event."""
    span.set_status(Status(StatusCode.ERROR, str(exc)))
    span.record_exception(exc)


def _start_generator_span(
    span_name: str,
    validated_kind: SpanKind,
    metadata: dict[str, Any] | None,
    tags: list[str] | None,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    func: Callable[..., Any],
    capture_input: bool,
    session_id: str | None,
    user_id: str | None,
) -> tuple[trace.Span, otel_context.Context, Any]:
    """Start a generator span, populate attributes, and instantiate the inner generator."""
    _ensure_initialized()
    tracer = trace.get_tracer(TRACEROOT_TRACER_NAME, SDK_VERSION)
    span = tracer.start_span(span_name)
    span_ctx = trace.set_span_in_context(span)
    try:
        _set_span_attributes(
            span,
            validated_kind,
            metadata,
            tags,
            args,
            kwargs,
            func,
            capture_input,
            session_id,
            user_id,
        )
        _set_source_context(span)
        token = otel_context.attach(span_ctx)
        try:
            gen = func(*args, **kwargs)
        finally:
            otel_context.detach(token)
    except Exception as e:
        _record_span_error(span, e)
        span.end()
        raise
    return span, span_ctx, gen


def _set_source_context(span: trace.Span) -> None:
    """Set source location attributes on span.

    Git repo/ref are now stamped on every recording span by the
    TracerootSpanProcessor (constructor-injected), so this function only
    handles the per-call source file/line/function context.
    """
    source = capture_source_location()
    if source.get("git_source_file"):
        span.set_attribute(SpanAttributes.GIT_SOURCE_FILE, source["git_source_file"])
    if source.get("git_source_line"):
        span.set_attribute(SpanAttributes.GIT_SOURCE_LINE, source["git_source_line"])
    if source.get("git_source_function"):
        span.set_attribute(SpanAttributes.GIT_SOURCE_FUNCTION, source["git_source_function"])


def _set_span_attributes(
    span: trace.Span,
    span_kind: SpanKind,
    metadata: dict[str, Any] | None,
    tags: list[str] | None,
    args: tuple,
    kwargs: dict,
    func: Callable,
    capture_input: bool,
    session_id: str | None = None,
    user_id: str | None = None,
) -> None:
    """Set attributes on an OpenTelemetry span."""
    # Set span kind
    span.set_attribute(SpanAttributes.SPAN_TYPE, span_kind)

    # Set session/user ID if provided directly on the decorator
    if session_id:
        span.set_attribute(SpanAttributes.TRACE_SESSION_ID, session_id)
    if user_id:
        span.set_attribute(SpanAttributes.TRACE_USER_ID, user_id)

    # Set attributes from OpenInference context (session_id, user_id, etc.)
    try:
        for key, value in get_attributes_from_context():
            span.set_attribute(key, value)
    except Exception as e:
        logger.debug(f"Failed to get context attributes: {e}")

    # Set input if capturing
    if capture_input:
        try:
            input_data = _capture_args(args, kwargs, func)
            set_span_attribute(span, SpanAttributes.SPAN_INPUT, input_data)
        except Exception as e:
            logger.debug(f"Failed to capture input: {e}")

    # Set metadata
    if metadata:
        set_span_attribute(span, SpanAttributes.SPAN_METADATA, metadata)

    # Set tags
    if tags:
        span.set_attribute(SpanAttributes.SPAN_TAGS, tags)


def _set_output(span: trace.Span, result: Any) -> None:
    """Set output attribute on span."""
    _record_finish_reason(span, result)
    try:
        output_data = serialize_value(result)
        set_span_attribute(span, SpanAttributes.SPAN_OUTPUT, output_data)
    except Exception as e:
        logger.debug(f"Failed to capture output: {e}")


def _capture_args(args: tuple, kwargs: dict, func: Callable) -> dict[str, Any]:
    """Capture function arguments as a dictionary."""
    sig = inspect.signature(func)
    bound = sig.bind(*args, **kwargs)
    bound.apply_defaults()
    # Filter out 'self' and 'cls' to avoid capturing instance/class references
    return {k: serialize_value(v) for k, v in bound.arguments.items() if k not in ("self", "cls")}
