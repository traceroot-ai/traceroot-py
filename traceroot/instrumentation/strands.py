"""Strands Agents integration: OpenInference's processor, plus what its spans lack for traceroot.

Strands always emits native OTel GenAI spans on the global TracerProvider, with the messages in span
events that the traceroot backend does not read. OpenInference's processor reshapes them. It is run
on the copy that traceroot exports, so other exporters on the provider still get Strands' own spans.

Strands records each model call on a ``chat`` span. The provider's client can record the same call:
Anthropic's SDK on its own, Mistral's if ``MISTRAL_SDK_TELEMETRY`` asks it to, and any of them with
its integration (e.g. ``Integration.OPENAI``) on too. Strands reads every reply through
``process_stream``, whose last event has the usage. The provider's span is left out once Strands has
that, and kept when the stream is stopped before.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator, Callable
from contextlib import suppress
from contextvars import copy_context
from functools import partial
from typing import TYPE_CHECKING, Any
from weakref import WeakSet

from openinference.instrumentation import get_attributes_from_context
from openinference.instrumentation.strands_agents import StrandsAgentsToOpenInferenceProcessor
from opentelemetry import trace
from opentelemetry.sdk.trace import ConcurrentMultiSpanProcessor
from wrapt import register_post_import_hook, wrap_function_wrapper

from traceroot.transport.span_processor import (
    ANTHROPIC_SCOPE,
    HeldSpans,
    convert_spans,
    mark_recorded_by,
)

if TYPE_CHECKING:
    from opentelemetry.context import Context
    from opentelemetry.sdk.trace import ReadableSpan, SpanProcessor, TracerProvider
    from opentelemetry.trace import Span

logger = logging.getLogger(__name__)

_STRANDS_SCOPE = "strands.telemetry.tracer"
_OI_CACHE_READ = "llm.token_count.prompt_details.cache_read"
_PROVIDER_SCOPES = (ANTHROPIC_SCOPE, "mistralai_sdk_tracer", "openinference.instrumentation")


class _StrandsProcessor(StrandsAgentsToOpenInferenceProcessor):
    """OpenInference's processor, plus the ``using_attributes`` context it does not read."""

    def on_start(self, span: Span, parent_context: Context | None = None) -> None:
        super().on_start(span, parent_context)
        span.set_attributes(dict(get_attributes_from_context()))

    def on_end(self, span: ReadableSpan) -> None:
        attributes = span.attributes
        if "gen_ai.usage.input_tokens" in attributes and not attributes.get(
            "gen_ai.usage.total_tokens"
        ):
            # OpenInference takes a missing total to mean that the input excludes cached tokens.
            total = attributes["gen_ai.usage.input_tokens"]
            total += attributes.get("gen_ai.usage.output_tokens", 0)
            span._attributes = {**attributes, "gen_ai.usage.total_tokens": total}
        metadata = attributes.get("metadata")
        super().on_end(span)
        # OpenInference replaces it with a copy of the span's leftover attributes.
        converted = {k: v for k, v in span.attributes.items() if k != "metadata"}
        span._attributes = converted if metadata is None else {**converted, "metadata": metadata}


# The chat spans whose model call has begun. Each has one.
_started: WeakSet[Span] = WeakSet()


def _process_stream(wrapped: Callable[..., Any], _instance: Any, args: Any, kwargs: Any) -> Any:
    events = wrapped(*args, **kwargs)
    if not StrandsInstrumentor._instrumented:
        return events
    span = trace.get_current_span()
    scope = getattr(span, "instrumentation_scope", None)
    if scope is None or scope.name != _STRANDS_SCOPE or span.name != "chat" or span in _started:
        # Not an agent's model call, e.g. a conversation being summarized. The chat span is still
        # current while the application handles an event, and it can make such a call then.
        return events
    _started.add(span)
    return _hold_provider_spans(events, span)


def _recorded_tokens(stop_event: Any) -> int:
    # Runs inside the application's model call, which must not fail because of it.
    try:
        usage = stop_event["stop"][2]
        # A custom model can leave the total out.
        return usage.get("totalTokens") or usage["inputTokens"] + usage["outputTokens"]
    except Exception:
        logger.debug("traceroot: could not read Strands' token usage", exc_info=True)
        return 0


def _keep_cached_tokens(chat_span: Span, provider_span: ReadableSpan | None) -> None:
    # Strands' Mistral model does not report them. A count from Strands itself replaces this one.
    if provider_span is None or not chat_span.is_recording():
        return
    for key in ("gen_ai.usage.cache_read.input_tokens", _OI_CACHE_READ):
        if cached := provider_span.attributes.get(key):
            chat_span.set_attribute("gen_ai.usage.cache_read.input_tokens", cached)


async def _hold_provider_spans(events: AsyncIterator[Any], chat_span: Span) -> AsyncIterator[Any]:
    held = HeldSpans()
    recorded_tokens = 0
    try:
        while True:
            # Marked one event at a time: between events the application may make calls of its own.
            with mark_recorded_by(chat_span, _PROVIDER_SCOPES, held):
                try:
                    event = await anext(events)
                except StopAsyncIteration:
                    return
            yield event
            # Strands records the usage only if it is not stopped at this event.
            if "stop" in event:
                recorded_tokens = _recorded_tokens(event)
    finally:
        if held.started and not recorded_tokens and chat_span.is_recording():
            # Without a count, the backend would estimate one from the text.
            chat_span.set_attributes(
                {"gen_ai.usage.input_tokens": 0, "gen_ai.usage.output_tokens": 0}
            )
        _keep_cached_tokens(chat_span, held.settle(recorded_tokens))
        await events.aclose()


def _leave_request_scope(
    wrapped: Callable[..., Any], _instance: Any, args: Any, kwargs: Any
) -> None:
    # Strands reads each event in a task of its own, and a context variable can only be reset where
    # it was set. That task is over, and its variables with it.
    with suppress(ValueError):
        wrapped(*args, **kwargs)


def _wrap(module: str, name: str, wrapper: Callable[..., Any]) -> None:
    def hook(_module: Any) -> None:
        # Runs inside the application's import of the module, which must not fail because of it.
        try:
            wrap_function_wrapper(module, name, wrapper)
        except Exception:
            logger.warning("traceroot: could not wrap %s.%s", module, name, exc_info=True)

    register_post_import_hook(hook, module)


def _keep_context(multi: ConcurrentMultiSpanProcessor) -> None:
    """Run ``multi``'s processors in the caller's context, which its threads do not have."""
    if "_submit_and_await" in vars(multi):  # Done by an earlier instrument().
        return
    submit = multi._submit_and_await

    def submit_in_context(func: Callable[[SpanProcessor], Any], *args: Any, **kwargs: Any) -> None:
        submit(lambda processor: partial(copy_context().run, func(processor)), *args, **kwargs)

    multi._submit_and_await = submit_in_context


class StrandsInstrumentor:
    """Converts Strands' spans and wraps how it reads a model's reply, now or once imported."""

    _instrumented: bool = False
    _hooked: bool = False

    def instrument(self, tracer_provider: TracerProvider | None = None, **_kwargs: object) -> None:
        if StrandsInstrumentor._instrumented:
            return
        multi = getattr(tracer_provider, "_active_span_processor", None)
        if isinstance(multi, ConcurrentMultiSpanProcessor):
            _keep_context(multi)
        convert_spans(_STRANDS_SCOPE, _StrandsProcessor())
        StrandsInstrumentor._instrumented = True
        if StrandsInstrumentor._hooked:
            return
        # The agent calls it from _model_proxy since Strands 1.66, and from streaming before.
        _wrap("strands.event_loop.streaming", "process_stream", _process_stream)
        _wrap("strands.models._model_proxy", "process_stream", _process_stream)
        # A GeminiModel call raises without this when Integration.GOOGLE_GENAI is on too.
        _wrap(
            "openinference.instrumentation.google_genai._context",
            "CapturedRequestScope.__exit__",
            _leave_request_scope,
        )
        StrandsInstrumentor._hooked = True

    def uninstrument(self, **_kwargs: object) -> None:
        convert_spans(_STRANDS_SCOPE, None)
        StrandsInstrumentor._instrumented = False
