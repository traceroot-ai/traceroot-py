"""Adapter instrumentors for integrations that don't fit the standard OpenInference pattern.

Each class exposes a uniform .instrument(tracer_provider=...) interface so the
registry can treat every integration identically via InstrumentorEntry.
"""

from __future__ import annotations

import functools
import logging
from collections.abc import Callable
from contextvars import ContextVar
from importlib.metadata import version
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from opentelemetry.sdk.trace import TracerProvider

logger = logging.getLogger(__name__)


class AutogenInstrumentor:
    """Traces AG2: OpenInference before 1.0, AG2's own TelemetryMiddleware from 1.0.

    AG2 1.0 removed the ``autogen`` module the OpenInference instrumentors patch, and
    they refuse ag2>=1.0. AG2 1.x ships TelemetryMiddleware (OTel GenAI semconv spans:
    invoke_agent, chat, execute_tool), but every Agent must opt in through
    ``middleware=``. So on 1.x we wrap ``Agent.__init__`` to add one to each new agent.
    """

    _instrumented: bool = False
    _restore: Callable[[], None] | None = None

    def instrument(self, tracer_provider: TracerProvider | None = None, **_kwargs: object) -> None:
        if AutogenInstrumentor._instrumented:
            return
        if int(version("ag2").split(".")[0]) >= 1:
            AutogenInstrumentor._restore = _instrument_ag2(tracer_provider)
        else:
            from openinference.instrumentation.autogen import AutogenInstrumentor as _Inner

            _Inner().instrument()
        AutogenInstrumentor._instrumented = True

    def uninstrument(self, **_kwargs: object) -> None:
        if AutogenInstrumentor._restore is not None:
            AutogenInstrumentor._restore()
            AutogenInstrumentor._restore = None
        AutogenInstrumentor._instrumented = False


def _instrument_ag2(tracer_provider: TracerProvider | None) -> Callable[[], None]:
    """Add TelemetryMiddleware to every new AG2 Agent; return a function that undoes it."""
    from ag2 import Agent
    from ag2.middleware import BaseMiddleware, TelemetryMiddleware
    from openinference.instrumentation import TraceConfig

    # The latest turn built with a TelemetryMiddleware of the user's, and that middleware.
    user_telemetry: ContextVar[tuple[object, TelemetryMiddleware]] = ContextVar(
        "traceroot_ag2_user_telemetry"
    )

    # Cleared by uninstrument(): agents built before it keep their middleware, which then records
    # nothing.
    active = [True]

    class _AutoTelemetry(TelemetryMiddleware):
        def __call__(self, event: Any, context: Any) -> Any:
            if not active[0]:
                return BaseMiddleware(event, context)
            # AG2 builds a turn's middleware in this order, in one context: per-call and plugin
            # middleware, then the agent's own from last to first. So a TelemetryMiddleware passed
            # per call, or added to the agent after this one, was built just before it. If it
            # exports where this one does, two would record every span twice, so the user's
            # wins. One with its own provider (AG2's eval runner) is left alone.
            event_seen, theirs = user_telemetry.get((None, None))
            if event_seen is event and _same_span_processor(theirs, self):
                return BaseMiddleware(event, context)
            return super().__call__(event, context)

    original_call = TelemetryMiddleware.__call__
    original_init = Agent.__init__

    @functools.wraps(original_call)
    def call(self: TelemetryMiddleware, event: Any, context: Any) -> Any:
        if not isinstance(self, _AutoTelemetry):
            user_telemetry.set((event, self))
        return original_call(self, event, context)

    # AG2 records message content and tool arguments unless told not to; honour the same
    # OPENINFERENCE_HIDE_* settings the OpenInference integrations read.
    config = TraceConfig()
    capture_content = not (
        config.hide_inputs
        or config.hide_outputs
        or config.hide_input_messages
        or config.hide_output_messages
        or config.hide_input_text
        or config.hide_output_text
    )

    @functools.wraps(original_init)
    def init(self: Agent, *args: Any, **kwargs: Any) -> None:
        original_init(self, *args, **kwargs)
        try:
            # No model_name: AG2 then names the chat span after the model that answered, which
            # follows a per-call config= or a later change to agent.config.
            ours = _AutoTelemetry(
                tracer_provider=tracer_provider,
                agent_name=self.name,
                capture_content=capture_content,
            )
            # Already traced by the user's own, passed to the constructor, if it exports where
            # ours would.
            if any(
                isinstance(m, TelemetryMiddleware) and _same_span_processor(m, ours)
                for m in self._middleware
            ):
                return
            # Innermost, so each model request gets its own chat span with that request's usage:
            # middleware that calls the model twice in one turn (output validation, a retry)
            # would otherwise put both requests under one chat span holding only the last one's.
            self.add_middleware(ours)
        except Exception:
            logger.warning(
                "traceroot: could not add AG2 telemetry to agent %r", self.name, exc_info=True
            )

    TelemetryMiddleware.__call__ = call  # type: ignore[method-assign]
    Agent.__init__ = init  # type: ignore[method-assign]

    def restore() -> None:
        active[0] = False
        TelemetryMiddleware.__call__ = original_call  # type: ignore[method-assign]
        Agent.__init__ = original_init  # type: ignore[method-assign]

    return restore


def _same_span_processor(a: Any, b: Any) -> bool:
    """Whether two TelemetryMiddleware export through the same provider, assuming so if unsure."""

    def processor(middleware: Any) -> object | None:
        tracer = getattr(middleware, "_tracer", None)
        # A ProxyTracer, from before any provider was set, forwards to the global one.
        tracer = getattr(tracer, "_real_tracer", None) or tracer
        return getattr(tracer, "span_processor", None)

    mine, theirs = processor(a), processor(b)
    return mine is None or theirs is None or mine is theirs


class PydanticAIInstrumentor:
    """Installs OpenInferenceSpanProcessor and calls Agent.instrument_all().

    pydantic-ai emits native OTel GenAI semconv spans via its logfire integration.
    OpenInferenceSpanProcessor reshapes those into the OpenInference attribute
    schema that the traceroot backend understands.
    """

    _instrumented: bool = False

    def instrument(self, tracer_provider: TracerProvider | None = None, **_kwargs: object) -> None:
        if PydanticAIInstrumentor._instrumented:
            return
        from openinference.instrumentation.pydantic_ai import OpenInferenceSpanProcessor
        from pydantic_ai import Agent

        if tracer_provider is not None:
            tracer_provider.add_span_processor(OpenInferenceSpanProcessor())
        Agent.instrument_all()
        PydanticAIInstrumentor._instrumented = True

    def uninstrument(self, **_kwargs: object) -> None:
        PydanticAIInstrumentor._instrumented = False


class AgentFrameworkInstrumentor:
    """Installs AgentFrameworkToOpenInferenceProcessor and enables Agent Framework telemetry.

    Microsoft Agent Framework has built-in OpenTelemetry support but emits no spans
    until enable_instrumentation() is called. Once enabled, it records native OTel
    GenAI semconv spans on the global TracerProvider. AgentFrameworkToOpenInferenceProcessor
    reshapes those spans in place into the OpenInference attribute schema that the
    traceroot backend understands — so it must run before the export processor, which
    holds because TracerootSpanProcessor batches (exports off-thread) while this
    processor mutates synchronously in on_end.
    """

    _instrumented: bool = False

    def instrument(self, tracer_provider: TracerProvider | None = None, **_kwargs: object) -> None:
        if AgentFrameworkInstrumentor._instrumented:
            return
        from agent_framework.observability import enable_instrumentation
        from openinference.instrumentation.agent_framework import (
            AgentFrameworkToOpenInferenceProcessor,
        )

        if tracer_provider is not None:
            tracer_provider.add_span_processor(AgentFrameworkToOpenInferenceProcessor())
        # enable_sensitive_data=True captures prompt/response content, matching the
        # behavior of traceroot's other content-capturing integrations.
        enable_instrumentation(enable_sensitive_data=True)
        AgentFrameworkInstrumentor._instrumented = True

    def uninstrument(self, **_kwargs: object) -> None:
        AgentFrameworkInstrumentor._instrumented = False
