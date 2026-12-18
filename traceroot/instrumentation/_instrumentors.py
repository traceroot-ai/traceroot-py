"""Adapter instrumentors for integrations that don't fit the standard OpenInference pattern.

Each class exposes a uniform .instrument(tracer_provider=...) interface so the
registry can treat every integration identically via InstrumentorEntry.
"""

from __future__ import annotations

import functools
import logging
from typing import TYPE_CHECKING, Any

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from opentelemetry.sdk.trace import TracerProvider


class AutogenInstrumentor:
    """Wraps openinference AutogenInstrumentor, which does not accept tracer_provider."""

    _instrumented: bool = False

    def instrument(self, tracer_provider: TracerProvider | None = None, **_kwargs: object) -> None:
        if AutogenInstrumentor._instrumented:
            return
        from openinference.instrumentation.autogen import AutogenInstrumentor as _Inner

        _Inner().instrument()
        AutogenInstrumentor._instrumented = True

    def uninstrument(self, **_kwargs: object) -> None:
        AutogenInstrumentor._instrumented = False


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


_DSPY_SCOPE = "openinference.instrumentation.dspy"


class DSPyInstrumentor:
    """Runs OpenInference's DSPy instrumentation and puts each LM call's token usage on its span.

    OpenInference's LM span carries the model, prompt and reply but no usage, so ingest estimates
    the tokens from the text. From DSPy 3.0, every LM call ends with ``BaseLM.update_history``,
    whose entry holds the usage, while that span is current. DSPy 2.6 has no such method, so its
    spans keep the estimate.
    """

    _instrumented: bool = False
    _original: Any = None

    def instrument(self, tracer_provider: TracerProvider | None = None, **_kwargs: object) -> None:
        if DSPyInstrumentor._instrumented:
            return
        from dspy.clients.base_lm import BaseLM
        from openinference.instrumentation.dspy import DSPyInstrumentor as _Inner

        _Inner().instrument(tracer_provider=tracer_provider)
        original = getattr(BaseLM, "update_history", None)
        if original is not None:

            @functools.wraps(original)
            def update_history(lm: Any, entry: Any, *args: Any, **kwargs: Any) -> Any:
                try:
                    _record_dspy_usage(entry.get("usage"))
                except Exception:
                    logger.debug("traceroot: could not record DSPy usage", exc_info=True)
                return original(lm, entry, *args, **kwargs)

            BaseLM.update_history = update_history
        DSPyInstrumentor._original = original
        DSPyInstrumentor._instrumented = True

    def uninstrument(self, **_kwargs: object) -> None:
        if not DSPyInstrumentor._instrumented:
            return
        from dspy.clients.base_lm import BaseLM
        from openinference.instrumentation.dspy import DSPyInstrumentor as _Inner

        if DSPyInstrumentor._original is not None:
            BaseLM.update_history = DSPyInstrumentor._original
        _Inner().uninstrument()
        DSPyInstrumentor._instrumented = False


def _record_dspy_usage(usage: Any) -> None:
    from opentelemetry import trace

    span = trace.get_current_span()
    scope = getattr(span, "instrumentation_scope", None)
    # OpenInference opens an LM span for dspy.LM only; a custom LM runs inside the adapter's span.
    if (
        not span.is_recording()
        or scope is None
        or scope.name != _DSPY_SCOPE
        or span.attributes.get("openinference.span.kind") != "LLM"
    ):
        return
    if "llm.token_count.prompt" in span.attributes:
        # The call's OpenAI client spans already moved their usage here (see the span processor),
        # summed over every request; DSPy's history holds the last response's only.
        return
    if usage == {}:
        # DSPy clears the usage of an answer from its cache, which made no request. Zero counts
        # also keep ingest from estimating tokens from the text.
        span.set_attributes({"llm.token_count.prompt": 0, "llm.token_count.completion": 0})
        return
    if not usage:
        return
    # Chat Completions names, then the Responses API's (an LM with model_type="responses").
    prompt = _field(usage, "prompt_tokens", "input_tokens")
    completion = _field(usage, "completion_tokens", "output_tokens")
    if prompt is None or completion is None:
        # DSPy 3.5 keeps only the total in its history; a total alone cannot be priced.
        return
    prompt_details = _field(usage, "prompt_tokens_details", "input_tokens_details")
    counts = {
        "llm.token_count.prompt": prompt,
        "llm.token_count.completion": completion,
        "llm.token_count.total": _field(usage, "total_tokens"),
        "llm.token_count.prompt_details.cache_read": _field(prompt_details, "cached_tokens"),
        # LiteLLM reports Anthropic's cache writes here.
        "llm.token_count.prompt_details.cache_write": _field(usage, "cache_creation_input_tokens"),
    }
    span.set_attributes(
        {
            key: int(value)
            for key, value in counts.items()
            if isinstance(value, (int, float)) and not isinstance(value, bool)
        }
    )


def _field(obj: Any, *names: str) -> Any:
    for name in names:
        value = obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)
        if value is not None:
            return value
    return None
