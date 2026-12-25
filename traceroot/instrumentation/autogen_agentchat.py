"""AutoGen AgentChat integration: OpenInference's instrumentor, plus the OpenAI calls it records.

OpenInference's AgentChat instrumentor records each call of AutoGen's OpenAI client as an LLM span.
With the OpenAI integration also on, the same request gets a second LLM span and its tokens are
counted twice. The wrappers here run inside the AgentChat span and mark the request as recorded.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncGenerator, Callable
from typing import TYPE_CHECKING, Any, ClassVar

from openinference.instrumentation.autogen_agentchat import AutogenAgentChatInstrumentor as _Inner
from opentelemetry import trace as otel_trace
from wrapt import wrap_function_wrapper

from traceroot.transport.span_processor import mark_recorded_by

if TYPE_CHECKING:
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.trace import Span

logger = logging.getLogger(__name__)

_AGENTCHAT_SCOPE = "openinference.instrumentation.autogen_agentchat"


def _llm_span() -> Span | None:
    """The AgentChat span of the model call being made, if there is one."""
    span = otel_trace.get_current_span()
    scope = getattr(span, "instrumentation_scope", None)
    return span if scope is not None and scope.name == _AGENTCHAT_SCOPE else None


async def _create(wrapped: Callable[..., Any], _instance: Any, args: Any, kwargs: Any) -> Any:
    with mark_recorded_by(_llm_span()):
        return await wrapped(*args, **kwargs)


async def _create_stream(
    wrapped: Callable[..., Any], _instance: Any, args: Any, kwargs: Any
) -> AsyncGenerator[Any, None]:
    stream = wrapped(*args, **kwargs)
    try:
        # The request is sent before the first item. Later items must not be marked: the application
        # runs between them, and its own OpenAI calls are not the recorded one.
        with mark_recorded_by(_llm_span()):
            try:
                item = await anext(stream)
            except StopAsyncIteration:
                return
        yield item
        async for item in stream:
            yield item
    finally:
        await stream.aclose()


class AutogenAgentChatInstrumentor:
    """Wraps AutoGen's OpenAI client, then installs OpenInference's AgentChat instrumentor."""

    # Methods wrapped so far. They stay wrapped, so a retry only wraps the ones that failed.
    _wrapped: ClassVar[set[str]] = set()

    def instrument(self, tracer_provider: TracerProvider | None = None, **kwargs: Any) -> None:
        # First, so that OpenInference's wrappers go around these and their span is current here.
        if not _Inner().is_instrumented_by_opentelemetry:
            self._wrap_openai_client()
        _Inner().instrument(tracer_provider=tracer_provider, **kwargs)

    def _wrap_openai_client(self) -> None:
        module = "autogen_ext.models.openai._openai_client"
        for method, wrapper in (("create", _create), ("create_stream", _create_stream)):
            if method in self._wrapped:
                continue
            try:
                wrap_function_wrapper(module, f"BaseOpenAIChatCompletionClient.{method}", wrapper)
            except ImportError:  # autogen-ext or openai is not installed: no calls to mark
                return
            except Exception:
                logger.warning(
                    "traceroot: could not wrap %s of AutoGen's OpenAI client; with the OpenAI "
                    "integration also enabled, its calls may be counted twice.",
                    method,
                    exc_info=True,
                )
            else:
                self._wrapped.add(method)

    def uninstrument(self, **_kwargs: object) -> None:
        _Inner().uninstrument()
