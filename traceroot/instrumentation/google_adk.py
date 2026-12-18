"""Google ADK instrumentation: OpenInference's, plus the ADK 2.x workflow/node spans it drops.

ADK 2.x opens ``invoke_workflow`` / ``invoke_node`` spans -- and nothing else -- via
``node_tracing.tracer``, bound at import time from ``telemetry.tracing.tracer``. OpenInference
(<= 0.1.28 at least) swaps the latter for a proxy that swallows those names, so if ``node_tracing``
is imported after instrumentation the spans are dropped; if before, they lack
``openinference.span.kind`` and session context. Rebinding ``node_tracing.tracer`` to an
OpenInference tracer emits them once, as CHAIN spans, whatever the import order; uninstrument()
rebinds it to ADK's own tracer.

ADK records each model call on its ``call_llm`` span, with the response's usage, and the model
class's client may record the same call again inside it: Anthropic's SDK always does, OpenAI's does
through LiteLLM with the OPENAI integration. So the model class's own steps are marked with
mark_recorded_by. Only those, and only when ADK's LLM flow calls the model: ADK runs the model
callbacks inside ``call_llm`` too, and the caller's code runs between the steps of a stream, and a
model call made there, or by a plugin or a FallbackModel, is not the one ``call_llm`` records. The client span had the cache breakdown. OpenInference does not copy it
onto ``call_llm``, and ADK only does from 2.3 (reads) and 2.8 (writes), so it is copied from ADK's
response.
"""

from __future__ import annotations

import importlib.metadata
import logging
import re
import sys
from collections.abc import AsyncIterator, Callable
from typing import TYPE_CHECKING, Any

from openinference.instrumentation import OITracer, TraceConfig
from openinference.instrumentation.google_adk import GoogleADKInstrumentor as _OIInstrumentor
from openinference.semconv.trace import OpenInferenceSpanKindValues
from opentelemetry import trace as trace_api
from wrapt import register_post_import_hook, wrap_function_wrapper

from traceroot.constants import SDK_VERSION
from traceroot.transport.span_processor import (
    ANTHROPIC_CLIENT_SCOPES,
    GOOGLE_GENAI_CLIENT_SCOPES,
    OPENAI_CLIENT_SCOPES,
    mark_recorded_by,
)

if TYPE_CHECKING:
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.trace import Span

logger = logging.getLogger(__name__)

_OI_SCOPE = "openinference.instrumentation.google_adk"
# The package of ADK's LLM flows, which make the model call call_llm records.
_FLOW_PACKAGE = "google.adk.flows."
# ADK puts Anthropic's cache reads, and LiteLLM's cached prompt tokens, in cached_content_token_count,
# and Anthropic's cache writes in cache_creation_input_tokens. Both are part of the prompt count.
_CACHE_USAGE = (
    ("cached_content_token_count", "llm.token_count.prompt_details.cache_read"),
    ("cache_creation_input_tokens", "llm.token_count.prompt_details.cache_write"),
)
# Model classes whose responses carry the call's usage, which ADK puts on call_llm, and the first
# ADK release where they carry all of it (2.0 is the oldest checked). Subclasses that do not
# override the method (Claude) are covered; a model of the user's own may report no usage, and its
# client span is then the only record of the tokens. Before 2.8 AnthropicLlm reports Anthropic's
# input_tokens as the prompt, without the cache reads and writes, so Anthropic's own span is the
# only record of those. Each class names the client scopes its calls go through: LiteLLM sends
# OpenAI's models through the OpenAI client.
_MODEL_CLASSES = (
    ("google.adk.models.google_llm", "Gemini", (2, 0), GOOGLE_GENAI_CLIENT_SCOPES),
    ("google.adk.models.anthropic_llm", "AnthropicLlm", (2, 8), ANTHROPIC_CLIENT_SCOPES),
    ("google.adk.models.lite_llm", "LiteLlm", (2, 0), OPENAI_CLIENT_SCOPES),
)


def _adk_version() -> tuple[int, int]:
    try:
        major, minor = re.findall(r"\d+", importlib.metadata.version("google-adk"))[:2]
        return int(major), int(minor)
    except Exception:
        return (0, 0)


class _NodeSpanTracer:
    """Stands in for ``node_tracing.tracer``: every span opened through it is a CHAIN span."""

    def __init__(self, oi_tracer: OITracer) -> None:
        self._oi_tracer = oi_tracer

    def start_as_current_span(self, *args: Any, **kwargs: Any) -> Any:
        return self._oi_tracer.start_as_current_span(
            *args, openinference_span_kind=OpenInferenceSpanKindValues.CHAIN, **kwargs
        )


def _called_by_adk_flow() -> bool:
    """Whether ADK's LLM flow called the model method (skipping wrapt's own frames, if any)."""
    frame = sys._getframe(2)
    while frame is not None and frame.f_globals.get("__name__", "").startswith("wrapt"):
        frame = frame.f_back
    return frame is not None and frame.f_globals.get("__name__", "").startswith(_FLOW_PACKAGE)


def _call_llm_span() -> Span | None:
    """OpenInference's call_llm span, if it is current: ADK's flow makes the model call in it."""
    span = trace_api.get_current_span()
    scope = getattr(span, "instrumentation_scope", None)
    if scope is None or scope.name != _OI_SCOPE or getattr(span, "name", None) != "call_llm":
        return None
    return span


def _generate_content_async(client_scopes: frozenset[str]) -> Callable[..., Any]:
    def wrapper(
        wrapped: Callable[..., Any], _instance: Any, args: Any, kwargs: Any
    ) -> AsyncIterator[Any]:
        span = None
        if GoogleADKInstrumentor._enabled and _called_by_adk_flow():
            span = _call_llm_span()
        return _marked_steps(wrapped(*args, **kwargs), span, client_scopes)

    return wrapper


def _record_cache_usage(span: Span, response: Any) -> None:
    # Runs in every ADK model call: a failure here only leaves the cache breakdown out.
    try:
        usage = getattr(response, "usage_metadata", None)
        for field, key in _CACHE_USAGE:
            value = getattr(usage, field, None)
            if isinstance(value, int) and value:
                span.set_attribute(key, value)
    except Exception:
        logger.debug("Could not record the cache usage of an ADK model call", exc_info=True)


async def _marked_steps(
    responses: AsyncIterator[Any], span: Span | None, client_scopes: frozenset[str]
) -> AsyncIterator[Any]:
    try:
        while True:
            with mark_recorded_by(span, client_scopes):
                try:
                    response = await responses.__anext__()
                except StopAsyncIteration:
                    return
            if span is not None:
                _record_cache_usage(span, response)
            yield response
    finally:
        if aclose := getattr(responses, "aclose", None):
            with mark_recorded_by(span, client_scopes):
                await aclose()


def _wrap_model_class(
    module: str, cls: str, client_scopes: frozenset[str]
) -> Callable[[Any], None]:
    def wrap(_module: Any) -> None:
        # Runs inside the application's import of the model's module, which must not fail.
        try:
            wrap_function_wrapper(
                module, f"{cls}.generate_content_async", _generate_content_async(client_scopes)
            )
        except Exception:
            logger.warning(
                "traceroot: could not wrap ADK's %s; its calls may be counted twice.",
                cls,
                exc_info=True,
            )

    return wrap


class GoogleADKInstrumentor:
    """OpenInference's GoogleADKInstrumentor, plus ADK 2.x workflow/node spans."""

    _hooked: bool = False
    _enabled: bool = False

    def instrument(self, tracer_provider: TracerProvider | None = None, **_kwargs: object) -> None:
        # A call_llm span from an instrumentor traceroot did not set up may not reach traceroot's
        # export, so the marking is on only when this call set OpenInference's up. The wrappers stay
        # once installed; uninstrument() turns them off.
        already = _OIInstrumentor().is_instrumented_by_opentelemetry
        _OIInstrumentor().instrument(tracer_provider=tracer_provider)
        if not already:
            GoogleADKInstrumentor._enabled = True
        if not GoogleADKInstrumentor._hooked:
            version = _adk_version()
            for module, cls, since, client_scopes in _MODEL_CLASSES:
                if version >= since:
                    register_post_import_hook(_wrap_model_class(module, cls, client_scopes), module)
            GoogleADKInstrumentor._hooked = True
        try:
            from google.adk.telemetry import node_tracing
        except ImportError:  # google-adk 1.x: no workflow runtime
            return
        if not isinstance(node_tracing.tracer, _NodeSpanTracer):
            oi_tracer = OITracer(
                trace_api.get_tracer(__name__, SDK_VERSION, tracer_provider), config=TraceConfig()
            )
            node_tracing.tracer = _NodeSpanTracer(oi_tracer)

    def uninstrument(self, **_kwargs: object) -> None:
        GoogleADKInstrumentor._enabled = False
        _OIInstrumentor().uninstrument()
        try:
            from google.adk.telemetry import node_tracing, tracing
        except ImportError:
            return
        if isinstance(node_tracing.tracer, _NodeSpanTracer):
            # Not the binding we replaced: that may be OpenInference's proxy, which uninstrument()
            # just retired. ADK's own tracer is what it restored to telemetry.tracing.
            node_tracing.tracer = tracing.tracer
