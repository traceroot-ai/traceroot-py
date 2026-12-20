"""LangChain integration: OpenInference's instrumentor, plus the model calls it records.

OpenInference creates LangChain spans from callbacks and never makes them current, so the code that
sends a request cannot find its LLM run through the OTel context. Tracer callbacks cannot tell it
either: on async paths they run in a copied context. And a chat model's stream methods are not
handed the run's manager. Every path does go through ``on_chat_model_start``, in the context the
model then runs in, so the runs are noted there. ``ChatAnthropic._create`` and ``_acreate``, which
send the request on every path, look them up. ChatOpenAI, ChatGroq, ChatGoogleGenerativeAI and the
Bedrock chat models have no such single method, so their generate and stream methods do; a stream
is marked only while its own code runs, never while the caller handles a chunk.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator, Callable, Iterator
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any
from uuid import UUID

from openinference.instrumentation.langchain import LangChainInstrumentor as _Inner
from wrapt import register_post_import_hook, wrap_function_wrapper

from traceroot.transport.span_processor import (
    ANTHROPIC_CLIENT_SCOPES,
    BEDROCK_CLIENT_SCOPES,
    GOOGLE_GENAI_CLIENT_SCOPES,
    GROQ_CLIENT_SCOPES,
    OPENAI_CLIENT_SCOPES,
    mark_recorded_by,
)

if TYPE_CHECKING:
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.trace import Span

logger = logging.getLogger(__name__)

# Never reset: the callback manager gives no scope to do it in. Ids, not spans, so that nothing
# outlives its run, and a finished run is simply no longer found.
_llm_run_ids: ContextVar[tuple[UUID, ...]] = ContextVar("traceroot_llm_run_ids", default=())


def _on_chat_model_start(
    wrapped: Callable[..., Any], _instance: Any, args: Any, kwargs: Any
) -> Any:
    run_managers = wrapped(*args, **kwargs)
    # Runs in every LangChain chat model call: a failure here only skips the deduplication.
    try:
        _llm_run_ids.set(tuple(manager.run_id for manager in run_managers))
    except Exception:
        logger.debug("Could not note the LLM runs of a chat model call", exc_info=True)
    return run_managers


async def _aon_chat_model_start(
    wrapped: Callable[..., Any], _instance: Any, args: Any, kwargs: Any
) -> Any:
    run_managers = await wrapped(*args, **kwargs)
    try:
        _llm_run_ids.set(tuple(manager.run_id for manager in run_managers))
    except Exception:
        logger.debug("Could not note the LLM runs of a chat model call", exc_info=True)
    return run_managers


def _llm_span() -> Span | None:
    """The span of the LLM run the current model call belongs to, while it is open."""
    try:
        instrumentor = _Inner()
        if not instrumentor.is_instrumented_by_opentelemetry:
            return None
        spans = (instrumentor.get_span(run_id) for run_id in _llm_run_ids.get())
        return next((span for span in spans if span is not None), None)
    except Exception:
        logger.debug("Could not find the span of a ChatAnthropic call", exc_info=True)
        return None


# With stream_usage=False, a stream's token counts are only on Anthropic's span, so keep that span.
# Only the model's setting is checked: a stream_usage argument given to one call doesn't reach here.
def _create(wrapped: Callable[..., Any], _instance: Any, args: Any, kwargs: Any) -> Any:
    if args[0].get("stream") and _instance.stream_usage is False:
        return wrapped(*args, **kwargs)
    with mark_recorded_by(_llm_span(), ANTHROPIC_CLIENT_SCOPES):
        return wrapped(*args, **kwargs)


async def _acreate(wrapped: Callable[..., Any], _instance: Any, args: Any, kwargs: Any) -> Any:
    if args[0].get("stream") and _instance.stream_usage is False:
        return await wrapped(*args, **kwargs)
    with mark_recorded_by(_llm_span(), ANTHROPIC_CLIENT_SCOPES):
        return await wrapped(*args, **kwargs)


def _wrap_chat_anthropic(_module: Any) -> None:
    # Runs inside the application's import of langchain_anthropic, which must not fail because of it.
    try:
        module = "langchain_anthropic.chat_models"
        wrap_function_wrapper(module, "ChatAnthropic._create", _create)
        wrap_function_wrapper(module, "ChatAnthropic._acreate", _acreate)
    except Exception:
        logger.warning(
            "traceroot: could not wrap ChatAnthropic; its calls may be counted twice. "
            "Set ANTHROPIC_OPEN_TELEMETRY=false before creating Anthropic clients to avoid that.",
            exc_info=True,
        )


def _marked_steps(
    chunks: Iterator[Any], span: Span | None, client_scopes: frozenset[str]
) -> Iterator[Any]:
    try:
        while True:
            with mark_recorded_by(span, client_scopes):
                try:
                    chunk = next(chunks)
                except StopIteration:
                    return
            yield chunk
    finally:
        if close := getattr(chunks, "close", None):
            with mark_recorded_by(span, client_scopes):
                close()


async def _amarked_steps(
    chunks: AsyncIterator[Any], span: Span | None, client_scopes: frozenset[str]
) -> AsyncIterator[Any]:
    try:
        while True:
            with mark_recorded_by(span, client_scopes):
                try:
                    chunk = await chunks.__anext__()
                except StopAsyncIteration:
                    return
            yield chunk
    finally:
        if aclose := getattr(chunks, "aclose", None):
            with mark_recorded_by(span, client_scopes):
                await aclose()


def _model_call_span(args: Any, kwargs: Any) -> Span | None:
    """The LLM run's span for a chat model method called with one of this context's chat runs."""
    # A method called with another run belongs to it: GoogleGenerativeAI, a text LLM, calls its inner
    # ChatGoogleGenerativeAI with its own run, which on_chat_model_start never saw. That call is left
    # unmarked: a text LLM's span may carry no usage (GoogleGenerativeAI drops it from stream chunks),
    # and its client span is then the only record.
    run_manager = kwargs.get("run_manager", args[2] if len(args) > 2 else None)
    run_id = getattr(run_manager, "run_id", None)
    if run_id is None:
        return _llm_span()
    if run_id not in _llm_run_ids.get():
        return None
    # The call's own run, not the first of a batch: each batch item may be sampled differently.
    try:
        instrumentor = _Inner()
        return (
            instrumentor.get_span(run_id) if instrumentor.is_instrumented_by_opentelemetry else None
        )
    except Exception:
        logger.debug("Could not find the span of a chat model call", exc_info=True)
        return None


def _wrap_chat_model(
    module: str,
    cls: str,
    provider: str,
    client_scopes: frozenset[str],
    *,
    streams_report_usage: bool = True,
) -> Callable[[Any], None]:
    """Marks the model's calls; with streams_report_usage=False, only those that do not stream."""

    # Only the model's own client: another client's call in the block (a request hook's) is its own.
    def span_for(instance: Any, args: Any, kwargs: Any) -> Span | None:
        if not streams_report_usage and getattr(instance, "streaming", False):
            return None
        return _model_call_span(args, kwargs)

    def generate(wrapped: Callable[..., Any], instance: Any, args: Any, kwargs: Any) -> Any:
        with mark_recorded_by(span_for(instance, args, kwargs), client_scopes):
            return wrapped(*args, **kwargs)

    async def agenerate(wrapped: Callable[..., Any], instance: Any, args: Any, kwargs: Any) -> Any:
        with mark_recorded_by(span_for(instance, args, kwargs), client_scopes):
            return await wrapped(*args, **kwargs)

    def stream(wrapped: Callable[..., Any], _instance: Any, args: Any, kwargs: Any) -> Any:
        span = _model_call_span(args, kwargs)
        return _marked_steps(wrapped(*args, **kwargs), span, client_scopes)

    def astream(wrapped: Callable[..., Any], _instance: Any, args: Any, kwargs: Any) -> Any:
        span = _model_call_span(args, kwargs)
        return _amarked_steps(wrapped(*args, **kwargs), span, client_scopes)

    def wrap(_module: Any) -> None:
        # Runs inside the application's import of the model's package, which must not fail.
        try:
            wrap_function_wrapper(module, f"{cls}._generate", generate)
            wrap_function_wrapper(module, f"{cls}._agenerate", agenerate)
            if streams_report_usage:
                wrap_function_wrapper(module, f"{cls}._stream", stream)
                wrap_function_wrapper(module, f"{cls}._astream", astream)
        except Exception:
            logger.warning(
                "traceroot: could not wrap %s; with the %s integration also enabled, its calls "
                "may be counted twice.",
                cls,
                provider,
                exc_info=True,
            )

    return wrap


# BaseChatOpenAI covers ChatOpenAI, AzureChatOpenAI and the other OpenAI-compatible models built on it.
_wrap_chat_openai = _wrap_chat_model(
    "langchain_openai.chat_models.base", "BaseChatOpenAI", "OPENAI", OPENAI_CLIENT_SCOPES
)
_wrap_chat_groq = _wrap_chat_model(
    "langchain_groq.chat_models", "ChatGroq", "GROQ", GROQ_CLIENT_SCOPES
)
# langchain-google-genai sends requests through the google-genai SDK, which GOOGLE_GENAI traces.
_wrap_chat_google_genai = _wrap_chat_model(
    "langchain_google_genai.chat_models",
    "ChatGoogleGenerativeAI",
    "GOOGLE_GENAI",
    GOOGLE_GENAI_CLIENT_SCOPES,
)
# langchain-aws calls Bedrock through boto3, which BEDROCK traces: ChatBedrockConverse uses Converse,
# ChatBedrock InvokeModel. ChatBedrock's streams carry usage only for some providers (no closing
# metrics chunk for Cohere or Titan, for example), so its streamed calls keep the Bedrock span.
_wrap_chat_bedrock_converse = _wrap_chat_model(
    "langchain_aws.chat_models.bedrock_converse",
    "ChatBedrockConverse",
    "BEDROCK",
    BEDROCK_CLIENT_SCOPES,
)
_wrap_chat_bedrock = _wrap_chat_model(
    "langchain_aws.chat_models.bedrock",
    "ChatBedrock",
    "BEDROCK",
    BEDROCK_CLIENT_SCOPES,
    streams_report_usage=False,
)


class LangChainInstrumentor:
    """Installs OpenInference's LangChainInstrumentor and wraps chat models, now or once imported."""

    _hooked: bool = False

    def instrument(self, tracer_provider: TracerProvider | None = None, **kwargs: Any) -> None:
        _Inner().instrument(tracer_provider=tracer_provider, **kwargs)
        if LangChainInstrumentor._hooked:
            return
        module = "langchain_core.callbacks.manager"
        wrap_function_wrapper(module, "CallbackManager.on_chat_model_start", _on_chat_model_start)
        wrap_function_wrapper(
            module, "AsyncCallbackManager.on_chat_model_start", _aon_chat_model_start
        )
        register_post_import_hook(_wrap_chat_anthropic, "langchain_anthropic")
        register_post_import_hook(_wrap_chat_openai, "langchain_openai")
        register_post_import_hook(_wrap_chat_groq, "langchain_groq")
        register_post_import_hook(_wrap_chat_google_genai, "langchain_google_genai")
        register_post_import_hook(_wrap_chat_bedrock_converse, "langchain_aws")
        register_post_import_hook(_wrap_chat_bedrock, "langchain_aws")
        LangChainInstrumentor._hooked = True

    def uninstrument(self, **_kwargs: object) -> None:
        _Inner().uninstrument()
