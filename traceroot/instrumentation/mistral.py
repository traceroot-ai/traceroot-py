"""Mistral integration: OpenInference's instrumentor, plus the prompt cache reads it leaves out.

Mistral reports the prompt tokens it served from its prompt cache as
``usage.prompt_tokens_details.cached_tokens``. OpenInference's Mistral instrumentor records the
prompt, completion and total counts but not that one, so a cache hit was priced as uncached input.
The instrumentor reads the usage of a response and of a stream through one function, which is
wrapped here to add the count as ``llm.token_count.prompt_details.cache_read``.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING, Any

from openinference.instrumentation.mistralai import MistralAIInstrumentor as _Inner
from openinference.semconv.trace import SpanAttributes
from wrapt import wrap_function_wrapper

if TYPE_CHECKING:
    from opentelemetry.sdk.trace import TracerProvider

logger = logging.getLogger(__name__)

_EXTRACTOR = "openinference.instrumentation.mistralai._response_attributes_extractor"
_CACHE_READ = SpanAttributes.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_READ


def _field(obj: Any, name: str) -> Any:
    # Response models (mistralai 2 keeps the field as an extra), or plain dicts.
    if isinstance(obj, dict):
        return obj.get(name)
    return getattr(obj, name, None)


def _cached_tokens(usage: Any) -> int | None:
    cached = _field(_field(usage, "prompt_tokens_details"), "cached_tokens")
    return cached if isinstance(cached, int) and not isinstance(cached, bool) else None


def _usage_attributes(
    wrapped: Callable[..., Iterator[tuple[str, Any]]], _instance: Any, args: Any, kwargs: Any
) -> Iterator[tuple[str, Any]]:
    recorded = False
    for key, value in wrapped(*args, **kwargs):
        recorded = recorded or key == _CACHE_READ
        yield key, value
    # A release of the instrumentor that records the count itself keeps its own.
    if recorded:
        return
    # Runs in every traced Mistral call: a failure here only leaves the count out.
    try:
        cached = _cached_tokens(args[0] if args else kwargs.get("usage"))
    except Exception:
        logger.debug("Could not read the cached prompt tokens of a Mistral call", exc_info=True)
        return
    if cached is not None:
        yield _CACHE_READ, cached


class MistralAIInstrumentor:
    """Installs OpenInference's MistralAIInstrumentor and records Mistral's cached prompt tokens."""

    _hooked: bool = False

    @property
    def openinference(self) -> _Inner:
        """The instrumentor that patches Mistral, which knows whether it did."""
        return _Inner()

    def instrument(self, tracer_provider: TracerProvider | None = None, **kwargs: Any) -> None:
        _Inner().instrument(tracer_provider=tracer_provider, **kwargs)
        if MistralAIInstrumentor._hooked:
            return
        try:
            wrap_function_wrapper(
                _EXTRACTOR, "_get_attributes_from_completion_usage", _usage_attributes
            )
        except Exception:
            logger.warning(
                "traceroot: could not record Mistral's cached prompt tokens; "
                "calls that read Mistral's prompt cache are priced as uncached input.",
                exc_info=True,
            )
            return
        MistralAIInstrumentor._hooked = True

    def uninstrument(self, **_kwargs: object) -> None:
        _Inner().uninstrument()
