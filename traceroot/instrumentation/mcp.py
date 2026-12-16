"""MCP instrumentation: a tool span per client tool call, with trace context carried to the server.

Each ``tools/call`` a client makes becomes one TOOL span holding the tool name, its arguments
and its result. Tool spans the server records then nest under it, so an agent and the MCP
servers it calls share one trace when both processes use traceroot.

The two MCP majors need different help to carry the trace context:

- mcp 1.x records no spans and sends no trace context. OpenInference's ``MCPInstrumentor``
  (which needs mcp 1.24 or later) injects the caller's context into each request and restores
  it in the server's handlers.
- mcp 2.x records its own client and server spans and injects W3C context into each
  request's ``_meta`` (SEP-414), so nothing more is needed. OpenInference's instrumentor
  is left off there: on mcp 2.3 it logs "Failed to detach context" with a traceback each
  time a server shuts down.

traceroot ingest counts a span as a tool call when it is typed ``tool`` or carries
``mcp.method.name = tools/call``. So that one call is counted once on the client side, the
span recorded here is typed as a plain span when it opens inside a tool span for the same
tool (an agent framework's, or one the user made with ``@observe``), or when the call
returned only an input-required round; and on mcp 2.x the SDK's own client span for the
request (``MCP send tools/call ...``) is typed as a plain span under it.
"""

from __future__ import annotations

import importlib.metadata
import logging
import sys
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any

from opentelemetry import trace as trace_api
from opentelemetry.instrumentation.utils import unwrap
from opentelemetry.sdk.trace import SpanProcessor
from opentelemetry.trace import SpanKind, Status, StatusCode
from wrapt import wrap_function_wrapper

from traceroot.constants import SDK_VERSION
from traceroot.span_attributes import SpanAttributes
from traceroot.utils import serialize_value, set_span_attribute

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from opentelemetry.context import Context
    from opentelemetry.sdk.trace import Span, TracerProvider

logger = logging.getLogger(__name__)

# mcp 2.x's Client.call_tool calls its own ClientSession.call_tool once per round
# (input-required rounds, one resend after HEADER_MISMATCH). This holds that session while
# Client.call_tool runs, so those rounds do not open spans of their own. Only that session is
# skipped: a handler or callback that inherits this context and calls a different session
# still records its call.
_ROUNDS_OF: ContextVar[object | None] = ContextVar("traceroot_mcp_rounds_of", default=None)

_MCP_SDK_SCOPE = "mcp-python-sdk"
_SESSION_TARGET = ("mcp.client.session", "ClientSession.call_tool")
_CLIENT_TARGET = ("mcp.client.client", "Client.call_tool")  # mcp 2.x only


def _has_native_tracing() -> bool:
    """Whether the installed mcp records spans and propagates context itself (mcp 2.x).

    Read from package metadata, not by importing mcp: importing it here would bind the
    transport functions ``mcp/__init__`` re-exports before OpenInference can wrap them.
    """
    return int(importlib.metadata.version("mcp").split(".")[0]) >= 2


def _is_tool_span_for(span: Any, name: object) -> bool:
    """Whether ``span`` is a tool span already recording the call to tool ``name``."""
    attrs = getattr(span, "attributes", None) or {}
    if name in (attrs.get("gen_ai.tool.name"), attrs.get("tool.name")):
        return True
    return attrs.get(SpanAttributes.SPAN_TYPE) == "tool" and getattr(span, "name", None) == name


def _call_tool_wrapper(tracer: trace_api.Tracer) -> Callable[..., Awaitable[Any]]:
    async def wrapper(
        wrapped: Callable[..., Awaitable[Any]], instance: Any, args: Any, kwargs: Any
    ) -> Any:
        if instance is _ROUNDS_OF.get():
            return await wrapped(*args, **kwargs)
        name = kwargs.get("name", args[0] if args else None)
        arguments = kwargs.get("arguments", args[1] if len(args) > 1 else None)
        counted_above = _is_tool_span_for(trace_api.get_current_span(), name)
        # Client.call_tool (mcp 2.x) sends its rounds through its own session.
        token = _ROUNDS_OF.set(getattr(instance, "session", _ROUNDS_OF.get()))
        try:
            with tracer.start_as_current_span(
                name if isinstance(name, str) else "tools/call"
            ) as span:
                span.set_attribute(SpanAttributes.SPAN_TYPE, "span" if counted_above else "tool")
                if isinstance(name, str):
                    span.set_attribute("gen_ai.tool.name", name)
                set_span_attribute(span, SpanAttributes.SPAN_INPUT, serialize_value(arguments))
                result = await wrapped(*args, **kwargs)
                set_span_attribute(span, SpanAttributes.SPAN_OUTPUT, serialize_value(result))
                if type(result).__name__ == "InputRequiredResult":
                    # The tool asked for input; the round that completes the call is the tool call.
                    span.set_attribute(SpanAttributes.SPAN_TYPE, "span")
                # mcp 1.x spells the flag isError; mcp 2.x is_error.
                if getattr(result, "is_error", None) or getattr(result, "isError", None):
                    span.set_status(Status(StatusCode.ERROR, "tool returned an error result"))
                return result
        finally:
            _ROUNDS_OF.reset(token)

    return wrapper


class _WireSpanTyper(SpanProcessor):
    """Types the mcp SDK's client spans that open under a span of this module as plain spans."""

    def on_start(self, span: Span, parent_context: Context | None = None) -> None:
        scope = span.instrumentation_scope
        if span.kind is not SpanKind.CLIENT or scope is None or scope.name != _MCP_SDK_SCOPE:
            return
        parent_scope = getattr(
            trace_api.get_current_span(parent_context), "instrumentation_scope", None
        )
        if parent_scope is not None and parent_scope.name == __name__:
            span.set_attribute(SpanAttributes.SPAN_TYPE, "span")


class MCPInstrumentor:
    """Traces MCP client tool calls and carries trace context to MCP servers."""

    _instrumented: bool = False
    _propagator: Any = None
    # A processor cannot be removed from a provider; it acts only on spans under this module's
    # spans, so it is added once per provider rather than once per instrument().
    _typed_provider: Any = None

    def instrument(self, tracer_provider: TracerProvider | None = None, **_kwargs: object) -> None:
        if MCPInstrumentor._instrumented:
            return
        if not _has_native_tracing():
            self._instrument_propagation(tracer_provider)

        wrapper = _call_tool_wrapper(trace_api.get_tracer(__name__, SDK_VERSION, tracer_provider))
        wrap_function_wrapper(*_SESSION_TARGET, wrapper)
        if _has_native_tracing():
            wrap_function_wrapper(*_CLIENT_TARGET, wrapper)
            provider = tracer_provider or trace_api.get_tracer_provider()
            if provider is not MCPInstrumentor._typed_provider and hasattr(
                provider, "add_span_processor"
            ):
                provider.add_span_processor(_WireSpanTyper())
                MCPInstrumentor._typed_provider = provider
        MCPInstrumentor._instrumented = True

    @staticmethod
    def _instrument_propagation(tracer_provider: TracerProvider | None) -> None:
        if "mcp" in sys.modules:
            logger.warning(
                "traceroot: mcp was imported before traceroot.initialize(). With mcp 1.x, "
                "MCP servers join the caller's trace only when initialize() runs before mcp "
                "is imported, in both the client and the server; move it above the imports."
            )
        from openinference.instrumentation.mcp import MCPInstrumentor as _OIInstrumentor

        propagator = _OIInstrumentor()
        propagator.instrument(tracer_provider=tracer_provider)
        if not propagator.is_instrumented_by_opentelemetry:
            logger.warning(
                "traceroot: mcp %s is older than 1.24.0, so MCP servers will not join the "
                "caller's trace; tool calls are still recorded. Upgrade mcp to 1.24.0 or later.",
                importlib.metadata.version("mcp"),
            )
            return
        MCPInstrumentor._propagator = propagator

    def uninstrument(self, **_kwargs: object) -> None:
        if not MCPInstrumentor._instrumented:
            return
        from mcp.client.session import ClientSession

        unwrap(ClientSession, "call_tool")
        if _has_native_tracing():
            from mcp.client.client import Client

            unwrap(Client, "call_tool")
        if MCPInstrumentor._propagator is not None:
            MCPInstrumentor._propagator.uninstrument()
            MCPInstrumentor._propagator = None
        MCPInstrumentor._instrumented = False
