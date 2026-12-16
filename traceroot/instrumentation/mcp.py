"""MCP instrumentation: a tool span per client tool call, with trace context carried to the server.

Each ``tools/call`` a client makes becomes one TOOL span holding the tool name, its arguments
and its result. Tool spans the server records then nest under it, so an agent and the MCP
servers it calls share one trace when both processes use traceroot.

The two MCP majors need different help to carry the trace context:

- mcp 1.x records no spans and sends no trace context. OpenInference's ``MCPInstrumentor``
  injects the caller's context into each request and restores it in the server's handlers.
- mcp 2.x records its own client and server spans and injects W3C context into each
  request's ``_meta`` (SEP-414), so nothing more is needed. OpenInference's instrumentor
  is left off there: on mcp 2.3 it logs "Failed to detach context" with a traceback each
  time a server shuts down.

On mcp 2.x the SDK's own client span for the request (``MCP send tools/call ...``) sits under
the tool span. traceroot ingest counts any span with ``mcp.method.name = tools/call`` as a
tool call, so that wire span is typed as a plain span: the client side then counts the call
once, as the tool span that holds its arguments and result.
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

# mcp 2.x's Client.call_tool calls ClientSession.call_tool once per round (input-required
# rounds, one resend after HEADER_MISMATCH); this marks the logical call so the inner
# rounds do not each open a tool span of their own.
_IN_TOOL_CALL: ContextVar[bool] = ContextVar("traceroot_mcp_in_tool_call", default=False)

_MCP_SDK_SCOPE = "mcp-python-sdk"
_SESSION_TARGET = ("mcp.client.session", "ClientSession.call_tool")
_CLIENT_TARGET = ("mcp.client.client", "Client.call_tool")  # mcp 2.x only


def _has_native_tracing() -> bool:
    """Whether the installed mcp records spans and propagates context itself (mcp 2.x).

    Read from package metadata, not by importing mcp: importing it here would bind the
    transport functions ``mcp/__init__`` re-exports before OpenInference can wrap them.
    """
    return int(importlib.metadata.version("mcp").split(".")[0]) >= 2


def _call_tool_wrapper(tracer: trace_api.Tracer) -> Callable[..., Awaitable[Any]]:
    async def wrapper(
        wrapped: Callable[..., Awaitable[Any]], _instance: Any, args: Any, kwargs: Any
    ) -> Any:
        if _IN_TOOL_CALL.get():
            return await wrapped(*args, **kwargs)
        name = kwargs.get("name", args[0] if args else None)
        arguments = kwargs.get("arguments", args[1] if len(args) > 1 else None)
        token = _IN_TOOL_CALL.set(True)
        try:
            with tracer.start_as_current_span(
                name if isinstance(name, str) else "tools/call"
            ) as span:
                span.set_attribute(SpanAttributes.SPAN_TYPE, "tool")
                if isinstance(name, str):
                    span.set_attribute("gen_ai.tool.name", name)
                set_span_attribute(span, SpanAttributes.SPAN_INPUT, serialize_value(arguments))
                result = await wrapped(*args, **kwargs)
                set_span_attribute(span, SpanAttributes.SPAN_OUTPUT, serialize_value(result))
                # mcp 1.x spells the flag isError; mcp 2.x is_error.
                if getattr(result, "is_error", None) or getattr(result, "isError", None):
                    span.set_status(Status(StatusCode.ERROR, "tool returned an error result"))
                return result
        finally:
            _IN_TOOL_CALL.reset(token)

    return wrapper


class _WireSpanTyper(SpanProcessor):
    """Types the mcp SDK's client spans opened inside a traced tool call as plain spans."""

    def on_start(self, span: Span, parent_context: Context | None = None) -> None:
        scope = span.instrumentation_scope
        if (
            _IN_TOOL_CALL.get()
            and span.kind is SpanKind.CLIENT
            and scope is not None
            and scope.name == _MCP_SDK_SCOPE
        ):
            span.set_attribute(SpanAttributes.SPAN_TYPE, "span")


class MCPInstrumentor:
    """Traces MCP client tool calls and carries trace context to MCP servers."""

    _instrumented: bool = False
    _propagator: Any = None
    # A processor cannot be removed from a provider; it stays inert outside tool calls, so it
    # is added once per provider rather than once per instrument().
    _typed_provider: Any = None

    def instrument(self, tracer_provider: TracerProvider | None = None, **_kwargs: object) -> None:
        if MCPInstrumentor._instrumented:
            return
        if not _has_native_tracing():
            if "mcp" in sys.modules:
                logger.warning(
                    "traceroot: mcp was imported before traceroot.initialize(). With mcp 1.x, "
                    "MCP servers join the caller's trace only when initialize() runs before mcp "
                    "is imported, in both the client and the server; move it above the imports."
                )
            from openinference.instrumentation.mcp import MCPInstrumentor as _OIInstrumentor

            propagator = _OIInstrumentor()
            propagator.instrument(tracer_provider=tracer_provider)
            MCPInstrumentor._propagator = propagator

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
