"""MCP integration: a real MCP client calling a real in-process MCP server.

The server's tool records its own span, standing in for the work an MCP server does. Every
test checks the spans both sides export through the shared in-memory exporter.
"""

import json
import sys
from pathlib import Path

import pytest
from mcp import Client, ClientSession, StdioServerParameters, stdio_client
from mcp.server.mcpserver import MCPServer
from opentelemetry import trace
from opentelemetry.trace import StatusCode

from traceroot.instrumentation.mcp import MCPInstrumentor
from traceroot.instrumentation.registry import Integration, initialize_integrations
from traceroot.span_attributes import SpanAttributes

server = MCPServer("weather")


@server.tool()
def get_forecast(city: str) -> str:
    """Forecast for a city."""
    with trace.get_tracer("weather-server").start_as_current_span("lookup_forecast"):
        return f"{city}: 21C, clear"


@server.tool()
def get_alerts(city: str) -> str:
    """Weather alerts for a city."""
    raise ValueError(f"no alert feed for {city}")


# A server in another process, reached through the JSON-RPC transport where mcp opens its own
# client span for each request; Client(server) dispatches in-process without one.
STDIO_SERVER = StdioServerParameters(
    command=sys.executable, args=[str(Path(__file__).with_name("mcp_stdio_server.py"))]
)


@pytest.fixture
def mcp_instrumented(memory_exporter):
    MCPInstrumentor().instrument(tracer_provider=trace.get_tracer_provider())
    yield memory_exporter
    MCPInstrumentor().uninstrument()


def _tool_spans(exporter):
    return [
        s
        for s in exporter.get_finished_spans()
        if s.attributes.get(SpanAttributes.SPAN_TYPE) == "tool"
    ]


def _ancestor_ids(span, by_id):
    while span.parent is not None and span.parent.span_id in by_id:
        span = by_id[span.parent.span_id]
        yield span.context.span_id


async def test_tool_call_span_holds_name_arguments_and_result(mcp_instrumented):
    async with Client(server) as client:
        await client.session.call_tool("get_forecast", {"city": "Paris"})

    [span] = _tool_spans(mcp_instrumented)
    assert span.name == "get_forecast"
    assert span.attributes["gen_ai.tool.name"] == "get_forecast"
    assert json.loads(span.attributes[SpanAttributes.SPAN_INPUT]) == {"city": "Paris"}
    output = json.loads(span.attributes[SpanAttributes.SPAN_OUTPUT])
    assert output["content"][0]["text"] == "Paris: 21C, clear"
    assert span.status.status_code is not StatusCode.ERROR


async def test_server_work_nests_under_the_client_tool_span(mcp_instrumented):
    async with Client(server) as client:
        await client.session.call_tool("get_forecast", {"city": "Paris"})

    spans = mcp_instrumented.get_finished_spans()
    by_id = {s.context.span_id: s for s in spans}
    [tool] = _tool_spans(mcp_instrumented)
    [work] = [s for s in spans if s.name == "lookup_forecast"]
    assert work.context.trace_id == tool.context.trace_id
    assert tool.context.span_id in set(_ancestor_ids(work, by_id))


async def test_high_level_client_call_records_one_tool_span(mcp_instrumented):
    async with Client(server) as client:
        result = await client.call_tool("get_forecast", {"city": "Oslo"})

    assert result.content[0].text == "Oslo: 21C, clear"
    [span] = _tool_spans(mcp_instrumented)
    assert json.loads(span.attributes[SpanAttributes.SPAN_INPUT]) == {"city": "Oslo"}


async def test_tool_error_result_marks_the_span_as_error(mcp_instrumented):
    async with Client(server) as client:
        result = await client.session.call_tool("get_alerts", {"city": "Paris"})

    assert result.is_error
    [span] = _tool_spans(mcp_instrumented)
    assert span.status.status_code is StatusCode.ERROR
    # The server sends a generic message in place of the exception's text.
    output = json.loads(span.attributes[SpanAttributes.SPAN_OUTPUT])
    assert output["is_error"] is True
    assert output["content"][0]["text"] == "Error executing tool get_alerts"


async def test_instrumenting_twice_records_one_span_per_call(mcp_instrumented):
    MCPInstrumentor().instrument(tracer_provider=trace.get_tracer_provider())
    async with Client(server) as client:
        await client.session.call_tool("get_forecast", {"city": "Paris"})

    assert len(_tool_spans(mcp_instrumented)) == 1


async def test_uninstrument_stops_recording_tool_spans(memory_exporter):
    instrumentor = MCPInstrumentor()
    instrumentor.instrument(tracer_provider=trace.get_tracer_provider())
    instrumentor.uninstrument()
    async with Client(server) as client:
        result = await client.session.call_tool("get_forecast", {"city": "Paris"})

    assert result.content[0].text == "Paris: 21C, clear"
    assert _tool_spans(memory_exporter) == []


async def test_requesting_the_mcp_integration_traces_tool_calls(memory_exporter):
    provider = trace.get_tracer_provider()
    try:
        assert initialize_integrations(provider, [Integration.MCP]) == [Integration.MCP]
        async with Client(server) as client:
            await client.session.call_tool("get_forecast", {"city": "Paris"})
    finally:
        MCPInstrumentor().uninstrument()

    [span] = _tool_spans(memory_exporter)
    assert span.name == "get_forecast"


async def test_mcp_wire_span_of_a_tool_call_is_not_a_second_client_tool(mcp_instrumented):
    async with stdio_client(STDIO_SERVER) as streams, ClientSession(*streams) as session:
        await session.initialize()
        await session.call_tool("get_forecast", {"city": "Paris"})

    [wire] = [
        s
        for s in mcp_instrumented.get_finished_spans()
        if s.name == "MCP send tools/call get_forecast"
    ]
    assert wire.attributes[SpanAttributes.SPAN_TYPE] == "span"


async def test_mcp_spans_outside_a_tool_call_are_left_untyped(mcp_instrumented):
    async with stdio_client(STDIO_SERVER) as streams, ClientSession(*streams) as session:
        await session.initialize()
        await session.list_tools()

    [listing] = [
        s for s in mcp_instrumented.get_finished_spans() if s.name == "MCP send tools/list"
    ]
    assert SpanAttributes.SPAN_TYPE not in listing.attributes
