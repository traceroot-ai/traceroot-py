"""MCP integration: a real MCP client calling a real MCP server.

Most tests run the server in-process, so the spans both sides record reach the shared in-memory
exporter; the server's tool records its own span, standing in for the work an MCP server does.
The wire-span tests run the server over stdio in another process and check the client's spans only.
"""

import json
import sys
from pathlib import Path

import pytest
from mcp import Client, ClientSession, StdioServerParameters, stdio_client, types
from mcp.server.lowlevel import Server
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


async def _ask_for_roots_first(_ctx, params: types.CallToolRequestParams):
    if params.input_responses:
        return types.CallToolResult(
            content=[types.TextContent(type="text", text="ten days, clear")]
        )
    return types.InputRequiredResult(
        input_requests={"roots": types.ListRootsRequest(method="roots/list")}, request_state="1"
    )


async def _list_extended_forecast(_ctx, _params):
    return types.ListToolsResult(
        tools=[types.Tool(name="get_extended_forecast", input_schema={"type": "object"})]
    )


# Answers its first round with an InputRequiredResult, as a tool that needs input does.
asking_server = Server(
    "asking", on_call_tool=_ask_for_roots_first, on_list_tools=_list_extended_forecast
)


gateway = MCPServer("gateway")


@gateway.tool()
async def relay_forecast(city: str) -> str:
    """Relays get_forecast from the weather server."""
    async with Client(server) as downstream:
        result = await downstream.call_tool("get_forecast", {"city": city})
    return result.content[0].text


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


async def test_a_tool_that_calls_another_mcp_server_records_both_calls(mcp_instrumented):
    async with Client(gateway) as client:
        result = await client.call_tool("relay_forecast", {"city": "Lima"})

    assert result.content[0].text == "Lima: 21C, clear"
    assert sorted(s.name for s in _tool_spans(mcp_instrumented)) == [
        "get_forecast",
        "relay_forecast",
    ]


@pytest.mark.parametrize(
    "tool_attributes",
    [
        {"gen_ai.tool.name": "get_forecast"},
        {"tool.name": "get_forecast"},
        {SpanAttributes.SPAN_TYPE: "tool"},
    ],
    ids=["gen_ai", "openinference", "observe"],
)
async def test_a_call_inside_a_tool_span_for_the_same_tool_is_not_counted_again(
    mcp_instrumented, tool_attributes
):
    framework = trace.get_tracer("agent-framework")
    async with Client(server) as client:
        with framework.start_as_current_span("get_forecast", attributes=tool_attributes):
            await client.session.call_tool("get_forecast", {"city": "Paris"})

    [call] = [
        s
        for s in mcp_instrumented.get_finished_spans()
        if s.instrumentation_scope.name == "traceroot.instrumentation.mcp"
    ]
    assert call.attributes[SpanAttributes.SPAN_TYPE] == "span"
    assert json.loads(call.attributes[SpanAttributes.SPAN_INPUT]) == {"city": "Paris"}


async def test_an_input_required_round_is_not_counted_as_the_tool_call(mcp_instrumented):
    async with Client(asking_server) as client:
        first = await client.session.call_tool(
            "get_extended_forecast", {"city": "Rome"}, allow_input_required=True
        )

    assert type(first).__name__ == "InputRequiredResult"
    assert _tool_spans(mcp_instrumented) == []
