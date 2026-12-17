"""MCP server run over stdio by tests/test_mcp.py."""

from mcp.server.mcpserver import MCPServer

server = MCPServer("weather")


@server.tool()
def get_forecast(city: str) -> str:
    """Forecast for a city."""
    return f"{city}: 21C, clear"


if __name__ == "__main__":
    server.run("stdio")
