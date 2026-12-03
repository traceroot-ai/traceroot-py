"""Tests for @observe on sync and async generator functions (#232)."""

import asyncio
from unittest.mock import patch

from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from traceroot.decorators import observe


def _make_provider():
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    return provider, exporter


def test_sync_generator_makes_span_current_for_children():
    provider, exporter = _make_provider()
    tracer = provider.get_tracer("test")

    @observe(name="child")
    def child(i: int) -> int:
        return i

    @observe(name="parent")
    def stream():
        for i in range(2):
            yield child(i)

    with (
        patch("traceroot.decorators._ensure_initialized"),
        patch("traceroot.decorators.trace.get_tracer", return_value=tracer),
    ):
        results = list(stream())

    assert results == [0, 1]
    spans = exporter.get_finished_spans()
    assert len(spans) == 3

    parent = next(s for s in spans if s.name == "parent")
    children = [s for s in spans if s.name == "child"]
    assert len(children) == 2
    for c in children:
        assert c.context.trace_id == parent.context.trace_id
        assert c.parent is not None
        assert c.parent.span_id == parent.context.span_id


def test_async_generator_makes_span_current_for_children():
    provider, exporter = _make_provider()
    tracer = provider.get_tracer("test")

    @observe(name="child")
    def child(i: int) -> int:
        return i

    @observe(name="parent")
    async def astream():
        for i in range(2):
            yield child(i)

    async def run():
        out = []
        async for item in astream():
            out.append(item)
        return out

    with (
        patch("traceroot.decorators._ensure_initialized"),
        patch("traceroot.decorators.trace.get_tracer", return_value=tracer),
    ):
        results = asyncio.run(run())

    assert results == [0, 1]
    spans = exporter.get_finished_spans()
    assert len(spans) == 3

    parent = next(s for s in spans if s.name == "parent")
    children = [s for s in spans if s.name == "child"]
    assert len(children) == 2
    for c in children:
        assert c.context.trace_id == parent.context.trace_id
        assert c.parent is not None
        assert c.parent.span_id == parent.context.span_id
