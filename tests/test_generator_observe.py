"""Regression tests for @observe generator context propagation and lifecycle."""

import contextlib
import inspect

import pytest
from opentelemetry import trace
from opentelemetry.trace import StatusCode

from traceroot import get_current_span_id, get_current_trace_id, observe
from traceroot.span_attributes import SpanAttributes


def test_sync_generator_attaches_context_and_nests_children(memory_exporter):
    """Nested @observe calls and context helpers inside a sync generator bind to its span."""
    observed_ids: list[tuple[str | None, str | None]] = []

    @observe(name="child-tool", type="tool")
    def child_tool(x: int) -> int:
        return x * 2

    @observe(name="outer-sync-gen", type="agent")
    def stream():
        observed_ids.append((get_current_trace_id(), get_current_span_id()))
        yield child_tool(1)
        observed_ids.append((get_current_trace_id(), get_current_span_id()))
        yield child_tool(2)

    assert inspect.isgeneratorfunction(stream)
    assert list(stream()) == [2, 4]

    spans = {s.name: s for s in memory_exporter.get_finished_spans()}
    assert len(memory_exporter.get_finished_spans()) == 3
    parent = spans["outer-sync-gen"]
    assert parent.parent is None

    expected_trace = format(parent.context.trace_id, "032x")
    expected_span = format(parent.context.span_id, "016x")
    assert observed_ids == [(expected_trace, expected_span), (expected_trace, expected_span)]

    child_spans = [s for s in memory_exporter.get_finished_spans() if s.name == "child-tool"]
    assert len(child_spans) == 2
    for child in child_spans:
        assert child.parent is not None
        assert child.parent.span_id == parent.context.span_id
        assert child.context.trace_id == parent.context.trace_id


@pytest.mark.asyncio
async def test_async_generator_attaches_context_and_nests_children(memory_exporter):
    """Nested @observe calls and context helpers inside an async generator bind to its span."""
    observed_ids: list[tuple[str | None, str | None]] = []

    @observe(name="async-child", type="tool")
    async def async_child(x: str) -> str:
        return x.upper()

    @observe(name="outer-async-gen", type="agent")
    async def astream():
        observed_ids.append((get_current_trace_id(), get_current_span_id()))
        yield await async_child("a")
        observed_ids.append((get_current_trace_id(), get_current_span_id()))
        yield await async_child("b")

    assert inspect.isasyncgenfunction(astream)
    items = [item async for item in astream()]
    assert items == ["A", "B"]

    finished = memory_exporter.get_finished_spans()
    assert len(finished) == 3
    parent = next(s for s in finished if s.name == "outer-async-gen")
    assert parent.parent is None

    expected_trace = format(parent.context.trace_id, "032x")
    expected_span = format(parent.context.span_id, "016x")
    assert observed_ids == [(expected_trace, expected_span), (expected_trace, expected_span)]

    for child in [s for s in finished if s.name == "async-child"]:
        assert child.parent is not None
        assert child.parent.span_id == parent.context.span_id
        assert child.context.trace_id == parent.context.trace_id


def test_sync_generators_do_not_leak_context_across_yield(memory_exporter):
    """Caller and sibling generators remain isolated across yield boundaries."""

    @observe(name="gen-a")
    def gen_a():
        yield get_current_span_id()
        yield get_current_span_id()

    @observe(name="gen-b")
    def gen_b():
        yield get_current_span_id()

    ga = gen_a()
    gb = gen_b()

    id_a1 = next(ga)
    assert get_current_span_id() is None
    assert not trace.get_current_span().get_span_context().is_valid

    id_b1 = next(gb)
    assert get_current_span_id() is None

    id_a2 = next(ga)
    assert id_a1 == id_a2
    assert id_a1 != id_b1

    assert list(ga) == []
    assert list(gb) == []

    finished = {s.name: s for s in memory_exporter.get_finished_spans()}
    assert finished["gen-a"].parent is None
    assert finished["gen-b"].parent is None


@pytest.mark.asyncio
async def test_async_generator_aclose_closes_span_and_inner_finally(memory_exporter):
    """Calling aclose() on an async @observe generator ends the span and inner generator."""
    inner_closed = False
    finally_span_id: str | None = None

    @observe(name="early-close-async")
    async def astream():
        nonlocal inner_closed, finally_span_id
        try:
            yield "first"
            yield "second"
        finally:
            inner_closed = True
            finally_span_id = get_current_span_id()

    agen = astream()
    first = await anext(agen)
    assert first == "first"
    assert len(memory_exporter.get_finished_spans()) == 0

    await agen.aclose()

    assert inner_closed is True
    finished = memory_exporter.get_finished_spans()
    assert len(finished) == 1
    span = finished[0]
    assert span.name == "early-close-async"
    assert span.status.status_code != StatusCode.ERROR
    assert finally_span_id == format(span.context.span_id, "016x")


def test_sync_generator_close_closes_inner_finally(memory_exporter):
    """Closing a sync @observe generator runs inner finally with the generator span active."""
    inner_closed = False
    finally_span_id: str | None = None

    @observe(name="early-close-sync")
    def stream():
        nonlocal inner_closed, finally_span_id
        try:
            yield "first"
            yield "second"
        finally:
            inner_closed = True
            finally_span_id = get_current_span_id()

    gen = stream()
    assert next(gen) == "first"
    gen.close()

    assert inner_closed is True
    finished = memory_exporter.get_finished_spans()
    assert len(finished) == 1
    assert finished[0].status.status_code != StatusCode.ERROR
    assert finally_span_id == format(finished[0].context.span_id, "016x")


def test_sync_generator_forwards_send_and_throw(memory_exporter):
    """send() and throw() forward through the sync generator wrapper."""

    @observe(name="sync-send-throw")
    def stream():
        val = yield "ready"
        try:
            yield f"got:{val}"
        except RuntimeError as err:
            yield f"recovered:{err}"

    gen = stream()
    assert next(gen) == "ready"
    assert gen.send("ping") == "got:ping"
    assert gen.throw(RuntimeError("oops")) == "recovered:oops"
    with pytest.raises(StopIteration):
        next(gen)

    finished = memory_exporter.get_finished_spans()
    assert len(finished) == 1
    assert finished[0].status.status_code != StatusCode.ERROR
    output = finished[0].attributes.get(SpanAttributes.SPAN_OUTPUT)
    assert output is not None
    assert "recovered:oops" in output


@pytest.mark.asyncio
async def test_async_generator_forwards_asend_and_athrow(memory_exporter):
    """asend() and athrow() forward through the async generator wrapper."""

    @observe(name="async-send-throw")
    async def astream():
        val = yield "ready"
        try:
            yield f"got:{val}"
        except RuntimeError as err:
            yield f"recovered:{err}"

    agen = astream()
    assert await anext(agen) == "ready"
    assert await agen.asend("ping") == "got:ping"
    assert await agen.athrow(RuntimeError("oops")) == "recovered:oops"
    with pytest.raises(StopAsyncIteration):
        await anext(agen)

    finished = memory_exporter.get_finished_spans()
    assert len(finished) == 1
    assert finished[0].status.status_code != StatusCode.ERROR
    output = finished[0].attributes.get(SpanAttributes.SPAN_OUTPUT)
    assert output is not None
    assert "recovered:oops" in output


@pytest.mark.asyncio
async def test_generator_setup_error_still_ends_span(memory_exporter):
    """If setting attributes fails before yielding, the started span is still ended."""

    class BrokenMeta:
        @property
        def boom(self) -> str:
            raise RuntimeError("broken metadata")

    @observe(name="bad-sync-meta", metadata={"bad": BrokenMeta()})
    def bad_sync():
        yield 1

    @observe(name="bad-async-meta", metadata={"bad": BrokenMeta()})
    async def bad_async():
        yield 1

    with pytest.raises(RuntimeError, match="broken metadata"):
        next(bad_sync())

    with pytest.raises(RuntimeError, match="broken metadata"):
        await anext(bad_async())

    finished = memory_exporter.get_finished_spans()
    assert len(finished) == 2
    for span in finished:
        assert span.status.status_code == StatusCode.ERROR


@pytest.mark.asyncio
async def test_async_generator_aclosing_on_break_ends_span(memory_exporter):
    """Breaking out of async for under contextlib.aclosing() closes span and inner finally."""
    inner_closed = False

    @observe(name="aclosing-async")
    async def astream():
        nonlocal inner_closed
        try:
            yield 1
            yield 2
        finally:
            inner_closed = True

    seen: list[int] = []
    async with contextlib.aclosing(astream()) as agen:
        async for item in agen:
            seen.append(item)
            break

    assert seen == [1]
    assert inner_closed is True
    finished = memory_exporter.get_finished_spans()
    assert len(finished) == 1
    assert finished[0].name == "aclosing-async"
    assert finished[0].status.status_code != StatusCode.ERROR


def test_sync_generator_close_error_records_span_error(memory_exporter):
    """An exception raised inside a sync generator finally block during close() marks the span."""

    @observe(name="sync-close-error")
    def stream():
        try:
            yield "first"
        finally:
            raise RuntimeError("sync cleanup failed")

    gen = stream()
    assert next(gen) == "first"
    with pytest.raises(RuntimeError, match="sync cleanup failed"):
        gen.close()

    finished = memory_exporter.get_finished_spans()
    assert len(finished) == 1
    span = finished[0]
    assert span.status.status_code == StatusCode.ERROR
    assert any(e.name == "exception" for e in span.events)


@pytest.mark.asyncio
async def test_async_generator_aclose_error_records_span_error(memory_exporter):
    """An exception raised inside an async generator finally block during aclose() marks the span."""

    @observe(name="async-aclose-error")
    async def astream():
        try:
            yield "first"
        finally:
            raise RuntimeError("async cleanup failed")

    agen = astream()
    assert await anext(agen) == "first"
    with pytest.raises(RuntimeError, match="async cleanup failed"):
        await agen.aclose()

    finished = memory_exporter.get_finished_spans()
    assert len(finished) == 1
    span = finished[0]
    assert span.status.status_code == StatusCode.ERROR
    assert any(e.name == "exception" for e in span.events)
