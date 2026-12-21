"""@observe on async functions and async generators that get cancelled."""

import asyncio

import pytest
from opentelemetry.trace import StatusCode

from traceroot import observe
from traceroot.span_attributes import SpanAttributes


def _spans_by_name(exporter):
    return {span.name: span for span in exporter.get_finished_spans()}


@pytest.mark.asyncio
async def test_cancelled_coroutine_is_marked_cancelled(memory_exporter):
    @observe(name="slow-tool", type="tool")
    async def slow_tool():
        await asyncio.sleep(10)
        return "done"

    task = asyncio.create_task(slow_tool())
    await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    span = _spans_by_name(memory_exporter)["slow-tool"]
    assert span.attributes[SpanAttributes.SPAN_CANCELLED] is True
    assert [event.name for event in span.events] == ["cancelled"]
    # A cancellation is not a failure, so it must not look like one.
    assert span.status.status_code == StatusCode.UNSET
    assert SpanAttributes.SPAN_OUTPUT not in span.attributes


@pytest.mark.asyncio
async def test_cancellation_marks_every_interrupted_level(memory_exporter):
    """Cancelling a sub-agent marks it and the tool call it was waiting on."""

    @observe(name="search", type="tool")
    async def search():
        await asyncio.sleep(10)

    @observe(name="sub-agent", type="agent")
    async def sub_agent():
        await search()

    @observe(name="coordinator", type="agent")
    async def coordinator():
        task = asyncio.create_task(sub_agent())
        await asyncio.sleep(0.01)
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        return "switched tasks"

    assert await coordinator() == "switched tasks"

    spans = _spans_by_name(memory_exporter)
    assert spans["search"].attributes[SpanAttributes.SPAN_CANCELLED] is True
    assert spans["sub-agent"].attributes[SpanAttributes.SPAN_CANCELLED] is True
    # The coordinator handled the cancellation and returned normally.
    assert SpanAttributes.SPAN_CANCELLED not in spans["coordinator"].attributes
    assert spans["coordinator"].status.status_code == StatusCode.UNSET


@pytest.mark.asyncio
async def test_completed_coroutine_is_not_marked(memory_exporter):
    @observe(name="quick")
    async def quick():
        return 1

    await quick()

    span = _spans_by_name(memory_exporter)["quick"]
    assert SpanAttributes.SPAN_CANCELLED not in span.attributes
    assert span.events == ()


@pytest.mark.asyncio
async def test_failing_coroutine_still_errors(memory_exporter):
    @observe(name="broken")
    async def broken():
        raise ValueError("boom")

    with pytest.raises(ValueError):
        await broken()

    span = _spans_by_name(memory_exporter)["broken"]
    assert span.status.status_code == StatusCode.ERROR
    assert SpanAttributes.SPAN_CANCELLED not in span.attributes


@pytest.mark.asyncio
async def test_cancelled_async_generator_is_marked_cancelled(memory_exporter):
    @observe(name="stream", type="llm")
    async def stream():
        yield "first"
        await asyncio.sleep(10)
        yield "second"

    async def consume():
        async for _ in stream():
            pass

    task = asyncio.create_task(consume())
    await asyncio.sleep(0.01)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    span = _spans_by_name(memory_exporter)["stream"]
    assert span.attributes[SpanAttributes.SPAN_CANCELLED] is True
    assert span.status.status_code == StatusCode.UNSET
