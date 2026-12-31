"""A batch over the ingest size limit is split into requests under it, so none of it is lost."""

import gzip
import logging
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import ClassVar
from unittest.mock import patch

import pytest
from opentelemetry.exporter.otlp.proto.common.trace_encoder import encode_spans
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SpanExportResult
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import (
    Link,
    NonRecordingSpan,
    SpanContext,
    Status,
    StatusCode,
    TraceFlags,
    TraceState,
    set_span_in_context,
)

from traceroot.transport.size_limit import MAX_REQUEST_BYTES, SizeLimitedExporter, estimated_size


def make_spans(*sizes, name="span"):
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor

    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracer = provider.get_tracer("test")
    for index, size in enumerate(sizes):
        with tracer.start_as_current_span(f"{name}-{index}") as span:
            span.set_attribute("input.value", "x" * size)
    return list(exporter.get_finished_spans())


class Recorder(InMemorySpanExporter):
    def __init__(self, fail_on_call=None):
        super().__init__()
        self.calls = []
        self._fail_on_call = fail_on_call

    def export(self, spans):
        self.calls.append(list(spans))
        if len(self.calls) == self._fail_on_call:
            return SpanExportResult.FAILURE
        return super().export(spans)


def test_a_batch_under_the_limit_is_sent_as_is():
    spans = make_spans(100, 100, 100)
    inner = Recorder()
    assert SizeLimitedExporter(inner, max_bytes=10_000).export(spans) is SpanExportResult.SUCCESS
    assert len(inner.calls) == 1
    assert inner.calls[0] == spans


def test_a_batch_over_the_limit_is_split_and_every_span_is_sent():
    spans = make_spans(*[3_000] * 10)
    inner = Recorder()
    assert SizeLimitedExporter(inner, max_bytes=10_000).export(spans) is SpanExportResult.SUCCESS
    assert len(inner.calls) > 1
    assert [s for call in inner.calls for s in call] == spans  # all of them, in order
    for call in inner.calls:
        assert encode_spans(call).ByteSize() <= 10_000


def test_an_oversized_span_goes_alone_and_its_neighbours_still_go(caplog):
    spans = make_spans(100, 50_000, 100)
    inner = Recorder()
    with caplog.at_level(logging.WARNING, logger="traceroot.transport.size_limit"):
        SizeLimitedExporter(inner, max_bytes=10_000).export(spans)
    assert [[s.name for s in call] for call in inner.calls] == [
        ["span-0"],
        ["span-1"],
        ["span-2"],
    ]
    assert "span-1" in caplog.text


def test_a_failed_part_fails_the_export_but_the_other_parts_are_still_sent():
    spans = make_spans(*[3_000] * 10)
    inner = Recorder(fail_on_call=1)
    assert SizeLimitedExporter(inner, max_bytes=10_000).export(spans) is SpanExportResult.FAILURE
    assert [s for call in inner.calls for s in call] == spans


def test_shutdown_and_force_flush_reach_the_wrapped_exporter():
    inner = Recorder()
    exporter = SizeLimitedExporter(inner)
    with patch.object(inner, "force_flush", return_value=True) as force_flush:
        assert exporter.force_flush(123) is True
    force_flush.assert_called_once_with(123)
    with patch.object(inner, "shutdown") as shutdown:
        exporter.shutdown()
    shutdown.assert_called_once_with()


def test_the_estimate_never_undercounts_the_encoded_size():
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor

    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracer = provider.get_tracer("test")
    # The longest tracestate W3C allows: 32 members, carried by each span and each link.
    trace_state = TraceState([(f"vendor{i}", "v" * 240) for i in range(32)])
    remote = SpanContext(
        0x1,
        0x2,
        is_remote=True,
        trace_flags=TraceFlags(TraceFlags.SAMPLED),
        trace_state=trace_state,
    )
    parent_context = set_span_in_context(NonRecordingSpan(remote))
    link = Link(remote, {"link.key": "v" * 30})
    shapes = [
        {},
        {"a": "x"},
        {"text": "plain ascii " * 500},
        {"text": "多字节文本" * 300, "emoji": "🙂" * 200},
        {"n": 7, "f": 1.5, "b": True, "big": 2**62},
        {"strs": ["x" * 40] * 50, "ints": list(range(200)), "floats": [0.5] * 100},
        {f"k{i}": i for i in range(300)},
        {f"key.{i}": "" for i in range(300)},
    ]
    for index, attributes in enumerate(shapes):
        with tracer.start_as_current_span(
            f"s{index}", context=parent_context, links=[link]
        ) as span:
            span.set_attributes(attributes)
            span.add_event("event", {"event.text": "e" * 100, "event.n": 3})
            span.set_status(Status(StatusCode.ERROR, "boom " * 20))
    spans = exporter.get_finished_spans()
    assert len(spans) == len(shapes)  # every shape was recorded and is checked
    for span in spans:
        assert span.context.trace_state == trace_state
        assert estimated_size(span) >= encode_spans([span]).ByteSize(), span.name
    assert sum(estimated_size(s) for s in spans) >= encode_spans(spans).ByteSize()


# --- Through the SDK, against an ingest route that rejects large bodies, like traceroot's ----------


class Ingest(BaseHTTPRequestHandler):
    limit = 0
    received: ClassVar[list[str]] = []

    def do_POST(self):
        body = self.rfile.read(int(self.headers["content-length"]))
        if self.headers.get("content-encoding") == "gzip":
            body = gzip.decompress(body)
        if len(body) > self.limit:
            self.send_response(413)
            self.end_headers()
            return
        request = ExportTraceServiceRequest()
        request.ParseFromString(body)
        for resource in request.resource_spans:
            for scope in resource.scope_spans:
                self.received.extend(span.name for span in scope.spans)
        self.send_response(200)
        self.send_header("content-type", "application/x-protobuf")
        self.send_header("content-length", "0")
        self.end_headers()

    def log_message(self, *args):
        pass


@pytest.fixture
def ingest():
    Ingest.received.clear()
    server = ThreadingHTTPServer(("127.0.0.1", 0), Ingest)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server
    server.shutdown()
    server.server_close()


def test_a_large_batch_and_an_unrelated_small_trace_all_arrive(ingest):
    from traceroot.transport.span_processor import TracerootSpanProcessor

    Ingest.limit = 200_000
    # The real limits, scaled down: the route takes 200 KB, the SDK aims for 100 KB.
    with patch("traceroot.transport.size_limit.MAX_REQUEST_BYTES", 100_000):
        processor = TracerootSpanProcessor(
            api_key="test",
            host_url=f"http://127.0.0.1:{ingest.server_address[1]}",
            flush_at=100,
            flush_interval=60,
        )
    provider = TracerProvider()
    provider.add_span_processor(processor)
    tracer = provider.get_tracer("test")
    # Together about 1 MB: five times what the ingest route accepts in one request.
    for index in range(20):
        with tracer.start_as_current_span(f"long-chat-{index}") as span:
            span.set_attribute("input.value", "the agent read the file " * 2_000)
    with tracer.start_as_current_span("unrelated-small-trace"):
        pass
    assert processor.force_flush()
    provider.shutdown()
    assert sorted(Ingest.received) == sorted(
        [f"long-chat-{i}" for i in range(20)] + ["unrelated-small-trace"]
    )


def test_a_request_at_the_limit_stays_under_the_compressed_limit_even_if_gzip_grows_it():
    # Random bytes do not compress: gzip makes them slightly larger, the worst case.
    payload = os.urandom(MAX_REQUEST_BYTES)
    assert len(gzip.compress(payload)) <= 16 * 1024 * 1024
