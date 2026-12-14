"""flush() stops waiting at its timeout when the traceroot host can't take spans.

A serverless handler calls flush() before it returns, so an unreachable host must not hold up the
response for the exporter's full retry window (30 s per batch by default).
"""

import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest.mock import MagicMock

import pytest
from opentelemetry.sdk.trace import TracerProvider

from traceroot.client import TracerootClient
from traceroot.transport.span_processor import TracerootSpanProcessor


@pytest.fixture
def stuck_host():
    """A host that accepts connections and never answers."""
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(64)
    yield f"http://127.0.0.1:{srv.getsockname()[1]}"
    srv.close()


@pytest.fixture
def healthy_host():
    """A host that answers every upload with 200 and counts them."""
    received = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length", 0)))
            received.append(self.path)
            self.send_response(200)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}", received
    server.shutdown()
    server.server_close()


def _provider(host_url: str, timeout: float = 30.0):
    processor = TracerootSpanProcessor(api_key="test-key", host_url=host_url, timeout=timeout)
    provider = TracerProvider()
    provider.add_span_processor(processor)
    return provider, processor


def _end_span(provider):
    with provider.get_tracer("test").start_as_current_span("handler"):
        pass


def _flush_threads():
    return [t for t in threading.enumerate() if t.name == "traceroot-flush" and t.is_alive()]


def test_flush_returns_at_timeout_when_host_never_answers(stuck_host):
    # Export timeout 2 s: the background export keeps going after flush stops waiting.
    provider, processor = _provider(stuck_host, timeout=2)
    _end_span(provider)

    start = time.monotonic()
    assert processor.force_flush(300) is False
    assert time.monotonic() - start < 1.0

    provider.shutdown()


def test_repeated_flushes_share_one_inflight_export(stuck_host):
    provider, processor = _provider(stuck_host, timeout=2)
    _end_span(provider)
    assert processor.force_flush(200) is False

    _end_span(provider)
    start = time.monotonic()
    assert processor.force_flush(200) is False
    assert time.monotonic() - start < 1.0
    # The second call waited on the first export instead of starting another.
    assert len(_flush_threads()) <= 1

    provider.shutdown()


def test_flush_succeeds_against_healthy_host(healthy_host):
    host_url, received = healthy_host
    provider, processor = _provider(host_url)
    _end_span(provider)

    assert processor.force_flush(5000) is True
    assert received == ["/api/v1/public/traces"]

    _end_span(provider)
    assert processor.force_flush(5000) is True
    assert len(received) == 2

    provider.shutdown()


def test_client_flush_passes_timeout_in_millis():
    client = TracerootClient.__new__(TracerootClient)
    client._span_processor = MagicMock()
    client._span_processor.force_flush.return_value = False

    assert client.flush(timeout=1.5) is False
    client._span_processor.force_flush.assert_called_once_with(1500)

    client._span_processor.force_flush.reset_mock(return_value=True)
    client._span_processor.force_flush.return_value = True
    assert client.flush() is True
    client._span_processor.force_flush.assert_called_once_with()


def test_client_flush_without_processor_is_true():
    client = TracerootClient.__new__(TracerootClient)
    client._span_processor = None
    assert client.flush(timeout=1) is True
