"""Export timeouts keep fractional seconds and reject invalid values at startup."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

import pytest
from opentelemetry.sdk.trace import TracerProvider

from traceroot.transport.span_processor import TracerootSpanProcessor


@pytest.mark.parametrize("timeout", [0, -1, float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize("via_env", [False, True])
def test_invalid_export_timeout_is_rejected(timeout, via_env, monkeypatch):
    kwargs = {} if via_env else {"timeout": timeout}
    if via_env:
        monkeypatch.setenv("TRACEROOT_TIMEOUT", str(timeout))

    processor = None
    try:
        with pytest.raises(ValueError, match="export timeout must be positive and finite"):
            processor = TracerootSpanProcessor(
                api_key="test-key", host_url="http://localhost:9999", **kwargs
            )
    finally:
        if processor is not None:
            processor.shutdown()


@pytest.mark.parametrize("via_env", [False, True])
def test_subsecond_timeout_exports_spans(via_env, monkeypatch):
    kwargs = {} if via_env else {"timeout": 0.5}
    if via_env:
        monkeypatch.setenv("TRACEROOT_TIMEOUT", "0.5")
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    received = []

    class Receiver(BaseHTTPRequestHandler):
        def do_POST(self):
            received.append(self.rfile.read(int(self.headers["Content-Length"])))
            self.send_response(200)
            self.send_header("Content-Type", "application/x-protobuf")
            self.send_header("Content-Length", "0")
            self.end_headers()

    with ThreadingHTTPServer(("127.0.0.1", 0), Receiver) as server:
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        thread.start()
        provider = TracerProvider()
        try:
            provider.add_span_processor(
                TracerootSpanProcessor(
                    api_key="test-key", host_url=f"http://127.0.0.1:{server.server_port}", **kwargs
                )
            )
            with provider.get_tracer(__name__).start_as_current_span("test export"):
                pass
            assert provider.force_flush(timeout_millis=2_000)
        finally:
            provider.shutdown()
            server.shutdown()
            thread.join()

    assert len(received) == 1 and received[0]
