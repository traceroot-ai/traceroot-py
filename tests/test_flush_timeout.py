"""Tests for bounded flush() timeout when the TraceRoot endpoint is unreachable (#3877)."""

from __future__ import annotations

import http.server
import socket
import threading
import time
from unittest.mock import patch

import pytest

import traceroot
from tests.utils import reset_traceroot
from traceroot import observe
from traceroot.constants import DEFAULT_FLUSH_TIMEOUT


class _HangingServer:
    """TCP listener that accepts connections and never replies."""

    def __init__(self) -> None:
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.bind(("127.0.0.1", 0))
        self._sock.listen(16)
        self._sock.settimeout(0.2)
        self.port = self._sock.getsockname()[1]
        self._stop = threading.Event()
        self._conns: list[socket.socket] = []
        self._thread = threading.Thread(target=self._accept_loop, daemon=True)
        self._thread.start()

    def _accept_loop(self) -> None:
        while not self._stop.is_set():
            try:
                conn, _ = self._sock.accept()
                self._conns.append(conn)
            except TimeoutError:
                continue
            except OSError:
                break

    def close(self) -> None:
        self._stop.set()
        self._sock.close()
        for conn in self._conns:
            try:
                conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
            except OSError:
                pass
            try:
                conn.close()
            except OSError:
                pass
        self._thread.join(timeout=1.0)


class _OkHandler(http.server.BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        if length:
            self.rfile.read(length)
        self.send_response(200)
        self.end_headers()

    def log_message(self, format: str, *args) -> None:
        return


def test_flush_returns_within_timeout_against_hanging_host(memory_exporter):
    """flush(timeout=...) must not block for the 30s exporter timeout on a hung host."""
    server = _HangingServer()
    try:
        traceroot.initialize(
            api_key="tr-test-key",
            host_url=f"http://127.0.0.1:{server.port}",
            timeout=30.0,
            flush_interval=60.0,
        )

        @observe(name="handler", type="agent")
        def work() -> str:
            return "ok"

        assert work() == "ok"

        start = time.monotonic()
        flushed = traceroot.flush(timeout=0.3)
        elapsed = time.monotonic() - start

        assert flushed is False
        assert elapsed < 1.5, f"flush() blocked for {elapsed:.2f}s instead of ~0.3s"

        # A second flush while the first is still stuck must also return promptly
        # without spawning unbounded flush threads.
        threads_before = threading.active_count()
        start2 = time.monotonic()
        flushed2 = traceroot.flush(timeout=0.2)
        elapsed2 = time.monotonic() - start2

        assert flushed2 is False
        assert elapsed2 < 1.0
        assert threading.active_count() <= threads_before
    finally:
        server.close()
        reset_traceroot()


def test_flush_succeeds_against_healthy_host(memory_exporter):
    """flush() returns True promptly when the endpoint responds 200."""
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _OkHandler)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        traceroot.initialize(
            api_key="tr-test-key",
            host_url=f"http://127.0.0.1:{port}",
            timeout=5.0,
            flush_interval=60.0,
        )

        @observe(name="fast_op", type="span")
        def work() -> str:
            return "done"

        assert work() == "done"

        start = time.monotonic()
        flushed = traceroot.flush(timeout=2.0)
        elapsed = time.monotonic() - start

        assert flushed is True
        assert elapsed < 2.0
    finally:
        httpd.shutdown()
        httpd.server_close()
        reset_traceroot()


def test_flush_default_timeout_uses_shorter_cap_and_respects_client_timeout(memory_exporter):
    """Default flush() caps wait at DEFAULT_FLUSH_TIMEOUT and honors tighter client timeout."""
    try:
        client = traceroot.initialize(
            api_key="tr-test-key",
            host_url="http://127.0.0.1:9",
            timeout=30.0,
            flush_interval=60.0,
        )
        with patch.object(client._span_processor, "force_flush", return_value=True) as mock_ff:
            assert traceroot.flush() is True
            mock_ff.assert_called_once_with(int(DEFAULT_FLUSH_TIMEOUT * 1000))

        reset_traceroot()
        client = traceroot.initialize(
            api_key="tr-test-key",
            host_url="http://127.0.0.1:9",
            timeout=2.0,
            flush_interval=60.0,
        )
        with patch.object(client._span_processor, "force_flush", return_value=True) as mock_ff:
            assert traceroot.flush() is True
            mock_ff.assert_called_once_with(2000)

        with patch.object(client._span_processor, "force_flush", return_value=True) as mock_ff:
            assert traceroot.flush(timeout=1.5) is True
            mock_ff.assert_called_once_with(1500)
    finally:
        reset_traceroot()


@pytest.mark.parametrize("bad_timeout", [0, -1, -0.5, float("nan"), float("inf"), True, False])
def test_flush_rejects_invalid_timeout(memory_exporter, bad_timeout: float):
    try:
        traceroot.initialize(
            api_key="tr-test-key",
            host_url="http://127.0.0.1:9",
            flush_interval=60.0,
        )
        with pytest.raises(ValueError, match="positive finite"):
            traceroot.flush(timeout=bad_timeout)
    finally:
        reset_traceroot()


def test_flush_returns_true_when_disabled_or_uninitialized(memory_exporter):
    assert traceroot.flush() is True
    with pytest.raises(ValueError, match="positive finite"):
        traceroot.flush(timeout=0)

    traceroot.initialize(api_key="tr-test-key", enabled=False)
    assert traceroot.flush(timeout=1.0) is True
    with pytest.raises(ValueError, match="positive finite"):
        traceroot.flush(timeout=0)
    reset_traceroot()
