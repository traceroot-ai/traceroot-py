"""Tests for TracerootSpanProcessor configuration.

Covers:
  - The HTTP export timeout keeps fractional seconds instead of being
    truncated to an int (a 0.5s timeout used to become 0 and drop all spans)
  - TRACEROOT_TIMEOUT is parsed as a float
"""

from unittest.mock import patch

import pytest
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from traceroot.transport.span_processor import TracerootSpanProcessor


def _build_processor(**kwargs):
    """Build a processor while capturing the OTLP exporter constructor call."""
    exporter = InMemorySpanExporter()
    with patch(
        "traceroot.transport.span_processor.OTLPSpanExporter",
        return_value=exporter,
    ) as exporter_cls:
        processor = TracerootSpanProcessor(
            api_key="test-key",
            host_url="http://localhost:9999",
            **kwargs,
        )
    return processor, exporter_cls


@pytest.mark.parametrize("timeout", [0.5, 2.5])
def test_explicit_timeout_keeps_fractional_seconds(timeout):
    processor, exporter_cls = _build_processor(timeout=timeout)
    try:
        assert exporter_cls.call_args.kwargs["timeout"] == timeout
    finally:
        processor.shutdown()


def test_env_timeout_keeps_fractional_seconds(monkeypatch):
    monkeypatch.setenv("TRACEROOT_TIMEOUT", "0.5")
    processor, exporter_cls = _build_processor()
    try:
        assert exporter_cls.call_args.kwargs["timeout"] == 0.5
    finally:
        processor.shutdown()


@pytest.mark.parametrize("timeout", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_explicit_timeout_is_rejected(timeout):
    with pytest.raises(ValueError, match="timeout must be a finite"):
        _build_processor(timeout=timeout)


@pytest.mark.parametrize("value", ["nan", "inf", "-inf"])
def test_non_finite_env_timeout_is_rejected(monkeypatch, value):
    monkeypatch.setenv("TRACEROOT_TIMEOUT", value)
    with pytest.raises(ValueError, match="timeout must be a finite"):
        _build_processor()
