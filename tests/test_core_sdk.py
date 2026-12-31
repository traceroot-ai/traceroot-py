"""Core SDK tests - initialization, singleton, shutdown."""

import subprocess
import sys

import pytest

import traceroot
from tests.utils import reset_traceroot
from traceroot.client import TracerootClient
from traceroot.constants import DEFAULT_FLUSH_AT, DEFAULT_FLUSH_INTERVAL, DEFAULT_TIMEOUT


def test_initialize_returns_client():
    """Test initialize() returns a client instance."""
    reset_traceroot()
    client = traceroot.initialize(api_key="test-key", enabled=False)

    assert client is not None
    assert traceroot.get_client() is client


def test_disabled_without_api_key():
    """Test client is disabled when no API key provided."""
    reset_traceroot()
    client = traceroot.initialize()

    assert client.enabled is False


def test_reinitialize_is_noop():
    """Test re-initializing returns the same client without replacing it."""
    reset_traceroot()

    client1 = traceroot.initialize(api_key="key1", enabled=False)
    client2 = traceroot.initialize(api_key="key2", enabled=False)

    assert client2 is client1
    assert traceroot.get_client() is client1


def test_shutdown():
    """Test shutdown() marks client as not initialized."""
    reset_traceroot()

    traceroot.initialize(api_key="test-key", enabled=False)
    traceroot.shutdown()

    assert traceroot.get_client()._initialized is False


@pytest.mark.parametrize(
    ("name", "bad", "attr", "default"),
    [
        ("TRACEROOT_FLUSH_INTERVAL", "5sec", "flush_interval", DEFAULT_FLUSH_INTERVAL),
        ("TRACEROOT_FLUSH_AT", "100.5", "batch_size", DEFAULT_FLUSH_AT),
        ("TRACEROOT_TIMEOUT", "30s", "timeout", DEFAULT_TIMEOUT),
        ("TRACEROOT_TIMEOUT", "nan", "timeout", DEFAULT_TIMEOUT),
        ("TRACEROOT_FLUSH_INTERVAL", "inf", "flush_interval", DEFAULT_FLUSH_INTERVAL),
    ],
)
def test_bad_numeric_env_var_falls_back_to_default(monkeypatch, caplog, name, bad, attr, default):
    """A typo in a numeric env var warns and keeps the default instead of raising."""
    reset_traceroot()
    monkeypatch.setenv(name, bad)

    client = traceroot.initialize(api_key="test-key", enabled=False)

    assert getattr(client, attr) == default
    assert name in caplog.text


@pytest.mark.parametrize(
    ("name", "value", "attr", "expected"),
    [
        ("TRACEROOT_FLUSH_INTERVAL", "2.5", "flush_interval", 2.5),
        ("TRACEROOT_FLUSH_AT", "42", "batch_size", 42),
        ("TRACEROOT_TIMEOUT", "12.5", "timeout", 12.5),
    ],
)
def test_valid_numeric_env_var(monkeypatch, name, value, attr, expected):
    monkeypatch.setenv(name, value)

    client = TracerootClient(api_key="test-key", enabled=False)

    assert getattr(client, attr) == expected


@pytest.mark.parametrize(
    ("name", "argument", "value", "attr"),
    [
        ("TRACEROOT_FLUSH_INTERVAL", "flush_interval", 2.5, "flush_interval"),
        ("TRACEROOT_FLUSH_AT", "batch_size", 42, "batch_size"),
        ("TRACEROOT_TIMEOUT", "timeout", 12.5, "timeout"),
    ],
)
def test_explicit_numeric_argument_overrides_invalid_env(
    monkeypatch, caplog, name, argument, value, attr
):
    monkeypatch.setenv(name, "invalid")

    client = TracerootClient(api_key="test-key", enabled=False, **{argument: value})

    assert getattr(client, attr) == value
    assert name not in caplog.text


@pytest.mark.parametrize(
    ("name", "bad"),
    [
        ("TRACEROOT_FLUSH_INTERVAL", "5sec"),
        ("TRACEROOT_FLUSH_AT", "100.5"),
        ("TRACEROOT_TIMEOUT", "30s"),
        ("TRACEROOT_FLUSH_INTERVAL", "inf"),
        ("TRACEROOT_TIMEOUT", "nan"),
    ],
)
def test_observe_auto_initializes_with_bad_numeric_env(monkeypatch, name, bad):
    monkeypatch.setenv("TRACEROOT_API_KEY", "test-key")
    monkeypatch.setenv("TRACEROOT_ENABLED", "true")
    monkeypatch.setenv(name, bad)
    # A subprocess isolates OpenTelemetry's set-once global provider.
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import traceroot
import traceroot.transport.span_processor as processor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

processor.OTLPSpanExporter = lambda **kwargs: InMemorySpanExporter()

@traceroot.observe()
def work():
    return 42

assert work() == 42
assert traceroot.get_client()._initialized is True
traceroot.shutdown()
""",
        ],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert name in result.stderr
