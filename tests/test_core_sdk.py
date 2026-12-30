"""Core SDK tests - initialization, singleton, shutdown."""

import pytest

import traceroot
from tests.utils import reset_traceroot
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
