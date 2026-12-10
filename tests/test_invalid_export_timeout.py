"""Invalid HTTP export timeouts fail at initialization, not on the first batch."""

import pytest

from traceroot.transport.span_processor import TracerootSpanProcessor


@pytest.mark.parametrize("timeout", [0, -1])
@pytest.mark.parametrize("via_env", [False, True])
def test_nonpositive_export_timeout_is_rejected(timeout, via_env, monkeypatch):
    kwargs = {} if via_env else {"timeout": timeout}
    if via_env:
        monkeypatch.setenv("TRACEROOT_TIMEOUT", str(timeout))

    with pytest.raises(ValueError, match="export timeout must be greater than zero"):
        processor = TracerootSpanProcessor(
            api_key="test-key", host_url="http://localhost:9999", **kwargs
        )
        processor.shutdown()
