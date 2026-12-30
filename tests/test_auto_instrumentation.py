"""Tests for auto-instrumentation registry and initialization."""

from unittest.mock import MagicMock, patch

import pytest
from opentelemetry.sdk.trace import TracerProvider

import traceroot
from tests.utils import reset_traceroot
from traceroot.instrumentation._instrumentors import (
    AgentFrameworkInstrumentor,
    AutogenInstrumentor,
    PydanticAIInstrumentor,
)
from traceroot.instrumentation.registry import (
    _BUILTIN_REGISTRY,
    Integration,
    _is_package_installed,
    initialize_integrations,
)

# =============================================================================
# Integration enum
# =============================================================================


def test_integration_enum_values():
    assert Integration.OPENAI == "openai"
    assert Integration.ANTHROPIC == "anthropic"
    assert Integration.LANGCHAIN == "langchain"
    assert Integration.GOOGLE_GENAI == "google_genai"
    assert Integration.OPENAI_AGENTS == "openai_agents"
    assert Integration.CREWAI == "crewai"
    assert Integration.LLAMA_INDEX == "llama_index"
    assert Integration.DSPY == "dspy"
    assert Integration.PYDANTIC_AI == "pydantic_ai"
    assert Integration.BEDROCK == "bedrock"


def test_integration_exported_from_traceroot():
    assert traceroot.Integration is Integration


# =============================================================================
# Package gating: an entry must gate on the distribution the instrumentor
# actually patches, not on an umbrella package that is merely conventional.
# =============================================================================


def test_langchain_gates_on_langchain_core():
    """The LangChain instrumentor patches `langchain_core.callbacks` (its `_MODULE` is
    "langchain_core"), so langchain-core alone must enable the integration.

    Regression: gating on the umbrella `langchain` distribution silently skipped
    instrumentation for LangGraph apps, which install langchain-core + langgraph +
    provider packages and have no reason to pull in `langchain`. The whole agent went
    untraced -- eval task spans arrived with no children and no cost.
    """
    entry = _BUILTIN_REGISTRY[Integration.LANGCHAIN]
    assert "langchain-core" in entry.all_packages
    # langchain-core must be FIRST: the skip warning builds its "pip install X" hint
    # from all_packages[0], so a wrong primary sends users to the wrong package.
    assert entry.all_packages[0] == "langchain-core"
    # The umbrella package must still satisfy the gate for existing installs.
    assert "langchain" in entry.all_packages


@patch("traceroot.instrumentation.registry._is_package_installed")
def test_langchain_instruments_with_only_langchain_core_installed(mock_installed):
    """End-to-end of the above through initialize_integrations: a LangGraph-style
    install (langchain-core present, umbrella `langchain` absent) must instrument."""
    mock_installed.side_effect = lambda pkg: pkg == "langchain-core"

    mock_instrumentor = MagicMock()
    mock_module = MagicMock()
    mock_module.LangChainInstrumentor = MagicMock(return_value=mock_instrumentor)

    provider = TracerProvider()
    with patch("importlib.import_module", return_value=mock_module):
        result = initialize_integrations(
            tracer_provider=provider,
            integrations=[Integration.LANGCHAIN],
        )

    assert result == [Integration.LANGCHAIN]
    mock_instrumentor.instrument.assert_called_once_with(tracer_provider=provider)


def test_dspy_accepts_legacy_distribution_name():
    """DSPy ships the same release as both `dspy` and the legacy `dspy-ai`."""
    assert set(_BUILTIN_REGISTRY[Integration.DSPY].all_packages) == {"dspy", "dspy-ai"}


# =============================================================================
# _is_package_installed
# =============================================================================


def test_is_package_installed_for_installed_package():
    assert _is_package_installed("opentelemetry-api") is True


def test_is_package_installed_for_missing_package():
    assert _is_package_installed("nonexistent-package-xyz-12345") is False


# =============================================================================
# initialize_integrations
# =============================================================================


def test_empty_integrations_returns_empty():
    provider = TracerProvider()
    result = initialize_integrations(tracer_provider=provider, integrations=[])
    assert result == []


@patch("traceroot.instrumentation.registry._is_package_installed")
def test_warns_and_skips_if_library_not_installed(mock_installed, caplog):
    import logging

    mock_installed.return_value = False

    provider = TracerProvider()
    with caplog.at_level(logging.WARNING, logger="traceroot.instrumentation.registry"):
        result = initialize_integrations(
            tracer_provider=provider,
            integrations=[Integration.OPENAI],
        )

    assert result == []
    assert "skipping" in caplog.text
    assert "openai" in caplog.text


@patch("traceroot.instrumentation.registry._is_package_installed")
def test_integrations_with_enum_values(mock_installed):
    mock_installed.return_value = True
    mock_instrumentor = MagicMock()
    mock_cls = MagicMock(return_value=mock_instrumentor)
    mock_module = MagicMock()
    mock_module.OpenAIInstrumentor = mock_cls

    provider = TracerProvider()

    with patch("importlib.import_module", return_value=mock_module):
        result = initialize_integrations(
            tracer_provider=provider,
            integrations=[Integration.OPENAI],
        )

    assert result == [Integration.OPENAI]
    mock_instrumentor.instrument.assert_called_once_with(tracer_provider=provider)


@patch("traceroot.instrumentation.registry._is_package_installed")
def test_integrations_multiple_enums(mock_installed):
    mock_installed.return_value = True
    mock_instrumentor = MagicMock()
    mock_cls = MagicMock(return_value=mock_instrumentor)
    mock_module = MagicMock()
    mock_module.OpenAIInstrumentor = mock_cls
    mock_module.AnthropicInstrumentor = mock_cls

    provider = TracerProvider()

    with patch("importlib.import_module", return_value=mock_module):
        result = initialize_integrations(
            tracer_provider=provider,
            integrations=[Integration.OPENAI, Integration.ANTHROPIC],
        )

    assert Integration.OPENAI in result
    assert Integration.ANTHROPIC in result


@patch("traceroot.instrumentation.registry._is_package_installed")
def test_crewai_integration_uses_crewai_instrumentor(mock_installed):
    mock_installed.return_value = True
    mock_instrumentor = MagicMock()
    mock_cls = MagicMock(return_value=mock_instrumentor)
    mock_module = MagicMock()
    mock_module.CrewAIInstrumentor = mock_cls

    provider = TracerProvider()

    with patch("importlib.import_module", return_value=mock_module):
        result = initialize_integrations(
            tracer_provider=provider,
            integrations=[Integration.CREWAI],
        )

    assert result == [Integration.CREWAI]
    mock_instrumentor.instrument.assert_called_once_with(tracer_provider=provider)


@patch("traceroot.instrumentation.registry._is_package_installed")
def test_crewai_missing_warns_and_skips(mock_installed, caplog):
    import logging

    mock_installed.return_value = False

    provider = TracerProvider()
    with caplog.at_level(logging.WARNING, logger="traceroot.instrumentation.registry"):
        result = initialize_integrations(
            tracer_provider=provider,
            integrations=[Integration.CREWAI],
        )

    assert result == []
    assert "skipping" in caplog.text
    assert "crewai" in caplog.text


@patch("traceroot.instrumentation.registry._is_package_installed")
def test_crewai_can_be_requested_with_other_integrations(mock_installed):
    mock_installed.return_value = True

    def import_module(name):
        module = MagicMock()
        if name == "openinference.instrumentation.crewai":
            module.CrewAIInstrumentor = MagicMock(return_value=MagicMock())
        elif name == "openinference.instrumentation.openai":
            module.OpenAIInstrumentor = MagicMock(return_value=MagicMock())
        else:
            raise AssertionError(f"unexpected module import: {name}")
        return module

    provider = TracerProvider()

    with patch("importlib.import_module", side_effect=import_module):
        result = initialize_integrations(
            tracer_provider=provider,
            integrations=[Integration.OPENAI, Integration.CREWAI],
        )

    assert result == [Integration.OPENAI, Integration.CREWAI]


# =============================================================================
# LlamaIndex integration
# =============================================================================


@patch("traceroot.instrumentation.registry._is_package_installed")
def test_llamaindex_integration_uses_llamaindex_instrumentor(mock_installed):
    mock_installed.return_value = True
    mock_instrumentor = MagicMock()
    mock_cls = MagicMock(return_value=mock_instrumentor)
    mock_module = MagicMock()
    mock_module.LlamaIndexInstrumentor = mock_cls

    provider = TracerProvider()

    with patch("importlib.import_module", return_value=mock_module):
        result = initialize_integrations(
            tracer_provider=provider,
            integrations=[Integration.LLAMA_INDEX],
        )

    assert result == [Integration.LLAMA_INDEX]
    mock_cls.assert_called_once()
    mock_instrumentor.instrument.assert_called_once_with(tracer_provider=provider)


@patch("traceroot.instrumentation.registry._is_package_installed")
def test_llamaindex_missing_warns_and_skips(mock_installed, caplog):
    import logging

    mock_installed.return_value = False

    provider = TracerProvider()
    with caplog.at_level(logging.WARNING, logger="traceroot.instrumentation.registry"):
        result = initialize_integrations(
            tracer_provider=provider,
            integrations=[Integration.LLAMA_INDEX],
        )

    assert result == []
    assert "skipping" in caplog.text
    assert "llama-index-core" in caplog.text


@patch("traceroot.instrumentation.registry._is_package_installed")
def test_llamaindex_can_be_requested_with_other_integrations(mock_installed):
    mock_installed.return_value = True

    def import_module(name):
        module = MagicMock()
        if name == "openinference.instrumentation.llama_index":
            module.LlamaIndexInstrumentor = MagicMock(return_value=MagicMock())
        elif name == "openinference.instrumentation.openai":
            module.OpenAIInstrumentor = MagicMock(return_value=MagicMock())
        else:
            raise AssertionError(f"unexpected module import: {name}")
        return module

    provider = TracerProvider()

    with patch("importlib.import_module", side_effect=import_module):
        result = initialize_integrations(
            tracer_provider=provider,
            integrations=[Integration.OPENAI, Integration.LLAMA_INDEX],
        )

    assert result == [Integration.OPENAI, Integration.LLAMA_INDEX]


@patch("traceroot.instrumentation.registry._is_package_installed")
def test_failed_instrumentation_continues(mock_installed):
    """If one instrumentor fails, others still get instrumented."""
    mock_installed.return_value = True

    provider = TracerProvider()

    with patch("importlib.import_module", side_effect=ImportError("no module")):
        result = initialize_integrations(
            tracer_provider=provider,
            integrations=[Integration.OPENAI],
        )

    # Failed but didn't raise — just not in results
    assert result == []


# =============================================================================
# TracerootClient integration
# =============================================================================


@patch("traceroot.instrumentation.registry.initialize_integrations")
@patch("opentelemetry.trace.set_tracer_provider")
def test_client_calls_initialize_integrations(mock_set_provider, mock_init):
    mock_init.return_value = []
    reset_traceroot()

    traceroot.initialize(
        api_key="test-key",
        integrations=[Integration.OPENAI, Integration.LANGCHAIN],
    )

    mock_init.assert_called_once()
    _, kwargs = mock_init.call_args
    assert kwargs["integrations"] == [Integration.OPENAI, Integration.LANGCHAIN]


@patch("opentelemetry.trace.set_tracer_provider")
def test_client_skips_instrumentation_when_not_requested(mock_set_provider):
    reset_traceroot()

    with patch("traceroot.instrumentation.registry.initialize_integrations") as mock_init:
        traceroot.initialize(api_key="test-key")
        mock_init.assert_not_called()


def test_client_skips_instrumentation_when_disabled():
    reset_traceroot()

    with patch("traceroot.instrumentation.registry.initialize_integrations") as mock_init:
        traceroot.initialize(enabled=False, integrations=[Integration.OPENAI])
        mock_init.assert_not_called()


# =============================================================================
# Agno integration
# =============================================================================


def test_agno_integration_enum_value():
    assert Integration.AGNO == "agno"


@patch("traceroot.instrumentation.registry._is_package_installed")
def test_agno_integration_uses_agno_instrumentor(mock_installed):
    mock_installed.return_value = True
    mock_instrumentor = MagicMock()
    mock_cls = MagicMock(return_value=mock_instrumentor)
    mock_module = MagicMock()
    mock_module.AgnoInstrumentor = mock_cls

    provider = TracerProvider()

    with patch("importlib.import_module", return_value=mock_module):
        result = initialize_integrations(
            tracer_provider=provider,
            integrations=[Integration.AGNO],
        )

    assert result == [Integration.AGNO]
    mock_instrumentor.instrument.assert_called_once_with(tracer_provider=provider)


@patch("traceroot.instrumentation.registry._is_package_installed")
def test_agno_missing_warns_and_skips(mock_installed, caplog):
    import logging

    mock_installed.return_value = False

    provider = TracerProvider()
    with caplog.at_level(logging.WARNING, logger="traceroot.instrumentation.registry"):
        result = initialize_integrations(
            tracer_provider=provider,
            integrations=[Integration.AGNO],
        )

    assert result == []
    assert "skipping" in caplog.text
    assert "agno" in caplog.text


# =============================================================================
# Groq integration
# =============================================================================


def test_groq_integration_enum_value():
    assert Integration.GROQ == "groq"


@patch("traceroot.instrumentation.registry._is_package_installed")
def test_groq_integration_uses_groq_instrumentor(mock_installed):
    mock_installed.return_value = True
    mock_instrumentor = MagicMock()
    mock_cls = MagicMock(return_value=mock_instrumentor)
    mock_module = MagicMock()
    mock_module.GroqInstrumentor = mock_cls

    provider = TracerProvider()

    with patch("importlib.import_module", return_value=mock_module):
        result = initialize_integrations(
            tracer_provider=provider,
            integrations=[Integration.GROQ],
        )

    assert result == [Integration.GROQ]
    mock_instrumentor.instrument.assert_called_once_with(tracer_provider=provider)


@patch("traceroot.instrumentation.registry._is_package_installed")
def test_groq_missing_warns_and_skips(mock_installed, caplog):
    import logging

    mock_installed.return_value = False

    provider = TracerProvider()
    with caplog.at_level(logging.WARNING, logger="traceroot.instrumentation.registry"):
        result = initialize_integrations(
            tracer_provider=provider,
            integrations=[Integration.GROQ],
        )

    assert result == []
    assert "skipping" in caplog.text
    assert "groq" in caplog.text


# =============================================================================
# DSPy integration
# =============================================================================


def test_dspy_integration_enum_value():
    assert Integration.DSPY == "dspy"


@patch("traceroot.instrumentation.registry._is_package_installed")
def test_dspy_integration_uses_dspy_instrumentor(mock_installed):
    mock_installed.return_value = True
    mock_instrumentor = MagicMock()
    mock_cls = MagicMock(return_value=mock_instrumentor)
    mock_module = MagicMock()
    mock_module.DSPyInstrumentor = mock_cls

    provider = TracerProvider()

    with patch("importlib.import_module", return_value=mock_module):
        result = initialize_integrations(
            tracer_provider=provider,
            integrations=[Integration.DSPY],
        )

    assert result == [Integration.DSPY]
    mock_instrumentor.instrument.assert_called_once_with(tracer_provider=provider)


@patch("traceroot.instrumentation.registry._is_package_installed")
def test_dspy_missing_warns_and_skips(mock_installed, caplog):
    import logging

    mock_installed.return_value = False

    provider = TracerProvider()
    with caplog.at_level(logging.WARNING, logger="traceroot.instrumentation.registry"):
        result = initialize_integrations(
            tracer_provider=provider,
            integrations=[Integration.DSPY],
        )

    assert result == []
    assert "skipping" in caplog.text
    assert "dspy" in caplog.text


# =============================================================================
# Mistral integration
# =============================================================================


def test_mistral_integration_enum_value():
    assert Integration.MISTRAL == "mistral"


@patch("traceroot.instrumentation.registry._is_package_installed")
def test_mistral_integration_uses_mistralai_instrumentor(mock_installed):
    mock_installed.return_value = True
    mock_instrumentor = MagicMock()
    mock_cls = MagicMock(return_value=mock_instrumentor)
    mock_module = MagicMock()
    mock_module.MistralAIInstrumentor = mock_cls

    provider = TracerProvider()

    with patch("importlib.import_module", return_value=mock_module):
        result = initialize_integrations(
            tracer_provider=provider,
            integrations=[Integration.MISTRAL],
        )

    assert result == [Integration.MISTRAL]
    mock_instrumentor.instrument.assert_called_once_with(tracer_provider=provider)


@patch("traceroot.instrumentation.registry._is_package_installed")
def test_mistral_missing_warns_and_skips(mock_installed, caplog):
    import logging

    mock_installed.return_value = False

    provider = TracerProvider()
    with caplog.at_level(logging.WARNING, logger="traceroot.instrumentation.registry"):
        result = initialize_integrations(
            tracer_provider=provider,
            integrations=[Integration.MISTRAL],
        )

    assert result == []
    assert "skipping" in caplog.text
    assert "mistralai" in caplog.text


# =============================================================================
# Pydantic AI integration
# =============================================================================


@pytest.fixture(autouse=True)
def reset_custom_instrumentors():
    """Reset adapter instrumentor flags before and after each test."""
    AutogenInstrumentor._instrumented = False
    PydanticAIInstrumentor._instrumented = False
    AgentFrameworkInstrumentor._instrumented = False
    yield
    AutogenInstrumentor._instrumented = False
    PydanticAIInstrumentor._instrumented = False
    AgentFrameworkInstrumentor._instrumented = False


def test_pydantic_ai_integration_enum_value():
    assert Integration.PYDANTIC_AI == "pydantic_ai"


@patch("traceroot.instrumentation.registry._is_package_installed")
def test_pydantic_ai_skipped_if_not_installed(mock_installed, caplog):
    import logging

    mock_installed.return_value = False

    provider = TracerProvider()
    with caplog.at_level(logging.WARNING, logger="traceroot.instrumentation.registry"):
        result = initialize_integrations(
            tracer_provider=provider,
            integrations=[Integration.PYDANTIC_AI],
        )

    assert result == []
    assert "skipping" in caplog.text
    assert "pydantic-ai" in caplog.text


@patch("traceroot.instrumentation.registry._is_package_installed")
def test_pydantic_ai_installs_processor_and_calls_instrument_all(mock_installed):
    import sys

    mock_installed.return_value = True

    mock_processor = MagicMock()
    mock_processor_cls = MagicMock(return_value=mock_processor)
    mock_agent_cls = MagicMock()

    provider = MagicMock(spec=TracerProvider)

    # Pass sys.modules (the object) not "sys.modules" (a string) so patch.dict
    # doesn't try to resolve it via importlib and hit an unrelated mock.
    with patch.dict(
        sys.modules,
        {
            "openinference.instrumentation.pydantic_ai": MagicMock(
                OpenInferenceSpanProcessor=mock_processor_cls
            ),
            "pydantic_ai": MagicMock(Agent=mock_agent_cls),
        },
    ):
        result = initialize_integrations(
            tracer_provider=provider,
            integrations=[Integration.PYDANTIC_AI],
        )

    assert result == [Integration.PYDANTIC_AI]
    mock_processor_cls.assert_called_once_with()
    provider.add_span_processor.assert_called_once_with(mock_processor)
    mock_agent_cls.instrument_all.assert_called_once_with()


@patch("traceroot.instrumentation.registry._is_package_installed")
def test_pydantic_ai_idempotent(mock_installed):
    """Calling initialize_integrations twice must not add the processor twice."""
    import sys

    mock_installed.return_value = True

    mock_processor = MagicMock()
    mock_processor_cls = MagicMock(return_value=mock_processor)
    mock_agent_cls = MagicMock()

    provider = MagicMock(spec=TracerProvider)

    with patch.dict(
        sys.modules,
        {
            "openinference.instrumentation.pydantic_ai": MagicMock(
                OpenInferenceSpanProcessor=mock_processor_cls
            ),
            "pydantic_ai": MagicMock(Agent=mock_agent_cls),
        },
    ):
        initialize_integrations(provider, [Integration.PYDANTIC_AI])
        initialize_integrations(provider, [Integration.PYDANTIC_AI])

    assert provider.add_span_processor.call_count == 1
    assert mock_agent_cls.instrument_all.call_count == 1


@patch("traceroot.instrumentation.registry._is_package_installed")
def test_pydantic_ai_can_be_requested_with_other_integrations(mock_installed):
    import sys

    mock_installed.return_value = True

    mock_oi_processor = MagicMock()
    mock_agent_cls = MagicMock()
    mock_openai_instrumentor = MagicMock()
    mock_openai_cls = MagicMock(return_value=mock_openai_instrumentor)

    provider = MagicMock(spec=TracerProvider)

    # Inject all third-party modules via sys.modules so importlib.import_module
    # finds them via the cache without importing or patching the function itself.
    # traceroot.instrumentation._instrumentors is our own module and imports normally.
    with patch.dict(
        sys.modules,
        {
            "openinference.instrumentation.openai": MagicMock(OpenAIInstrumentor=mock_openai_cls),
            "openinference.instrumentation.pydantic_ai": MagicMock(
                OpenInferenceSpanProcessor=MagicMock(return_value=mock_oi_processor)
            ),
            "pydantic_ai": MagicMock(Agent=mock_agent_cls),
        },
    ):
        result = initialize_integrations(
            provider,
            [Integration.OPENAI, Integration.PYDANTIC_AI],
        )

    assert Integration.OPENAI in result
    assert Integration.PYDANTIC_AI in result
    mock_openai_instrumentor.instrument.assert_called_once_with(tracer_provider=provider)
    provider.add_span_processor.assert_called_once_with(mock_oi_processor)
    mock_agent_cls.instrument_all.assert_called_once_with()


# =============================================================================
# Bedrock integration
# =============================================================================


def test_bedrock_integration_enum_value():
    assert Integration.BEDROCK == "bedrock"


@patch("traceroot.instrumentation.registry._is_package_installed")
def test_bedrock_integration_uses_bedrock_instrumentor(mock_installed):
    mock_installed.return_value = True
    mock_instrumentor = MagicMock()
    mock_cls = MagicMock(return_value=mock_instrumentor)
    mock_module = MagicMock()
    mock_module.BedrockInstrumentor = mock_cls

    provider = TracerProvider()

    with patch("importlib.import_module", return_value=mock_module):
        result = initialize_integrations(
            tracer_provider=provider,
            integrations=[Integration.BEDROCK],
        )

    assert result == [Integration.BEDROCK]
    mock_instrumentor.instrument.assert_called_once_with(tracer_provider=provider)


@patch("traceroot.instrumentation.registry._is_package_installed")
def test_bedrock_missing_warns_and_skips(mock_installed, caplog):
    import logging

    mock_installed.return_value = False

    provider = TracerProvider()
    with caplog.at_level(logging.WARNING, logger="traceroot.instrumentation.registry"):
        result = initialize_integrations(
            tracer_provider=provider,
            integrations=[Integration.BEDROCK],
        )

    assert result == []
    assert "skipping" in caplog.text
    assert "boto3" in caplog.text


# =============================================================================
# Microsoft Agent Framework integration
# =============================================================================


def test_agent_framework_integration_enum_value():
    assert Integration.AGENT_FRAMEWORK == "agent_framework"


@patch("traceroot.instrumentation.registry._is_package_installed")
def test_agent_framework_skipped_if_not_installed(mock_installed, caplog):
    import logging

    mock_installed.return_value = False

    provider = TracerProvider()
    with caplog.at_level(logging.WARNING, logger="traceroot.instrumentation.registry"):
        result = initialize_integrations(
            tracer_provider=provider,
            integrations=[Integration.AGENT_FRAMEWORK],
        )

    assert result == []
    assert "skipping" in caplog.text
    assert "agent-framework-core" in caplog.text


@patch("traceroot.instrumentation.registry._is_package_installed")
def test_agent_framework_installs_processor_and_enables_instrumentation(mock_installed):
    import sys

    mock_installed.return_value = True

    mock_processor = MagicMock()
    mock_processor_cls = MagicMock(return_value=mock_processor)
    mock_enable = MagicMock()

    provider = MagicMock(spec=TracerProvider)

    with patch.dict(
        sys.modules,
        {
            "openinference.instrumentation.agent_framework": MagicMock(
                AgentFrameworkToOpenInferenceProcessor=mock_processor_cls
            ),
            "agent_framework.observability": MagicMock(enable_instrumentation=mock_enable),
        },
    ):
        result = initialize_integrations(
            tracer_provider=provider,
            integrations=[Integration.AGENT_FRAMEWORK],
        )

    assert result == [Integration.AGENT_FRAMEWORK]
    mock_processor_cls.assert_called_once_with()
    provider.add_span_processor.assert_called_once_with(mock_processor)
    mock_enable.assert_called_once_with(enable_sensitive_data=True)


@patch("traceroot.instrumentation.registry._is_package_installed")
def test_agent_framework_idempotent(mock_installed):
    """Calling initialize_integrations twice must not re-register the processor."""
    import sys

    mock_installed.return_value = True

    mock_processor = MagicMock()
    mock_processor_cls = MagicMock(return_value=mock_processor)
    mock_enable = MagicMock()

    provider = MagicMock(spec=TracerProvider)

    with patch.dict(
        sys.modules,
        {
            "openinference.instrumentation.agent_framework": MagicMock(
                AgentFrameworkToOpenInferenceProcessor=mock_processor_cls
            ),
            "agent_framework.observability": MagicMock(enable_instrumentation=mock_enable),
        },
    ):
        initialize_integrations(provider, [Integration.AGENT_FRAMEWORK])
        initialize_integrations(provider, [Integration.AGENT_FRAMEWORK])

    assert provider.add_span_processor.call_count == 1
    assert mock_enable.call_count == 1


# =============================================================================
# OpenAI Agents SDK tracing disabled: warn instead of silently sending nothing
# =============================================================================


@pytest.fixture
def reset_agents_tracing_warning(monkeypatch):
    from traceroot.instrumentation import registry

    monkeypatch.setattr(registry, "_openai_agents_tracing_warning_shown", False)
    monkeypatch.delenv("OPENAI_AGENTS_DISABLE_TRACING", raising=False)
    return registry


def _mock_agents_tracing(disabled):
    import sys
    import types

    provider = MagicMock()
    provider.is_disabled.return_value = disabled
    module = types.ModuleType("agents.tracing")
    module.get_trace_provider = MagicMock(return_value=provider)
    return patch.dict(sys.modules, {"agents.tracing": module})


def test_warns_once_when_openai_agents_tracing_disabled(reset_agents_tracing_warning, caplog):
    import logging

    registry = reset_agents_tracing_warning
    with (
        _mock_agents_tracing(disabled=True),
        caplog.at_level(logging.WARNING, logger="traceroot.instrumentation.registry"),
    ):
        registry.warn_if_openai_agents_tracing_disabled()
        registry.warn_if_openai_agents_tracing_disabled()

    assert caplog.text.count("OpenAI Agents SDK tracing is disabled") == 1
    assert "set_tracing_disabled(False)" in caplog.text


def test_no_warning_when_openai_agents_tracing_enabled(reset_agents_tracing_warning, caplog):
    import logging

    registry = reset_agents_tracing_warning
    with (
        _mock_agents_tracing(disabled=False),
        caplog.at_level(logging.WARNING, logger="traceroot.instrumentation.registry"),
    ):
        registry.warn_if_openai_agents_tracing_disabled()

    assert "tracing is disabled" not in caplog.text


def test_warns_from_env_var_without_is_disabled(reset_agents_tracing_warning, caplog, monkeypatch):
    """Older openai-agents versions have no is_disabled(); the env var still applies."""
    import logging
    import sys
    import types

    registry = reset_agents_tracing_warning
    monkeypatch.setenv("OPENAI_AGENTS_DISABLE_TRACING", "1")
    module = types.ModuleType("agents.tracing")
    module.get_trace_provider = MagicMock(return_value=object())  # no is_disabled
    with (
        patch.dict(sys.modules, {"agents.tracing": module}),
        caplog.at_level(logging.WARNING, logger="traceroot.instrumentation.registry"),
    ):
        registry.warn_if_openai_agents_tracing_disabled()

    assert "OpenAI Agents SDK tracing is disabled" in caplog.text


def test_no_warning_and_no_crash_when_detection_fails(reset_agents_tracing_warning, caplog):
    import logging
    import sys
    import types

    registry = reset_agents_tracing_warning
    module = types.ModuleType("agents.tracing")
    module.get_trace_provider = MagicMock(side_effect=RuntimeError("boom"))
    with (
        patch.dict(sys.modules, {"agents.tracing": module}),
        caplog.at_level(logging.WARNING, logger="traceroot.instrumentation.registry"),
    ):
        registry.warn_if_openai_agents_tracing_disabled()

    assert "tracing is disabled" not in caplog.text


@patch("traceroot.instrumentation.registry._is_package_installed")
def test_initialize_openai_agents_warns_when_tracing_disabled(
    mock_installed, reset_agents_tracing_warning, caplog
):
    import logging

    mock_installed.return_value = True
    mock_module = MagicMock()
    mock_module.OpenAIAgentsInstrumentor = MagicMock(return_value=MagicMock())

    with (
        _mock_agents_tracing(disabled=True),
        patch("importlib.import_module", return_value=mock_module),
        caplog.at_level(logging.WARNING, logger="traceroot.instrumentation.registry"),
    ):
        result = initialize_integrations(
            tracer_provider=TracerProvider(),
            integrations=[Integration.OPENAI_AGENTS],
        )

    assert result == [Integration.OPENAI_AGENTS]
    assert "OpenAI Agents SDK tracing is disabled" in caplog.text


def test_client_flush_warns_when_disabled_after_initialize(reset_agents_tracing_warning, caplog):
    """The reported repro disables tracing after initialize(); flush must still warn, once."""
    import logging

    from traceroot.client import TracerootClient

    client = TracerootClient(enabled=False)
    client._instrumented = [Integration.OPENAI_AGENTS]

    with (
        _mock_agents_tracing(disabled=True),
        caplog.at_level(logging.WARNING, logger="traceroot.instrumentation.registry"),
    ):
        client.flush()
        client.shutdown()

    assert caplog.text.count("OpenAI Agents SDK tracing is disabled") == 1
