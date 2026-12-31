"""Instrumentor registry and initialization logic."""

from __future__ import annotations

import importlib
import importlib.metadata
import logging
import os
from collections.abc import Callable, Container, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING, Any

from opentelemetry import trace
from wrapt import wrap_function_wrapper

if TYPE_CHECKING:
    from openinference.instrumentation import TraceConfig
    from opentelemetry.sdk.trace import TracerProvider

logger = logging.getLogger(__name__)


class Integration(StrEnum):
    """Supported auto-instrumentation targets."""

    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    LANGCHAIN = "langchain"
    GOOGLE_GENAI = "google_genai"
    CREWAI = "crewai"
    OPENAI_AGENTS = "openai_agents"
    CLAUDE_AGENT_SDK = "claude_agent_sdk"
    LLAMA_INDEX = "llama_index"
    AUTOGEN = "autogen"
    AGNO = "agno"
    GROQ = "groq"
    DSPY = "dspy"
    GOOGLE_ADK = "google_adk"
    MISTRAL = "mistral"
    PYDANTIC_AI = "pydantic_ai"
    BEDROCK = "bedrock"
    AGENT_FRAMEWORK = "agent_framework"


@dataclass
class InstrumentorEntry:
    """Registry entry: import module_path, get class_name, call .instrument()."""

    package: str
    module_path: str
    class_name: str
    # Alternative package names that also provide this integration (e.g. slim variants).
    # The integration is considered available if *any* of package or alt_packages is installed.
    alt_packages: tuple[str, ...] = field(default_factory=tuple)
    # Leave out llm.input_messages.* / llm.output_messages.* by default. On a long conversation
    # they fill OTel's 128-attribute limit and push out input.value, the model or the token counts.
    hide_messages: bool = False

    @property
    def all_packages(self) -> tuple[str, ...]:
        return (self.package,) + self.alt_packages


_BUILTIN_REGISTRY: dict[Integration, InstrumentorEntry] = {
    Integration.OPENAI: InstrumentorEntry(
        package="openai",
        module_path="openinference.instrumentation.openai",
        class_name="OpenAIInstrumentor",
        hide_messages=True,
    ),
    Integration.ANTHROPIC: InstrumentorEntry(
        package="anthropic",
        module_path="openinference.instrumentation.anthropic",
        class_name="AnthropicInstrumentor",
        hide_messages=True,
    ),
    Integration.LANGCHAIN: InstrumentorEntry(
        # The instrumentor patches `langchain_core.callbacks.BaseCallbackManager`
        # (its `_MODULE` is "langchain_core"), so langchain-core is the real
        # dependency. The umbrella `langchain` distribution is optional: a LangGraph
        # app typically installs only langchain-core + langgraph + provider packages,
        # and gating on `langchain` skipped instrumentation for those apps entirely.
        package="langchain-core",
        module_path="traceroot.instrumentation.langchain",
        class_name="LangChainInstrumentor",
        alt_packages=("langchain",),
        hide_messages=True,
    ),
    Integration.GOOGLE_GENAI: InstrumentorEntry(
        package="google-genai",
        module_path="openinference.instrumentation.google_genai",
        class_name="GoogleGenAIInstrumentor",
    ),
    Integration.CREWAI: InstrumentorEntry(
        package="crewai",
        module_path="openinference.instrumentation.crewai",
        class_name="CrewAIInstrumentor",
    ),
    Integration.OPENAI_AGENTS: InstrumentorEntry(
        package="openai-agents",
        module_path="openinference.instrumentation.openai_agents",
        class_name="OpenAIAgentsInstrumentor",
        hide_messages=True,
    ),
    Integration.CLAUDE_AGENT_SDK: InstrumentorEntry(
        package="claude-agent-sdk",
        module_path="openinference.instrumentation.claude_agent_sdk",
        class_name="ClaudeAgentSDKInstrumentor",
    ),
    Integration.LLAMA_INDEX: InstrumentorEntry(
        package="llama-index-core",
        module_path="openinference.instrumentation.llama_index",
        class_name="LlamaIndexInstrumentor",
        hide_messages=True,
    ),
    Integration.AUTOGEN: InstrumentorEntry(
        package="ag2",
        module_path="traceroot.instrumentation._instrumentors",
        class_name="AutogenInstrumentor",
    ),
    Integration.AGNO: InstrumentorEntry(
        package="agno",
        module_path="openinference.instrumentation.agno",
        class_name="AgnoInstrumentor",
        hide_messages=True,
    ),
    Integration.GROQ: InstrumentorEntry(
        package="groq",
        module_path="openinference.instrumentation.groq",
        class_name="GroqInstrumentor",
    ),
    Integration.DSPY: InstrumentorEntry(
        package="dspy",
        module_path="openinference.instrumentation.dspy",
        class_name="DSPyInstrumentor",
        # DSPy publishes the same release under both names (`dspy-ai` is the legacy
        # distribution), so accept either.
        alt_packages=("dspy-ai",),
    ),
    Integration.GOOGLE_ADK: InstrumentorEntry(
        package="google-adk",
        module_path="traceroot.instrumentation.google_adk",
        class_name="GoogleADKInstrumentor",
        hide_messages=True,
    ),
    Integration.MISTRAL: InstrumentorEntry(
        package="mistralai",
        module_path="openinference.instrumentation.mistralai",
        class_name="MistralAIInstrumentor",
    ),
    Integration.PYDANTIC_AI: InstrumentorEntry(
        package="pydantic-ai",
        alt_packages=("pydantic-ai-slim",),
        module_path="traceroot.instrumentation._instrumentors",
        class_name="PydanticAIInstrumentor",
    ),
    Integration.BEDROCK: InstrumentorEntry(
        package="boto3",
        module_path="openinference.instrumentation.bedrock",
        class_name="BedrockInstrumentor",
        hide_messages=True,
    ),
    Integration.AGENT_FRAMEWORK: InstrumentorEntry(
        package="agent-framework-core",
        module_path="traceroot.instrumentation._instrumentors",
        class_name="AgentFrameworkInstrumentor",
    ),
}


# These write to the global provider, whichever one they are given.
USES_GLOBAL_PROVIDER = frozenset(
    {Integration.AUTOGEN, Integration.PYDANTIC_AI, Integration.AGENT_FRAMEWORK}
)


def _is_package_installed(package_name: str) -> bool:
    """Check if a Python package is installed."""
    try:
        importlib.metadata.version(package_name)
        return True
    except importlib.metadata.PackageNotFoundError:
        return False


def _hide_messages_config() -> TraceConfig:
    """Hide the per-message attributes, except where the user set OpenInference's env var."""
    from openinference.instrumentation import TraceConfig

    def default(env_var: str) -> bool | None:
        return None if os.environ.get(env_var, "").strip() else True

    return TraceConfig(
        hide_input_messages=default("OPENINFERENCE_HIDE_INPUT_MESSAGES"),
        hide_output_messages=default("OPENINFERENCE_HIDE_OUTPUT_MESSAGES"),
    )


# The tracer provider each library was instrumented with, by its instrumentor's class. Neither
# OpenTelemetry nor the instrumentor keeps it.
_provider_of: dict[type, Any] = {}
_recording_providers = False


def record_providers() -> None:
    """From now on, note the provider a library is instrumented with, by the app or by traceroot."""
    global _recording_providers
    if not _recording_providers:
        _recording_providers = True
        wrap_function_wrapper(
            "opentelemetry.instrumentation.instrumentor",
            "BaseInstrumentor.instrument",
            _record_provider,
        )


def _record_provider(wrapped: Callable[..., Any], instance: Any, args: Any, kwargs: Any) -> Any:
    # Instrumenting a library again is a no-op: its spans keep going where they went.
    if not instance.is_instrumented_by_opentelemetry:
        _provider_of[type(instance)] = kwargs.get("tracer_provider") or trace.get_tracer_provider()
    return wrapped(*args, **kwargs)


def spans_reach(integration: Integration, providers: Container[Any]) -> bool:
    """Whether the spans of a library traceroot instrumented go to one of ``providers``.

    They don't when its instrumentor refused the installed version, or when the app instrumented
    the library first, with another provider.
    """
    entry = _BUILTIN_REGISTRY[integration]
    if integration is Integration.CLAUDE_AGENT_SDK:
        return True  # traceroot's own wrapper, which nothing else installs
    instrumentor = getattr(importlib.import_module(entry.module_path), entry.class_name)()
    instrumentor = getattr(instrumentor, "openinference", instrumentor)
    if getattr(instrumentor, "is_instrumented_by_opentelemetry", True) is False:
        return False
    provider = _provider_of.get(type(instrumentor))
    if isinstance(provider, trace.ProxyTracerProvider):
        provider = trace.get_tracer_provider()  # it stands for the global one, whenever it is set
    return provider is None or provider in providers


def initialize_integrations(
    tracer_provider: TracerProvider,
    integrations: Sequence[Integration],
    *,
    shared_provider: bool = False,
) -> list[Integration]:
    """Initialize instrumentation for the specified libraries.

    Args:
        tracer_provider: The OTel TracerProvider to pass to instrumentors.
        integrations: List of Integration enum values to instrument.
        shared_provider: The provider belongs to the host app, whose exporters may read the
            per-message attributes, so record them.

    Returns:
        List of Integration values that were successfully instrumented.
    """
    instrumented: list[Integration] = []
    hidden: list[str] = []

    for instrument in integrations:
        entry = _BUILTIN_REGISTRY[instrument]

        if not any(_is_package_installed(p) for p in entry.all_packages):
            all_pkgs = entry.all_packages
            pkg_label = (
                f"'{all_pkgs[0]}'"
                if len(all_pkgs) == 1
                else " or ".join(f"'{p}'" for p in all_pkgs)
            )
            logger.warning(
                "traceroot: skipping %s integration — %s is not installed. "
                "Install it with: pip install %s",
                instrument.value,
                pkg_label,
                all_pkgs[0],
            )
            continue

        # In-house instrumentation for Claude Agent SDK (replaces OpenInference)
        if instrument is Integration.CLAUDE_AGENT_SDK:
            try:
                from traceroot.instrumentation.claude_agent_sdk import instrument_claude_agent_sdk

                instrument_claude_agent_sdk(tracer_provider)
                logger.info("Instrumented %s via in-house wrapper", instrument.value)
                instrumented.append(instrument)
            except Exception:
                logger.warning("Failed to instrument %s", instrument.value, exc_info=True)
            continue

        try:
            module = importlib.import_module(entry.module_path)
            instrumentor_cls = getattr(module, entry.class_name)
            instrumentor = instrumentor_cls()
            if entry.hide_messages and not shared_provider:
                config = _hide_messages_config()
                instrumentor.instrument(tracer_provider=tracer_provider, config=config)
                if config.hide_input_messages and config.hide_output_messages:
                    hidden.append(instrument.value)
            else:
                instrumentor.instrument(tracer_provider=tracer_provider)
            logger.info("Instrumented %s via %s", instrument.value, entry.module_path)
            instrumented.append(instrument)
        except Exception:
            logger.warning("Failed to instrument %s", instrument.value, exc_info=True)

    if hidden:
        logger.info(
            "traceroot: %s LLM spans leave out OpenInference's per-message attributes "
            "(llm.input_messages.*, llm.output_messages.*); input.value and output.value hold the "
            "same messages. To keep them for another exporter, set "
            "OPENINFERENCE_HIDE_INPUT_MESSAGES=false and OPENINFERENCE_HIDE_OUTPUT_MESSAGES=false "
            "before traceroot.initialize().",
            ", ".join(hidden),
        )

    return instrumented
