"""traceroot client."""

import atexit
import logging
import os
import sys

from opentelemetry import trace
from opentelemetry.sdk.trace import SpanLimits, TracerProvider
from opentelemetry.sdk.trace.sampling import ALWAYS_ON

from traceroot.constants import (
    DEFAULT_FLUSH_AT,
    DEFAULT_FLUSH_INTERVAL,
    DEFAULT_HOST_URL,
    DEFAULT_TIMEOUT,
)
from traceroot.env import (
    TRACEROOT_API_KEY,
    TRACEROOT_ENABLED,
    TRACEROOT_FLUSH_AT,
    TRACEROOT_FLUSH_INTERVAL,
    TRACEROOT_GIT_REF,
    TRACEROOT_GIT_REPO,
    TRACEROOT_HOST_URL,
    TRACEROOT_TIMEOUT,
)
from traceroot.git_context import (
    auto_detect_git_context,
    git_context_from_files,
    harvest_ci_git_context,
)
from traceroot.instrumentation.registry import Integration
from traceroot.transport.span_processor import LocalEvalSampler, Redact, TracerootSpanProcessor

logger = logging.getLogger(__name__)


class TracerootClient:
    """Main client for sending traces to traceroot.

    The client initializes an OpenTelemetry TracerProvider
    with a span processor that exports OTLP-formatted trace
    data to the traceroot backend.
    """

    def __init__(
        self,
        api_key: str | None = None,
        host_url: str | None = None,
        flush_interval: float | None = None,
        batch_size: int | None = None,
        timeout: float | None = None,
        enabled: bool | None = None,
        integrations: list[Integration] | None = None,
        git_repo: str | None = None,
        git_ref: str | None = None,
        redact: Redact | None = None,
    ):
        """Initialize the traceroot client.

        Args:
            api_key: API key for authentication. Falls back
                to TRACEROOT_API_KEY env var.
            host_url: API host URL. Falls back to
                TRACEROOT_HOST_URL env var.
            flush_interval: Seconds between automatic flushes.
                Falls back to TRACEROOT_FLUSH_INTERVAL env
                var, then 5.0.
            batch_size: Maximum items per batch before flush.
                Falls back to TRACEROOT_FLUSH_AT env var,
                then 100.
            timeout: HTTP request timeout in seconds. Falls
                back to TRACEROOT_TIMEOUT env var, then 30.0.
            enabled: Whether tracing is enabled. Falls back
                to TRACEROOT_ENABLED env var.
            integrations: Libraries to auto-instrument
                (e.g. ["openai", "langchain"]).
            git_repo: Repository in "owner/repo" format.
                Falls back to TRACEROOT_GIT_REPO env var,
                then auto-detected from git remote.
            git_ref: Git reference (commit SHA, tag, branch).
                Falls back to TRACEROOT_GIT_REF env var,
                then auto-detected from git HEAD.
            redact: Rewrites each finished span's attributes
                before export, so personal data never
                reaches traceroot (other exporters still see
                the original span). Also runs on event
                attributes and the status message.
                traceroot's own bookkeeping keys are not
                passed in; recorded input, output, metadata
                and prompt are. Eval results are redacted
                too; datasets and scorer definitions are
                not. A raising function fails closed: every
                value except numbers and booleans is
                withheld, and recorded metadata is dropped.
        """
        # Resolve config with env var fallbacks
        self.api_key = api_key or os.environ.get(TRACEROOT_API_KEY, "")
        self.host_url = host_url or os.environ.get(TRACEROOT_HOST_URL, DEFAULT_HOST_URL)

        if flush_interval is None:
            env_interval = os.environ.get(TRACEROOT_FLUSH_INTERVAL)
            flush_interval = float(env_interval) if env_interval else DEFAULT_FLUSH_INTERVAL
        self.flush_interval = flush_interval

        if batch_size is None:
            env_batch = os.environ.get(TRACEROOT_FLUSH_AT)
            batch_size = int(env_batch) if env_batch else DEFAULT_FLUSH_AT
        self.batch_size = batch_size

        if timeout is None:
            env_timeout = os.environ.get(TRACEROOT_TIMEOUT)
            timeout = float(env_timeout) if env_timeout else DEFAULT_TIMEOUT
        self.timeout = timeout

        if enabled is None:
            env_enabled = os.environ.get(TRACEROOT_ENABLED, "").lower()
            enabled = env_enabled not in ("false", "0", "no", "off") if env_enabled else True

        self._integrations = integrations
        self._redact = redact

        # Resolve git context: explicit > env > CI vars > auto-detect.
        # `or None` so an empty env var ("") is treated as unset — otherwise it
        # would block fallback detection and suppress the missing-context warning.
        self.git_repo = git_repo or os.environ.get(TRACEROOT_GIT_REPO) or None
        self.git_ref = git_ref or os.environ.get(TRACEROOT_GIT_REF) or None

        if self.git_repo is None or self.git_ref is None:
            ci = harvest_ci_git_context()
            self.git_repo = self.git_repo or ci["git_repo"]
            self.git_ref = self.git_ref or ci["git_ref"]

        if self.git_repo is None or self.git_ref is None:
            from_files = git_context_from_files()
            self.git_repo = self.git_repo or from_files["git_repo"]
            self.git_ref = self.git_ref or from_files["git_ref"]

        if self.git_repo is None or self.git_ref is None:
            auto = auto_detect_git_context()
            self.git_repo = self.git_repo or auto.get("git_repo")
            self.git_ref = self.git_ref or auto.get("git_ref")

        if self.git_repo is None or self.git_ref is None:
            logger.warning(
                "traceroot: git context incomplete (repo=%s, ref=%s). The AI "
                "agent needs both to correlate traces to source. Set "
                "TRACEROOT_GIT_REPO / TRACEROOT_GIT_REF — see "
                "https://traceroot.ai/docs/tracing/git-context",
                self.git_repo or "unset",
                self.git_ref or "unset",
            )

        self._enabled = enabled and bool(self.api_key)
        if enabled and not self.api_key:
            logger.warning(
                "traceroot: no API key provided — tracing is disabled. "
                "Set the TRACEROOT_API_KEY environment variable or pass "
                "api_key= to traceroot.initialize()."
            )
        self._span_processor: TracerootSpanProcessor | None = None
        self._provider: TracerProvider | None = None
        self._initialized = False
        self._instrumented: list[Integration] = []
        # True when the client exports nothing but runs a provider for an evaluation's usage
        # capture (see _initialize_usage_capture).
        self._capture_only = False

        if self._enabled:
            self._initialize()
        elif self._integrations and _usage_capture_armed():
            self._initialize_usage_capture()

    def _initialize(self) -> None:
        """Initialize TracerProvider with span processor."""
        if self._initialized:
            return

        # Create span processor
        self._span_processor = TracerootSpanProcessor(
            api_key=self.api_key,
            host_url=self.host_url,
            flush_at=self.batch_size,
            flush_interval=self.flush_interval,
            timeout=self.timeout,
            git_repo=self.git_repo,
            git_ref=self.git_ref,
            redact=self._redact,
        )

        # OTel's global provider is set-once. If the host (e.g. `adk web`) already installed an SDK
        # provider, our set_tracer_provider() would be refused and @observe spans, which use the
        # global provider, would never reach our processor. Join it instead.
        existing = trace.get_tracer_provider()
        owns_provider = not isinstance(existing, TracerProvider)
        if not owns_provider:
            self._provider = existing
            logger.info(
                "traceroot: a TracerProvider is already installed globally; attaching the "
                "traceroot span processor to it instead of creating a new one."
            )
        else:
            self._provider = TracerProvider()
            if not isinstance(existing, trace.ProxyTracerProvider):
                logger.warning(
                    "traceroot: the global TracerProvider (%s) is not an OpenTelemetry SDK "
                    "TracerProvider, so it cannot be shared; @observe spans will not be sent "
                    "to traceroot.",
                    type(existing).__name__,
                )

        # Own provider: sample local=True eval spans DROP at creation. Joined provider: leave the
        # host's sampler (and so its own exporters) alone; TracerootSpanProcessor drops those spans.
        if owns_provider:
            self._provider.sampler = LocalEvalSampler(self._provider.sampler)

        # Instrumentation (before our own span processor is registered, and
        # before an owned provider is exposed globally). A processor an
        # integration adds -- e.g. PydanticAIInstrumentor's
        # OpenInferenceSpanProcessor -- rewrites GenAI attributes in on_end;
        # SynchronousMultiSpanProcessor runs every processor's on_end in
        # registration order, but only on the thread that called span.end().
        # TracerootSpanProcessor's on_end just enqueues the span for its own
        # background batch worker, which runs independently of that chain --
        # so if TracerootSpanProcessor ran first, that worker could start
        # exporting before a later-registered integration processor's on_end
        # (still pending, same thread) had mutated the span. Registering
        # integrations first means every in-place mutation on this provider
        # has already happened, synchronously, before the span is ever
        # enqueued. initialize_integrations() only needs self._provider as a
        # plain object, not the global one, so this can run before the provider
        # is set as global below.
        if self._integrations is not None:
            from traceroot.instrumentation.registry import initialize_integrations

            self._instrumented = initialize_integrations(
                tracer_provider=self._provider,
                integrations=self._integrations,
            )

        self._provider.add_span_processor(self._span_processor)

        # Set as global provider so @observe decorator uses it. Deferred until
        # every processor above is already attached: an owned provider that
        # became globally visible any earlier would be reachable by concurrent
        # application code with no processor on it yet, silently dropping
        # whatever spans completed in that window.
        if owns_provider:
            trace.set_tracer_provider(self._provider)

        # Register shutdown handler
        atexit.register(self.shutdown)

        self._initialized = True
        logger.debug("traceroot client initialized with TracerProvider")

        # An evaluation runner counting each case's LLM usage reads the same spans; adding its
        # collector last leaves export untouched.
        if _usage_capture_armed():
            from traceroot.eval import usage

            usage.attach(self._provider)

    def _initialize_usage_capture(self) -> None:
        """Give a disabled client a provider that exports nothing, for evaluation usage capture.

        Only while an evaluation runner has armed usage capture (a local run disables export). The
        requested integrations are instrumented against this provider as in a reported run, so the
        LLM spans they create are counted in-process and never leave it: there is no exporter, no
        API key and no network call. It takes effect when a run starts (``start_usage_capture``).

        It counts every call whatever the environment says about sampling, and a long conversation
        can't push a call's token counts off its span. A span processor that anything but traceroot
        adds to it gets no span (``CaptureSpanProcessors``).
        """
        from traceroot.instrumentation.registry import USES_GLOBAL_PROVIDER, initialize_integrations
        from traceroot.transport.span_processor import CaptureSpanProcessors, traceroot_processors

        unlimited = SpanLimits.UNSET
        self._provider = TracerProvider(
            sampler=ALWAYS_ON,
            span_limits=SpanLimits(max_attributes=unlimited, max_span_attributes=unlimited),
            active_span_processor=CaptureSpanProcessors(),
        )
        self._capture_only = True
        with traceroot_processors():
            self._instrumented = initialize_integrations(
                tracer_provider=self._provider,
                integrations=[i for i in self._integrations or [] if i not in USES_GLOBAL_PROVIDER],
            )

    def start_usage_capture(self) -> None:
        """As a local run starts, make the capture provider the global one, so @observe spans (an
        LLM judge's own span) reach the eval usage collector too, its last processor.

        Not when the app has installed a provider of its own, which it can do after
        ``traceroot.initialize()``: it stays the global one, the run is left as it would be without
        usage capture, and its usage isn't recorded.
        """
        from traceroot.eval import usage
        from traceroot.instrumentation.registry import USES_GLOBAL_PROVIDER, initialize_integrations
        from traceroot.transport.span_processor import (
            build_local_spans_only_on,
            traceroot_processors,
        )

        if not self._capture_only or not isinstance(
            trace.get_tracer_provider(), trace.ProxyTracerProvider
        ):
            return
        trace.set_tracer_provider(self._provider)
        with traceroot_processors():
            self._instrumented += initialize_integrations(
                tracer_provider=self._provider,
                integrations=[i for i in self._integrations or [] if i in USES_GLOBAL_PROVIDER],
            )
        build_local_spans_only_on(self._provider)
        usage.attach(self._provider)

    @property
    def enabled(self) -> bool:
        """Check if tracing is enabled."""
        return self._enabled

    @property
    def span_processor(self) -> TracerootSpanProcessor | None:
        """Get the span processor for OTel integration."""
        return self._span_processor

    def flush(self) -> None:
        """Flush all pending traces."""
        if self._span_processor:
            self._span_processor.force_flush()

    def shutdown(self) -> None:
        """Shutdown the client gracefully."""
        if self._span_processor:
            self._span_processor.shutdown()
            self._span_processor = None

        self._provider = None
        self._capture_only = False
        self._initialized = False
        logger.debug("traceroot client shutdown")


def _usage_capture_armed() -> bool:
    """Whether an evaluation runner armed LLM usage capture. Never imports the eval package:
    if its usage module was not imported, nothing armed it."""
    usage = sys.modules.get("traceroot.eval.usage")
    return usage is not None and usage.is_armed()
