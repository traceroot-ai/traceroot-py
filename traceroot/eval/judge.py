"""The LLM-judge scorer: a first-class scorer whose ``model`` + ``messages`` (the judge
prompt) are the reported definition, and calling it runs the judge over a case.

Split out of ``scorers.py`` so it owns its own module. Imports from ``scorers`` are done
lazily inside functions so importing this module never triggers a circular import.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from typing import Any


def _as_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    import json

    try:
        return json.dumps(value, ensure_ascii=False)
    except TypeError:
        return str(value)


def _render_messages(messages: list[dict[str, str]], ctx: Any) -> list[dict[str, str]]:
    """Substitute {{input}}/{{output}}/{{expected}} into each message's content, per case.
    The AUTHORED template (with placeholders) is what gets reported; this rendering is for
    execution only."""
    from traceroot.eval.scorers import _PLACEHOLDER

    values = {
        "input": _as_text(getattr(ctx, "input", None)),
        "output": _as_text(getattr(ctx, "output", None)),
        "expected": _as_text(getattr(ctx, "expected", None)),
    }
    rendered = []
    for m in messages:
        content = _PLACEHOLDER.sub(lambda mo: values[mo.group(1)], m.get("content", ""))
        rendered.append({"role": m.get("role", "user"), "content": content})
    return rendered


# Float-shaped: optional sign, leading-dot decimals (.8), and exponents (8e-1) — otherwise
# `.8` / `-.8` / `8e-1` mis-parse (e.g. `.8` matched as `8`).
_NUMBER = re.compile(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?")


# A number the judge labelled as its score: ``score: 0.7``, ``The score is 0.8``, ``**Score:** 0.7``,
# optionally a percentage (``Score: 80%``). Any other number in prose (``step 2``, ``1 of the
# fields``) is part of the explanation, not the verdict.
_LABELLED_SCORE = re.compile(
    rf"\bscore\b(?:[\s:=*]|\b(?:is|of|was)\b)*(?P<number>{_NUMBER.pattern})(?P<percent>%)?",
    re.IGNORECASE,
)
_EXACT_SCORE = re.compile(rf"(?P<number>{_NUMBER.pattern})(?P<percent>%)?")


def _validate_score_range(score_range: Any) -> tuple[float, float] | None:
    if score_range is None:
        return None
    try:
        low, high = score_range
    except (TypeError, ValueError):
        low = high = None
    if (
        isinstance(low, bool)
        or isinstance(high, bool)
        or not isinstance(low, int | float)
        or not isinstance(high, int | float)
        or not math.isfinite(low)
        or not math.isfinite(high)
        or low > high
    ):
        raise ValueError(
            f"score_range must be a (low, high) pair of finite numbers with low <= high, "
            f"got {score_range!r}"
        )
    return low, high


def _parse_judge_output(
    text: str, output_type: str, score_range: tuple[float, float] | None = None
) -> float | str:
    """Parse a judge's response into a score.

    The judge contract is "reply with a single number and nothing else", so the response
    itself is the number. A trailing ``%`` reads as a fraction (``80%`` is ``0.8``). To avoid
    the "first number wins" footgun (``Step 3: the score is 0.8`` must NOT become ``3``), we
    accept an exact numeric response, or a lone number in prose that follows the word "score"
    (``Score: 0.7``), and otherwise raise -- a malformed/ambiguous response (``The answer skips
    step 2``) is an isolated scorer error with the raw text preserved for diagnosis, never a
    wrong silent score. With ``score_range=(low, high)``, a value outside it raises too.
    """
    if output_type == "classification":
        return (text or "").strip()
    stripped = (text or "").strip()
    candidate = stripped.rstrip(".")  # tolerate a trailing period on an exact answer
    match = _EXACT_SCORE.fullmatch(candidate)
    if match is None:
        numbers = _NUMBER.findall(stripped)
        match = _LABELLED_SCORE.search(stripped) if len(numbers) == 1 else None
        if match is None:
            why = (
                "the only number is not labelled 'score'"
                if len(numbers) == 1
                else f"found {len(numbers)}"
            )
            raise ValueError(
                f"llm_judge: expected a single numeric score, {why} in model "
                f"output: {stripped[:200]!r}"
            )
    value = float(match["number"])
    if match["percent"]:
        value /= 100
    if score_range is not None and not score_range[0] <= value <= score_range[1]:
        low, high = score_range
        raise ValueError(
            f"llm_judge: score {value:g} is outside the expected range [{low:g}, {high:g}] in "
            f"model output: {stripped[:200]!r}"
        )
    return value


def _provider_integration_traces(model: str) -> bool:
    """True when an active traceroot integration already traces this model's provider calls.

    In that case the judge must NOT add its own LLM span (the integration emits one for the
    underlying request, and an LLM span nested inside an LLM span is redundant). The provider is
    inferred from the model id the same way ``_default_complete`` dispatches: an anthropic model
    checks the anthropic integration, otherwise openai.
    """
    try:
        import traceroot
        from traceroot.instrumentation import Integration

        # Read the already-initialized client directly (do NOT call get_client(), which would
        # auto-create one as a side effect). None -> not initialized -> no integration active.
        active = set(getattr(getattr(traceroot, "_client", None), "_instrumented", None) or [])
        if not active:
            return False
        m = (model or "").lower()
        if m.startswith("claude") or m.startswith("anthropic"):
            return Integration.ANTHROPIC in active
        return Integration.OPENAI in active
    except Exception:
        return False


def _as_int(value: Any) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def _anthropic_usage(usage: Any) -> dict[str, int] | None:
    """Normalize an anthropic ``resp.usage`` into judge-internal token counts.

    Cache reads/writes ARE prompt tokens (billed at their own rate), so they are folded into the
    prompt count -- the same arithmetic ``instrumentation/claude_agent_sdk.extract_usage`` uses,
    so a judge span and an auto-instrumented span report the same thing for the same call."""
    if usage is None:
        return None
    cache_read = _as_int(getattr(usage, "cache_read_input_tokens", None))
    cache_creation = _as_int(getattr(usage, "cache_creation_input_tokens", None))
    prompt = _as_int(getattr(usage, "input_tokens", None)) + cache_read + cache_creation
    completion = _as_int(getattr(usage, "output_tokens", None))
    counts = {
        "prompt": prompt,
        "completion": completion,
        "total": prompt + completion,
        "cache_read": cache_read,
        "cache_creation": cache_creation,
    }
    return {k: v for k, v in counts.items() if v > 0} or None


def _openai_usage(usage: Any) -> dict[str, int] | None:
    """Normalize an openai ``resp.usage`` into judge-internal token counts."""
    if usage is None:
        return None
    prompt = _as_int(getattr(usage, "prompt_tokens", None))
    completion = _as_int(getattr(usage, "completion_tokens", None))
    counts = {
        "prompt": prompt,
        "completion": completion,
        "total": _as_int(getattr(usage, "total_tokens", None)) or prompt + completion,
    }
    return {k: v for k, v in counts.items() if v > 0} or None


def _default_complete(
    model: str, messages: list[dict[str, str]]
) -> tuple[str, dict[str, int] | None]:
    """Best-effort provider dispatch used when no `complete` is injected. Lazily imports the
    provider so the SDK never hard-depends on it; raises a clear error when unavailable.

    Returns the response text AND the provider's token counts (``None`` when it reported none),
    so the judge's own span can carry them -- see ``_set_token_attributes``."""
    if model.startswith(("claude", "anthropic")):
        try:
            import anthropic
        except ImportError as e:  # pragma: no cover - execution path, not unit-tested
            raise RuntimeError(
                "llm_judge needs the 'anthropic' package to call this model, or pass complete=..."
            ) from e
        system = "\n".join(m["content"] for m in messages if m["role"] == "system") or None
        turns = [
            {"role": m["role"], "content": m["content"]} for m in messages if m["role"] != "system"
        ]
        resp = anthropic.Anthropic().messages.create(
            model=model, max_tokens=512, system=system, messages=turns
        )
        text = "".join(getattr(b, "text", "") for b in resp.content)
        return text, _anthropic_usage(getattr(resp, "usage", None))
    try:
        import openai
    except ImportError as e:  # pragma: no cover
        raise RuntimeError(
            "llm_judge needs the 'openai' package to call this model, or pass complete=..."
        ) from e
    resp = openai.OpenAI().chat.completions.create(model=model, messages=messages)
    return resp.choices[0].message.content or "", _openai_usage(getattr(resp, "usage", None))


def _set_token_attributes(usage: dict[str, int]) -> None:
    """Record the judge call's token counts on the CURRENT span.

    Uses the OpenInference attribute names the SDK's auto-instrumentation already emits, because
    the backend derives cost from exactly those keys on ingest. The SDK never computes cost --
    it only reports the counts the provider returned."""
    from opentelemetry import trace as otel_trace

    from traceroot.instrumentation.claude_agent_sdk import (
        LLM_TOKEN_CACHE_CREATION,
        LLM_TOKEN_CACHE_READ,
        LLM_TOKEN_TOTAL,
        OI_LLM_TOKEN_COUNT_COMPLETION,
        OI_LLM_TOKEN_COUNT_PROMPT,
    )

    span = otel_trace.get_current_span()
    attributes = {
        OI_LLM_TOKEN_COUNT_PROMPT: usage.get("prompt"),
        OI_LLM_TOKEN_COUNT_COMPLETION: usage.get("completion"),
        LLM_TOKEN_TOTAL: usage.get("total"),
        LLM_TOKEN_CACHE_READ: usage.get("cache_read"),
        LLM_TOKEN_CACHE_CREATION: usage.get("cache_creation"),
    }
    for key, value in attributes.items():
        if value:  # absent/zero counts are left off rather than reported as a real zero
            span.set_attribute(key, int(value))


# A general {{VAR}} placeholder (any identifier), used to render a dynamic judge's builder variables.
_ANY_PLACEHOLDER = re.compile(r"\{\{\s*(\w+)\s*\}\}")


def _config_revision(**config: Any) -> str:
    """Deterministic revision of a judge's DECLARATIVE configuration (model/messages/policy/...): its
    versioned 'source'. The SHARED canonical JSON (snake_case keys) -> sha256, so the same config
    always hashes to the same ``cfg_`` in every process AND in both SDKs -- the version must change
    only when the rubric changes, never when the authoring language changes. Non-canonicalizable
    ``metadata`` raises here rather than being ``repr``'d into a per-process hash."""
    from traceroot.eval.canonical import canonical_hash

    return "cfg_" + canonical_hash(config, 16)


def _render_vars(messages: list[dict[str, str]], variables: dict[str, str]) -> list[dict[str, str]]:
    """Render {{VAR}} placeholders from an explicit variable map; unknown placeholders are left."""

    def sub(mo: re.Match[str]) -> str:
        return variables.get(mo.group(1), mo.group(0))

    return [
        {"role": m.get("role", "user"), "content": _ANY_PLACEHOLDER.sub(sub, m.get("content", ""))}
        for m in messages
    ]


def _render_built(
    messages: list[dict[str, str]], built: Any, ctx: Any, name: str
) -> list[dict[str, str]]:
    """Render a dynamic judge from its builder's return value. A DICT is a template-variable map
    ({{VAR}} filled from it, with input/output/expected as fallbacks); a LIST is dynamic messages
    (used as-is, with {{input/output/expected}} still rendered). Anything else is an actionable
    error -- the builder supplies prompt inputs, never the final score."""
    if isinstance(built, dict):
        base = {
            "input": _as_text(getattr(ctx, "input", None)),
            "output": _as_text(getattr(ctx, "output", None)),
            "expected": _as_text(getattr(ctx, "expected", None)),
        }
        return _render_vars(messages, {**base, **{k: _as_text(v) for k, v in built.items()}})
    if isinstance(built, list):
        return _render_messages(built, ctx)
    raise TypeError(
        f"llm_judge {name!r}: a dynamic builder must return a dict (template variables) or a list "
        f"(messages), got {type(built).__name__}."
    )


class _JudgeScorer:
    """An LLM-judge scorer callable. Used directly it runs the judge for a case; applied to a builder
    function (``@Scorer.llm_judge(...)``) it returns a DYNAMIC judge that builds its prompt per case.
    Its metadata (config + version=config-hash) is the reported, hashable definition."""

    def __init__(
        self,
        *,
        run: Callable[[Any], Any],
        meta: dict,
        name: str,
        make_dynamic: Callable[[Callable], _JudgeScorer] | None,
    ) -> None:
        from traceroot.eval.scorers import _META_ATTR

        self._run = run
        self._make_dynamic = make_dynamic
        self.__name__ = name
        setattr(self, _META_ATTR, meta)

    def __call__(self, arg: Any) -> Any:
        import inspect

        # Decorator application: `@Scorer.llm_judge(...)` over a builder function -> a dynamic judge.
        # Any other arg is a ScorerContext the engine passed to run the judge.
        if self._make_dynamic is not None and (inspect.isfunction(arg) or inspect.ismethod(arg)):
            return self._make_dynamic(arg)
        return self._run(arg)


def _build_judge(
    *,
    name: str,
    model: str,
    messages: list[dict[str, str]],
    output_type: str,
    complete: Callable | None,
    meta: dict,
    builder: Callable | None,
    score_range: tuple[float, float] | None = None,
) -> _JudgeScorer:
    """Construct a (static or dynamic) judge callable that renders the prompt, invokes the model,
    parses the score, and traces the call. `builder` (dynamic) produces template variables or
    messages per case; None (static) renders the authored messages from input/output/expected."""
    from traceroot.constants import SpanKind
    from traceroot.decorators import observe
    from traceroot.eval.types import Score

    if builder is not None:
        # Capture the dynamic judge's builder-callback provenance (in addition to the declarative
        # config). Missing source (notebook / C callable) is honest -- it just isn't recorded.
        from traceroot.eval.scorers import _capture_source

        b_src = _capture_source(builder)
        if b_src is not None:
            meta = {**meta, "builder_source": b_src}

    def _invoke(rendered_messages: list[dict[str, str]]) -> tuple[str, dict[str, int] | None]:
        # A user-supplied `complete` returns text only -- there is no usage to report, and none
        # is invented. Only the default provider dispatch can surface real token counts.
        if complete is not None:
            return complete(model, rendered_messages), None
        return _default_complete(model, rendered_messages)

    def _call(rendered_messages: list[dict[str, str]]) -> str:
        return _invoke(rendered_messages)[0]

    @observe(name=f"llm_judge:{name}", type=SpanKind.LLM, metadata={"model": model})
    def _call_instrumented(rendered_messages: list[dict[str, str]]) -> str:
        # This span is the ONLY record of the judge's model call (no integration traced it), so it
        # must carry the tokens the backend prices from -- otherwise the call shows up costless.
        text, usage = _invoke(rendered_messages)
        if usage:
            _set_token_attributes(usage)
        return text

    def run(ctx: Any) -> Any:
        if builder is not None:
            from traceroot.eval.engine import _bind_scorer_args

            b_args, b_kwargs = _bind_scorer_args(builder, ctx)
            built = builder(*b_args, **b_kwargs)
            import inspect

            if inspect.isawaitable(built):
                raise TypeError(f"llm_judge {name!r}: the dynamic builder must be synchronous.")
            rendered = _render_built(messages, built, ctx, name)
        else:
            rendered = _render_messages(messages, ctx)
        provider_traced = complete is None and _provider_integration_traces(model)
        invoke = _call if provider_traced else _call_instrumented
        text = invoke(rendered)
        return Score(
            name, _parse_judge_output(text, output_type, score_range), comment=(text or "")[:2000]
        )

    def make_dynamic(b: Callable) -> _JudgeScorer:
        return _build_judge(
            name=name,
            model=model,
            messages=messages,
            output_type=output_type,
            complete=complete,
            meta=meta,
            builder=b,
            score_range=score_range,
        )

    return _JudgeScorer(
        run=run, meta=meta, name=name, make_dynamic=None if builder is not None else make_dynamic
    )


def llm_judge(
    *,
    name: str,
    key: str | None = None,
    model: str,
    messages: list[dict[str, str]] | None = None,
    rubric: str | None = None,
    version: str | None = None,
    output_type: str = "score",
    threshold: float | None = None,
    description: str | None = None,
    metadata: dict[str, Any] | None = None,
    direction: str | None = None,
    value_type: str | None = None,
    required_inputs: list[str] | None = None,
    complete: Callable[[str, list[dict[str, str]]], str] | None = None,
    score_range: tuple[float, float] | None = None,
) -> Callable:
    """A first-class LLM-judge scorer: its ``model`` + ``messages`` (the judge prompt) are
    carried as the reported definition, and calling it runs the judge over a case.

    ``messages`` are the AUTHORED template (``{{output}}``/``{{input}}``/``{{expected}}``
    placeholders sent verbatim in the manifest); at run time they are rendered per case and
    sent to the model. ``complete(model, messages) -> str`` overrides the model call (used in
    tests / custom providers); the default lazily dispatches to anthropic/openai.

    ``score_range=(low, high)`` states the scale the judge scores on: a reply that parses to a
    value outside it raises (an isolated scorer error) instead of being recorded. Default
    ``None`` accepts any number.
    """
    from traceroot.eval.scorers import (
        DIRECTIONS,
        OUTPUT_TYPES,
        VALUE_TYPES,
        _validate_required_inputs,
    )

    if output_type not in OUTPUT_TYPES:
        raise ValueError(f"output_type must be one of {OUTPUT_TYPES}, got {output_type!r}")
    # Validate the comparison metadata up front, like scorer() does, so an invalid direction or
    # value_type can't reach the reported manifest.
    if value_type is not None and value_type not in VALUE_TYPES:
        raise ValueError(f"value_type must be one of {VALUE_TYPES}, got {value_type!r}")
    if direction is not None and direction not in DIRECTIONS:
        raise ValueError(f"direction must be one of {DIRECTIONS}, got {direction!r}")
    if required_inputs is not None:
        required_inputs = _validate_required_inputs(required_inputs)
    score_range = _validate_score_range(score_range)
    # `rubric` is a shorthand for a system instruction that grades the output; `messages` is the full
    # authored template. Exactly one source of the prompt is required (no empty function needed).
    if messages is None and rubric is not None:
        messages = [
            {"role": "system", "content": rubric},
            {"role": "user", "content": "{{output}}"},
        ]
    if messages is None:
        raise ValueError("llm_judge requires `messages` or `rubric`")
    # The judge's declarative config IS its versioned source: hash it deterministically. An explicit
    # `version` still wins.
    # `score_range` changes which replies are accepted, so it versions the judge too -- but only when
    # set, so every existing judge keeps the version it already had.
    range_config = {} if score_range is None else {"score_range": list(score_range)}
    resolved_version = version or _config_revision(
        model=model,
        messages=messages,
        output_type=output_type,
        threshold=threshold,
        direction=direction,
        value_type=value_type,
        metadata=metadata,
        **range_config,
    )
    meta = {
        k: v
        for k, v in {
            "key": key,  # stable cross-language identity (defaults to name via scorer_metadata)
            "name": name,
            "version": resolved_version,
            "scorer_type": "llm_judge",
            "model": model,
            "messages": messages,
            "output_type": output_type,
            "threshold": threshold,
            "score_range": None if score_range is None else list(score_range),
            "description": description,
            "metadata": metadata,
            "direction": direction,
            "value_type": value_type,
            "required_inputs": required_inputs,
        }.items()
        if v is not None
    }
    return _build_judge(
        name=name,
        model=model,
        messages=messages,
        output_type=output_type,
        complete=complete,
        meta=meta,
        builder=None,
        score_range=score_range,
    )
