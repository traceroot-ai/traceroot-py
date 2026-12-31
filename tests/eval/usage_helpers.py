"""Span attribute names and bucket helpers shared by the LLM usage tests."""

from traceroot.eval import usage

KIND = "openinference.span.kind"
PROMPT = "llm.token_count.prompt"
COMPLETION = "llm.token_count.completion"
MANUAL = "traceroot.llm.usage"
COST = "llm.cost.total"


def _bucket(**fields):
    return {**usage.empty_bucket(), **fields}


def _call(**attrs):
    return usage.read_call(attrs)


def _covered(calls, **sums):
    """Each given sum plus its coverage count of ``calls``."""
    return {**sums, **{f"llm_calls_with_{field}": calls for field in sums}}


def _assert_coverage_invariant(bucket):
    for field in (
        "input_tokens",
        "output_tokens",
        "total_tokens",
        "cache_read_tokens",
        "cache_write_tokens",
        "reasoning_tokens",
        "cost",
    ):
        covered = bucket[f"llm_calls_with_{field}"]
        assert (covered == 0) == (bucket[field] is None), field
        assert 0 <= covered <= bucket["llm_calls"], field


def _llm(tracer, name="llm", **attrs):
    return tracer.start_as_current_span(name, attributes={KIND: "LLM", **attrs})
