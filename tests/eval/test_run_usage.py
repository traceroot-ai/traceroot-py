"""LLM usage per case and per run: bucket math, which spans count, and task/scorer
attribution, in the collector and through the engine. The local-run isolation guards are in
test_local_capture_isolation.py; the runner's events, artifacts and end-to-end runs are in
test_run_usage_runner.py."""

import asyncio
import contextlib
import contextvars
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
from opentelemetry import context as otel_context
from opentelemetry import trace

from tests.eval.usage_helpers import (
    COMPLETION,
    COST,
    KIND,
    MANUAL,
    PROMPT,
    _assert_coverage_invariant,
    _bucket,
    _call,
    _covered,
    _llm,
)
from traceroot.eval import FakeTransport, evaluate, usage
from traceroot.transport.span_processor import build_local_spans_only_on, mark_recorded_by


# =============================================================================
# Reading a call and the bucket math
# =============================================================================
class TestReadCall:
    def test_first_convention_wins_and_is_never_summed(self):
        call = _call(
            **{PROMPT: 10, "gen_ai.usage.input_tokens": 99, "gen_ai.usage.output_tokens": 4}
        )
        assert call["input_tokens"] == 10
        assert call["output_tokens"] == 4

    def test_invalid_value_counts_as_absent_and_falls_through(self):
        for bad in (-1, float("nan"), float("inf"), "12", True, None):
            assert _call(**{PROMPT: bad, "gen_ai.usage.input_tokens": 5})["input_tokens"] == 5
            assert _call(**{PROMPT: bad})["input_tokens"] is None

    def test_float_token_count_is_rounded_half_up(self):
        assert _call(**{PROMPT: 2.5})["input_tokens"] == 3
        assert _call(**{PROMPT: 2.4})["input_tokens"] == 2

    @pytest.mark.parametrize(
        "attrs",
        [
            {KIND: "EMBEDDING", PROMPT: 9},
            {"gen_ai.operation.name": "embeddings", "gen_ai.usage.input_tokens": 9},
        ],
    )
    def test_an_embedding_has_an_output_of_zero(self, attrs):
        call = _call(**attrs)
        assert (call["input_tokens"], call["output_tokens"], call["total_tokens"]) == (9, 0, 9)
        reported_nothing = _call(**{KIND: "EMBEDDING"})
        assert reported_nothing["output_tokens"] is None

    def test_a_decisions_own_token_counts_are_read(self):
        call = _call(**{"decision.token_count.input": 12, "decision.token_count.output": 4})
        assert (call["input_tokens"], call["output_tokens"], call["total_tokens"]) == (12, 4, 16)

    def test_manually_given_counts_are_read_last(self):
        manual = json.dumps({"input_tokens": 7, "output_tokens": 2, "cache_read_tokens": 5})
        call = _call(**{MANUAL: manual})
        assert (call["input_tokens"], call["output_tokens"], call["total_tokens"]) == (7, 2, 9)
        assert call["cache_read_tokens"] == 5
        # A span with a count of its own keeps it, and isn't filled in from the others.
        call = _call(**{PROMPT: 3, MANUAL: manual})
        assert (call["input_tokens"], call["output_tokens"]) == (3, None)
        assert call["cache_read_tokens"] is None
        # An agent's step repeats the usage of the calls beneath it, however it was given.
        assert (
            _call(**{MANUAL: manual, "gen_ai.operation.name": "agent_step"})["input_tokens"] is None
        )

    @pytest.mark.parametrize(
        "usage_json", ["", "not json", "[1]", '{"cache_read_tokens": 5}', '{"input_tokens": -1}']
    )
    def test_manual_counts_that_say_nothing_are_not_a_report(self, usage_json):
        call = _call(**{MANUAL: usage_json})
        assert {value for value in call.values()} == {None}

    def test_total_falls_back_to_input_plus_output_only_when_both_present(self):
        assert _call(**{PROMPT: 3, COMPLETION: 4})["total_tokens"] == 7
        assert _call(**{PROMPT: 3})["total_tokens"] is None
        assert _call(**{PROMPT: 3, COMPLETION: 4, "llm.token_count.total": 9})["total_tokens"] == 9

    def test_cache_and_reasoning_fields(self):
        call = _call(
            **{
                "gen_ai.usage.cache_read_input_tokens": 6,
                "llm.token_count.prompt_details.cache_creation": 2,
                "gen_ai.usage.cache_creation_input_tokens": 50,
                "llm.token_count.completion_details.reasoning": 8,
            }
        )
        assert (call["cache_read_tokens"], call["cache_write_tokens"]) == (6, 2)
        assert call["reasoning_tokens"] == 8
        write_first = _call(
            **{
                "llm.token_count.prompt_details.cache_write": 1,
                "llm.token_count.prompt_details.cache_creation": 2,
            }
        )
        assert write_first["cache_write_tokens"] == 1

    def test_cost_must_be_a_finite_non_negative_number(self):
        assert _call(**{"llm.cost.total": 0.25})["cost"] == 0.25
        assert _call(**{"llm.cost.total": 2})["cost"] == 2.0
        for bad in (-0.1, float("nan"), "0.2", True):
            assert _call(**{"llm.cost.total": bad})["cost"] is None

    def test_the_current_genai_names_for_cache_writes_and_reasoning_come_first(self):
        call = _call(
            **{
                "gen_ai.usage.cache_write.input_tokens": 200,
                "gen_ai.usage.cache_creation.input_tokens": 9,
                "gen_ai.usage.reasoning.output_tokens": 40,
                "gen_ai.usage.reasoning_tokens": 6,
            }
        )
        assert (call["cache_write_tokens"], call["reasoning_tokens"]) == (200, 40)


# The usage attribute names TraceRoot reads, in its order, copied from
# backend/worker/otel_transform.py at traceroot main 9d8612d07. Change them together with it.
_TRACEROOT_KEYS = {
    "input": [
        "llm.token_count.prompt",
        "gen_ai.usage.input_tokens",
        "gen_ai.usage.prompt_tokens",
        "decision.token_count.input",
        "ai.usage.inputTokens",
        "ai.usage.promptTokens",
        "ai.usage.tokens",
    ],
    "output": [
        "llm.token_count.completion",
        "gen_ai.usage.output_tokens",
        "gen_ai.usage.completion_tokens",
        "decision.token_count.output",
        "ai.usage.outputTokens",
        "ai.usage.completionTokens",
    ],
    "cache_read": [
        "llm.token_count.prompt_details.cache_read",
        "gen_ai.usage.cache_read.input_tokens",
        "gen_ai.usage.cache_read_input_tokens",
        "gen_ai.usage.input_cached_tokens",
        "gen_ai.usage.details.cache_read_tokens",
        "gen_ai.usage.cache_read_tokens",
        "gen_ai.usage.details.cache_read_input_tokens",
        "ai.usage.cachedInputTokens",
        "ai.usage.inputTokenDetails.cacheReadTokens",
    ],
    "cache_write": [
        "llm.token_count.prompt_details.cache_write",
        "llm.token_count.prompt_details.cache_creation",
        "gen_ai.usage.cache_write.input_tokens",
        "gen_ai.usage.cache_creation.input_tokens",
        "gen_ai.usage.cache_creation_input_tokens",
        "gen_ai.usage.cache_write_input_tokens",
        "gen_ai.usage.details.cache_write_tokens",
        "gen_ai.usage.details.cache_creation_input_tokens",
        "ai.usage.inputTokenDetails.cacheWriteTokens",
    ],
    "reasoning": [
        "llm.token_count.completion_details.reasoning",
        "gen_ai.usage.reasoning.output_tokens",
        "gen_ai.usage.reasoning_tokens",
        "gen_ai.usage.output_details.reasoning_tokens",
        "gen_ai.usage.details.reasoning_tokens",
        "ai.usage.outputTokenDetails.reasoningTokens",
        "ai.usage.reasoningTokens",
    ],
    "cost": ["llm.cost.total"],
}


class TestTheNamesTraceRootReads:
    @pytest.mark.parametrize(
        "field, ours",
        [
            ("input", usage._INPUT_KEYS),
            ("output", usage._OUTPUT_KEYS),
            ("cache_read", usage._CACHE_READ_KEYS),
            ("cache_write", usage._CACHE_WRITE_KEYS),
            ("reasoning", usage._REASONING_KEYS),
            ("cost", (usage._COST_KEY,)),
        ],
    )
    def test_each_list_is_traceroots_in_its_order(self, field, ours):
        # The ai.usage.* names are written only by the Vercel AI SDK, a TypeScript library.
        assert list(ours) == [key for key in _TRACEROOT_KEYS[field] if not key.startswith("ai.")]

    def test_a_reported_total_is_read_here_only(self):
        # TraceRoot stores input plus output as a call's total and reads no total of its own.
        assert usage._TOTAL_KEYS == ("llm.token_count.total",)


class TestBuckets:
    def test_empty_bucket_has_the_shared_shape(self):
        assert list(usage.empty_bucket()) == [
            "llm_calls",
            "input_tokens",
            "llm_calls_with_input_tokens",
            "output_tokens",
            "llm_calls_with_output_tokens",
            "total_tokens",
            "llm_calls_with_total_tokens",
            "cache_read_tokens",
            "llm_calls_with_cache_read_tokens",
            "cache_write_tokens",
            "llm_calls_with_cache_write_tokens",
            "reasoning_tokens",
            "llm_calls_with_reasoning_tokens",
            "cost",
            "llm_calls_with_cost",
            "currency",
        ]

    def test_token_sums_cover_only_reporting_calls_and_stay_null_when_none_did(self):
        bucket = usage.bucket_of(
            [
                _call(
                    **{PROMPT: 10, COMPLETION: 2, "llm.token_count.prompt_details.cache_read": 0}
                ),
                _call(),  # an LLM call that reported nothing
                _call(**{COMPLETION: 3}),
            ]
        )
        assert bucket == _bucket(
            llm_calls=3,
            input_tokens=10,
            llm_calls_with_input_tokens=1,
            output_tokens=5,
            llm_calls_with_output_tokens=2,
            total_tokens=12,  # only the first call reported both input and output
            llm_calls_with_total_tokens=1,
            cache_read_tokens=0,  # a reported 0 is a value, not an absence
            llm_calls_with_cache_read_tokens=1,
        )
        _assert_coverage_invariant(bucket)

    def test_each_sum_counts_the_calls_that_reported_it(self):
        # Call A reports only its input; call B reports input, output and total. The input sum
        # covers both calls, the output and total sums only B: lower bounds, not complete figures.
        bucket = usage.bucket_of(
            [
                _call(**{PROMPT: 100}),
                _call(**{PROMPT: 20, COMPLETION: 8, "llm.token_count.total": 28}),
            ]
        )
        assert bucket == {
            "llm_calls": 2,
            "input_tokens": 120,
            "llm_calls_with_input_tokens": 2,
            "output_tokens": 8,
            "llm_calls_with_output_tokens": 1,
            "total_tokens": 28,
            "llm_calls_with_total_tokens": 1,
            "cache_read_tokens": None,
            "llm_calls_with_cache_read_tokens": 0,
            "cache_write_tokens": None,
            "llm_calls_with_cache_write_tokens": 0,
            "reasoning_tokens": None,
            "llm_calls_with_reasoning_tokens": 0,
            "cost": None,
            "llm_calls_with_cost": 0,
            "currency": None,
        }

    def test_detail_fields_are_counted_per_field(self):
        bucket = usage.bucket_of(
            [
                _call(
                    **{
                        "llm.token_count.prompt_details.cache_read": 30,
                        "llm.token_count.completion_details.reasoning": 12,
                    }
                ),
                _call(**{"llm.token_count.prompt_details.cache_write": 5}),
                _call(**{"llm.token_count.prompt_details.cache_read": 6}),
            ]
        )
        assert bucket == _bucket(
            llm_calls=3,
            cache_read_tokens=36,
            llm_calls_with_cache_read_tokens=2,
            cache_write_tokens=5,
            llm_calls_with_cache_write_tokens=1,
            reasoning_tokens=12,
            llm_calls_with_reasoning_tokens=1,
        )
        _assert_coverage_invariant(bucket)

    def test_merging_adds_the_coverage_counts(self):
        a = usage.bucket_of([_call(**{PROMPT: 100}), _call(**{"llm.cost.total": 0.2})])
        b = usage.bucket_of([_call(**{PROMPT: 20, COMPLETION: 8})])
        merged = usage.merge_buckets(a, b)
        assert merged == _bucket(
            llm_calls=3,
            input_tokens=120,
            llm_calls_with_input_tokens=2,
            output_tokens=8,
            llm_calls_with_output_tokens=1,
            total_tokens=28,
            llm_calls_with_total_tokens=1,
            cost=0.2,
            llm_calls_with_cost=1,
            currency="USD",
        )
        _assert_coverage_invariant(merged)
        run = usage.sum_usage(
            [
                {"task": a, "scorers": usage.empty_bucket()},
                {"task": b, "scorers": b},
            ]
        )
        assert run["task"] == merged
        assert run["scorers"] == b

    def test_cost_is_unknown_not_zero_unless_reported(self):
        assert usage.bucket_of([_call(**{PROMPT: 1})])["cost"] is None
        bucket = usage.bucket_of(
            [_call(**{"llm.cost.total": 0.5}), _call(), _call(**{"llm.cost.total": 0.25})]
        )
        assert (bucket["cost"], bucket["llm_calls_with_cost"], bucket["currency"]) == (
            0.75,
            2,
            "USD",
        )

    def test_run_usage_sums_cases_and_keeps_null_only_when_null_everywhere(self):
        a = {
            "task": usage.bucket_of([_call(**{PROMPT: 4, COMPLETION: 1})]),
            "scorers": usage.empty_bucket(),
        }
        b = {
            "task": usage.bucket_of([_call(**{"llm.cost.total": 0.1})]),
            "scorers": usage.bucket_of([_call(**{PROMPT: 7})]),
        }
        total = usage.sum_usage([a, None, b])
        assert total["task"] == _bucket(
            llm_calls=2,
            input_tokens=4,
            llm_calls_with_input_tokens=1,
            output_tokens=1,
            llm_calls_with_output_tokens=1,
            total_tokens=5,
            llm_calls_with_total_tokens=1,
            cost=0.1,
            llm_calls_with_cost=1,
            currency="USD",
        )
        assert total["scorers"] == _bucket(
            llm_calls=1, input_tokens=7, llm_calls_with_input_tokens=1
        )
        assert usage.sum_usage([]) == {"task": _bucket(), "scorers": _bucket()}


# =============================================================================
# The collector: which spans count, and to whom
# =============================================================================
class TestCollector:
    def test_two_spans_for_one_call_count_once(self, tracer):
        case = usage.CaseUsage("c")
        with usage.scope(case, usage.TASK):
            # An LLM wrapper whose provider call sits under a CHAIN span: one call, not two.
            with (
                _llm(tracer, "wrapper", **{PROMPT: 100, COMPLETION: 100}),
                tracer.start_as_current_span("chain", attributes={KIND: "CHAIN"}),
                _llm(tracer, "provider", **{PROMPT: 12, COMPLETION: 3}),
            ):
                pass
            with _llm(tracer, "second", **{PROMPT: 1, COMPLETION: 1}):
                pass
        assert case.take()["task"] == _bucket(
            llm_calls=2, **_covered(2, input_tokens=13, output_tokens=4, total_tokens=17)
        )

    @pytest.mark.parametrize("between", [False, True], ids=["direct", "under-a-chain"])
    def test_a_wrapper_that_ends_before_its_call_is_still_one_call(self, tracer, between):
        # A function observed as an LLM call that returns a stream unread: its span ends when it
        # returns, the provider call's span only once the stream is read.
        case = usage.CaseUsage("c")
        with usage.scope(case, usage.TASK):
            spans = [tracer.start_span("wrapper", attributes={KIND: "LLM", COST: 0.5})]
            if between:
                inside = trace.set_span_in_context(spans[0])
                spans.append(tracer.start_span("chain", inside, attributes={KIND: "CHAIN"}))
            inside = trace.set_span_in_context(spans[-1])
            call = {KIND: "LLM", PROMPT: 70, COMPLETION: 7}
            spans.append(tracer.start_span("provider", inside, attributes=call))
            for span in spans:
                span.end()
        assert case.take()["task"] == _bucket(
            llm_calls=1,
            currency="USD",
            **_covered(1, input_tokens=70, output_tokens=7, total_tokens=77, cost=0.5),
        )

    @pytest.mark.parametrize(("role", "bucket"), [(usage.TASK, "task"), (usage.SCORER, "scorers")])
    @pytest.mark.parametrize("between", [False, True], ids=["direct", "under-a-chain"])
    def test_a_call_that_reported_no_usage_takes_its_sole_wrappers(
        self, tracer, role, bucket, between
    ):
        # A streamed provider call can report nothing while the framework span around it has the
        # usage and the price: one call, with the wrapper's figures, in the call's own bucket.
        case = usage.CaseUsage("c")
        with (
            usage.scope(case, role),
            _llm(tracer, "framework", **{PROMPT: 11, COMPLETION: 7, COST: 0.001}),
            tracer.start_as_current_span("chain", attributes={KIND: "CHAIN"})
            if between
            else contextlib.nullcontext(),
            _llm(tracer, "provider"),
        ):
            pass
        assert case.take() == {
            "task": usage.empty_bucket(),
            "scorers": usage.empty_bucket(),
            bucket: _bucket(
                llm_calls=1,
                currency="USD",
                **_covered(1, input_tokens=11, output_tokens=7, total_tokens=18, cost=0.001),
            ),
        }

    def test_a_call_that_stays_open_over_a_sub_agent_is_a_call_of_its_own(self, tracer):
        # Google ADK 1.39 and 2.9 run a tool, and the agent it calls, inside the model call that
        # asked for it: three calls here, and each is counted.
        case = usage.CaseUsage("c")
        reply = {PROMPT: 1000, COMPLETION: 100, COST: 0.25}
        with usage.scope(case, usage.TASK):
            with (
                _llm(tracer, "asks", **reply),
                tracer.start_as_current_span("child", attributes={KIND: "TOOL"}),
                tracer.start_as_current_span("run", attributes={KIND: "CHAIN"}),
                tracer.start_as_current_span("agent_run", attributes={KIND: "AGENT"}),
                _llm(tracer, "answers", **reply),
            ):
                pass
            with _llm(tracer, "final", **reply):
                pass
        sums = dict(input_tokens=3000, output_tokens=300, total_tokens=3300, cost=0.75)
        assert case.take()["task"] == _bucket(llm_calls=3, currency="USD", **_covered(3, **sums))

    @pytest.mark.parametrize(
        "attrs",
        [
            {KIND: "TOOL"},
            {KIND: "AGENT"},
            {"traceroot.span.type": "tool"},
            {"traceroot.span.type": "agent"},
            {"gen_ai.operation.name": "execute_tool"},
            {"gen_ai.operation.name": "invoke_agent"},
        ],
        ids=lambda attrs: "-".join(attrs.values()),
    )
    def test_a_call_beneath_a_tool_or_an_agent_is_another_call(self, tracer, attrs):
        case = usage.CaseUsage("c")
        with usage.scope(case, usage.TASK):
            # Each is seen twice: by a framework, which has the usage, and by its client.
            with _llm(tracer, "outer", **{PROMPT: 5, COMPLETION: 3}):
                with _llm(tracer, "outer client"):
                    pass
                with (
                    tracer.start_as_current_span("nested", attributes=attrs),
                    _llm(tracer, "inner", **{PROMPT: 20, COMPLETION: 10}),
                    _llm(tracer, "inner client"),
                ):
                    pass
            # One that reported nothing has nothing to borrow from above the tool or the agent.
            with (
                _llm(tracer, "outer", **{PROMPT: 5, COMPLETION: 3}),
                tracer.start_as_current_span("nested", attributes=attrs),
                _llm(tracer, "inner"),
            ):
                pass
        assert case.take()["task"] == _bucket(
            llm_calls=4, **_covered(3, input_tokens=30, output_tokens=16, total_tokens=46)
        )

    @pytest.mark.parametrize(
        ("reported", "counted"), [({}, 1), ({PROMPT: 5}, 2), ({COST: 0.5}, 2), ({COST: 0}, 1)]
    )
    def test_a_span_whose_calls_are_all_beneath_a_tool_counts_if_it_reported_something(
        self, tracer, reported, counted
    ):
        case = usage.CaseUsage("c")
        with (
            usage.scope(case, usage.TASK),
            _llm(tracer, "outer", **reported),
            tracer.start_as_current_span("tool", attributes={KIND: "TOOL"}),
            _llm(tracer, "inner", **{PROMPT: 20}),
        ):
            pass
        assert case.take()["task"]["llm_calls"] == counted

    def test_usage_on_the_framework_span_alone_keeps_a_call_that_stays_open(self, tracer):
        # The client's span is the one left open over the tool, and it reported nothing.
        case = usage.CaseUsage("c")
        with (
            usage.scope(case, usage.TASK),
            _llm(tracer, "framework", **{PROMPT: 5}),
            _llm(tracer, "client"),
            tracer.start_as_current_span("tool", attributes={KIND: "TOOL"}),
            _llm(tracer, "inner", **{PROMPT: 20}),
        ):
            pass
        assert case.take()["task"] == _bucket(llm_calls=2, **_covered(2, input_tokens=25))

    def test_a_wrapper_around_several_calls_lends_nothing(self, tracer):
        # Its figures are a total for both calls, so neither takes them, although one reported
        # nothing and the other no price.
        case = usage.CaseUsage("c")
        with (
            usage.scope(case, usage.TASK),
            _llm(tracer, "agent_step", **{PROMPT: 50, COMPLETION: 20, COST: 0.5}),
        ):
            with _llm(tracer, "first", **{PROMPT: 5, COMPLETION: 1}):
                pass
            with _llm(tracer, "second"):
                pass
        assert case.take()["task"] == _bucket(
            llm_calls=2, **_covered(1, input_tokens=5, output_tokens=1, total_tokens=6)
        )

    def test_a_call_keeps_what_it_reported_and_takes_only_what_it_did_not(self, tracer):
        case = usage.CaseUsage("c")
        with usage.scope(case, usage.TASK):
            # Its own tokens and price stand.
            with (
                _llm(tracer, "framework", **{PROMPT: 100, COMPLETION: 100, COST: 0.5}),
                _llm(tracer, "provider", **{PROMPT: 12, COMPLETION: 3, COST: 0.25}),
            ):
                pass
            # Its own tokens stand, and it takes the wrapper's price, having none.
            with (
                _llm(tracer, "framework", **{PROMPT: 100, COMPLETION: 100, COST: 0.5}),
                _llm(tracer, "provider", **{PROMPT: 4, COMPLETION: 1}),
            ):
                pass
        assert case.take()["task"] == _bucket(
            llm_calls=2,
            currency="USD",
            **_covered(2, input_tokens=16, output_tokens=4, total_tokens=20, cost=0.75),
        )

    def test_a_wrapper_that_reported_no_tokens_lends_none(self, tracer):
        # The call's own cache count stands; only the price, which it lacks, comes from the wrapper.
        case = usage.CaseUsage("c")
        with (
            usage.scope(case, usage.TASK),
            _llm(tracer, "framework", **{COST: 0.5}),
            _llm(tracer, "provider", **{"llm.token_count.prompt_details.cache_read": 7}),
        ):
            pass
        assert case.take()["task"] == _bucket(
            llm_calls=1, currency="USD", **_covered(1, cache_read_tokens=7, cost=0.5)
        )

    def test_a_zero_cost_without_usage_is_no_price(self, tracer):
        case = usage.CaseUsage("c")
        with usage.scope(case, usage.TASK):
            # Missing telemetry, not a free call: it takes its sole wrapper's price ...
            with (
                _llm(tracer, "framework", **{PROMPT: 3, COMPLETION: 2, COST: 0.5}),
                _llm(tracer, "provider", **{COST: 0}),
            ):
                pass
            # ... or, with no wrapper, stays unpriced.
            with _llm(tracer, "alone", **{COST: 0}):
                pass
        assert case.take()["task"] == _bucket(
            llm_calls=2,
            currency="USD",
            **_covered(1, input_tokens=3, output_tokens=2, total_tokens=5, cost=0.5),
        )
        # A 0 on a call that reported usage is a real price.
        free = usage.CaseUsage("c")
        with usage.scope(free, usage.TASK), _llm(tracer, **{PROMPT: 2, COST: 0}):
            pass
        assert free.take()["task"]["cost"] == 0

    def test_a_scorer_call_takes_nothing_from_a_task_span_around_it(self, tracer):
        case = usage.CaseUsage("c")
        with (
            usage.scope(case, usage.TASK),
            _llm(tracer, "task_llm", **{PROMPT: 9, COMPLETION: 9, COST: 0.5}),
            usage.scope(case, usage.SCORER),
            _llm(tracer, "judge"),
        ):
            pass
        assert case.take()["scorers"] == _bucket(llm_calls=1)

    def test_agent_span_with_aggregate_tokens_is_not_counted(self, tracer):
        case = usage.CaseUsage("c")
        with usage.scope(case, usage.TASK):
            with (
                tracer.start_as_current_span(
                    "agent", attributes={KIND: "AGENT", PROMPT: 500, COMPLETION: 50}
                ),
                _llm(tracer, **{PROMPT: 20, COMPLETION: 5}),
            ):
                pass
            with tracer.start_as_current_span("tool", attributes={KIND: "TOOL", PROMPT: 9}):
                pass
        assert case.take()["task"]["input_tokens"] == 20

    @pytest.mark.parametrize(
        ("attrs", "calls"),
        [
            ({KIND: "EMBEDDING"}, 1),
            ({KIND: "DECISION"}, 1),
            ({"traceroot.span.type": "decision"}, 1),
            ({"gen_ai.operation.name": "chat"}, 1),
            ({"gen_ai.operation.name": "embeddings"}, 1),
            ({"gen_ai.request.model": "m"}, 1),
            # The kind a span declares comes before what its other attributes suggest.
            ({"traceroot.span.type": "span", KIND: "LLM"}, 0),
            ({KIND: "CHAIN", "llm.model_name": "m"}, 0),
            ({"gen_ai.operation.name": "invoke_agent", "gen_ai.request.model": "m"}, 0),
            ({"gen_ai.operation.name": "retrieval"}, 0),
            ({"mcp.method.name": "tools/call", "gen_ai.request.model": "m"}, 0),
        ],
        ids=lambda value: "-".join(value.values()) if isinstance(value, dict) else None,
    )
    def test_a_span_is_a_call_when_traceroot_stores_it_as_one(self, tracer, attrs, calls):
        case = usage.CaseUsage("c")
        with (
            usage.scope(case, usage.TASK),
            tracer.start_as_current_span("span", attributes=attrs),
        ):
            pass
        assert case.take()["task"]["llm_calls"] == calls

    def test_an_embedding_seen_twice_counts_once(self, tracer):
        case = usage.CaseUsage("c")
        embedding = {KIND: "EMBEDDING", PROMPT: 9}
        with (
            usage.scope(case, usage.TASK),
            tracer.start_as_current_span("framework", attributes=embedding),
            tracer.start_as_current_span("client", attributes=embedding),
        ):
            pass
        assert case.take()["task"] == _bucket(
            llm_calls=1, **_covered(1, input_tokens=9, output_tokens=0, total_tokens=9)
        )

    def test_the_totals_on_an_agents_step_are_its_calls_not_its_own(self, tracer):
        # TraceRoot leaves them off too, so a step whose only call is a sub-agent's isn't a call.
        case = usage.CaseUsage("c")
        step = {"gen_ai.operation.name": "agent_step", "gen_ai.request.model": "m"}
        with (
            usage.scope(case, usage.TASK),
            tracer.start_as_current_span("step", attributes={**step, PROMPT: 20, COST: 0.5}),
            tracer.start_as_current_span("tool", attributes={KIND: "TOOL"}),
            _llm(tracer, **{PROMPT: 20}),
        ):
            pass
        assert case.take()["task"] == _bucket(llm_calls=1, **_covered(1, input_tokens=20))

    def test_a_clients_own_span_for_a_recorded_call_is_left_out(self, provider, tracer):
        # Anthropic's client starts one on the global provider. TraceRoot's export drops it when an
        # integration records the call, so it isn't a second call here either.
        case = usage.CaseUsage("c")
        native = provider.get_tracer("com.anthropic.sdk.python")
        with (
            usage.scope(case, usage.TASK),
            _llm(tracer, **{PROMPT: 5}) as recorded,
            mark_recorded_by(recorded),
        ):
            beside = trace.set_span_in_context(trace.INVALID_SPAN)
            native.start_span("chat", beside, attributes={"gen_ai.operation.name": "chat"}).end()
        assert case.take()["task"] == _bucket(llm_calls=1, **_covered(1, input_tokens=5))

    def test_judge_span_typed_llm_counts(self, tracer):
        case = usage.CaseUsage("c")
        with (
            usage.scope(case, usage.SCORER),
            tracer.start_as_current_span("llm_judge:j") as span,
        ):
            span.set_attribute("traceroot.span.type", "llm")
            span.set_attribute(PROMPT, 30)
        assert case.take()["scorers"]["llm_calls"] == 1

    def test_task_and_scorer_calls_land_in_their_own_buckets(self, tracer):
        case = usage.CaseUsage("c")
        with usage.scope(case, usage.TASK), _llm(tracer, **{PROMPT: 5}):
            pass
        with usage.scope(case, usage.SCORER), _llm(tracer, **{PROMPT: 7}):
            pass
        taken = case.take()
        assert taken["task"]["input_tokens"] == 5
        assert taken["scorers"]["input_tokens"] == 7

    def test_span_outside_a_scope_or_ending_after_take_is_not_counted(self, tracer):
        case = usage.CaseUsage("c")
        with _llm(tracer, **{PROMPT: 99}):  # no scope (module import, an uncopied thread)
            pass
        with usage.scope(case, usage.TASK):
            late = tracer.start_span("late", attributes={KIND: "LLM", PROMPT: 4})
        taken = case.take()
        late.end()  # the call outlived its case
        assert taken["task"]["llm_calls"] == 0
        assert case.take()["task"]["llm_calls"] == 0

    async def test_concurrent_cases_do_not_leak_into_each_other(self, tracer):
        cases = {n: usage.CaseUsage(f"c{n}") for n in range(1, 9)}

        async def one(n):
            with usage.scope(cases[n], usage.TASK):
                for _ in range(3):
                    with _llm(tracer, **{PROMPT: n, COMPLETION: 1}):
                        await asyncio.sleep(0.001 * (9 - n))

        def threaded(n):
            with usage.scope(cases[n], usage.SCORER):
                ctx = contextvars.copy_context()
                worker = threading.Thread(target=ctx.run, args=(_thread_call, tracer, n))
                worker.start()
                worker.join()

        await asyncio.gather(*(one(n) for n in cases))
        threads = [threading.Thread(target=threaded, args=(n,)) for n in cases]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        for n, case in cases.items():
            taken = case.take()
            assert taken["task"]["llm_calls"] == 3
            assert taken["task"]["input_tokens"] == 3 * n
            assert taken["scorers"]["input_tokens"] == 100 + n


def _thread_call(tracer, n):
    with _llm(tracer, **{PROMPT: 100 + n}):
        time.sleep(0.001)


class TestThreadsWithOnlyTheTracingContext:
    """A thread that carries over the OpenTelemetry context but not Python's context variables, as
    OpenTelemetry's threading instrumentor does, counts its calls in the scope it came from."""

    @staticmethod
    def _call_attached(tracer, saved, n, scopes_seen=None):
        token = otel_context.attach(saved)
        try:
            if scopes_seen is not None:
                scopes_seen.append(usage._SCOPE.get())
            with _llm(tracer, **{PROMPT: n, COMPLETION: 1}):
                time.sleep(0.001)
        finally:
            otel_context.detach(token)

    def _calls_in_a_pool(self, tracer, inputs, scopes_seen=None):
        saved = otel_context.get_current()
        with ThreadPoolExecutor(max_workers=2) as pool:
            for future in [
                pool.submit(self._call_attached, tracer, saved, n, scopes_seen) for n in inputs
            ]:
                future.result()

    def test_their_calls_count_in_the_case_and_role_of_their_scope(self, tracer):
        # No span between the scope and the calls, as in a local run, whose own spans are no-ops.
        case, scopes_seen = usage.CaseUsage("c"), []
        with usage.scope(case, usage.TASK):
            self._calls_in_a_pool(tracer, (100, 200), scopes_seen)
        with usage.scope(case, usage.SCORER), tracer.start_as_current_span("scorer"):
            self._calls_in_a_pool(tracer, (7,), scopes_seen)
        taken = case.take()
        assert scopes_seen == [None, None, None]
        assert (taken["task"]["llm_calls"], taken["task"]["input_tokens"]) == (2, 300)
        assert (taken["scorers"]["llm_calls"], taken["scorers"]["input_tokens"]) == (1, 7)

    def test_concurrent_cases_keep_their_own_calls(self, tracer):
        cases = {n: usage.CaseUsage(f"c{n}") for n in range(1, 7)}

        def one(n):
            with usage.scope(cases[n], usage.TASK):
                self._calls_in_a_pool(tracer, (n, n))

        threads = [threading.Thread(target=one, args=(n,)) for n in cases]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        for n, case in cases.items():
            taken = case.take()
            assert (taken["task"]["llm_calls"], taken["task"]["input_tokens"]) == (2, 2 * n)

    def test_a_context_from_outside_every_scope_or_a_taken_case_adds_nothing(self, tracer):
        case = usage.CaseUsage("c")
        outside = otel_context.get_current()
        with usage.scope(case, usage.TASK):
            inside = otel_context.get_current()
            worker = threading.Thread(target=self._call_attached, args=(tracer, outside, 5))
            worker.start()
            worker.join()
        taken = case.take()
        late = threading.Thread(target=self._call_attached, args=(tracer, inside, 9))
        late.start()
        late.join()
        assert taken["task"]["llm_calls"] == 0
        assert case.take()["task"]["llm_calls"] == 0


# =============================================================================
# The engine records usage per case and per run
# =============================================================================
def _cases(*inputs):
    return [{"input": x, "id": f"c{x}"} for x in inputs]


@pytest.fixture
def capturing(monkeypatch, provider):
    monkeypatch.setattr(usage, "capture_active", lambda local: True)
    # The `tracer` fixture's provider is the one a local run's usage scopes let record.
    build_local_spans_only_on(provider)


class TestEngine:
    def test_task_and_scorer_usage_per_case_and_summed_per_run(self, capturing, tracer):
        def task(x):  # sync: runs in the engine's thread pool with the case's context
            with _llm(tracer, **{PROMPT: x, COMPLETION: 1}):
                pass
            return x

        async def judge(ctx):
            with _llm(tracer, **{PROMPT: 100, COMPLETION: 2, "llm.cost.total": 0.5}):
                await asyncio.sleep(0)
            return 1.0

        result = evaluate(name="u", dataset=_cases(1, 2), task=task, scorers=[judge], local=True)
        first = result.item_results[0].usage
        assert first["task"] == _bucket(
            llm_calls=1, **_covered(1, input_tokens=1, output_tokens=1, total_tokens=2)
        )
        assert first["scorers"] == _bucket(
            llm_calls=1,
            **_covered(1, input_tokens=100, output_tokens=2, total_tokens=102, cost=0.5),
            currency="USD",
        )
        assert result.usage["task"]["input_tokens"] == 3
        assert result.usage["scorers"]["cost"] == 1.0
        assert result.usage["scorers"]["llm_calls"] == 2

    def test_a_task_that_raised_keeps_the_calls_it_made(self, capturing, tracer):
        def task(x):
            with _llm(tracer, **{PROMPT: 4}):
                pass
            with _llm(tracer, **{PROMPT: 6}):
                pass
            raise RuntimeError("failed after two calls")

        result = evaluate(
            name="u", dataset=_cases(1), task=task, scorers=[lambda ctx: 1.0], local=True
        )
        item = result.item_results[0]
        assert item.error is not None
        assert item.usage["task"]["llm_calls"] == 2
        assert item.usage["task"]["input_tokens"] == 10
        assert item.usage["scorers"] == usage.empty_bucket()  # scorers never ran

    async def test_concurrent_cases_keep_their_own_usage(self, capturing, tracer):
        from traceroot.eval import evaluate_async

        async def task(x):
            for _ in range(2):
                with _llm(tracer, **{PROMPT: x}):
                    await asyncio.sleep(0.001 * (10 - x))
            return x

        def scorer(ctx):
            with _llm(tracer, **{PROMPT: 1000 + ctx.output}):
                time.sleep(0.001)
            return 1.0

        result = await evaluate_async(
            name="u",
            dataset=_cases(*range(1, 9)),
            task=task,
            scorers=[scorer],
            transport=FakeTransport(),
        )
        for item in result.item_results:
            x = item.input
            assert item.usage["task"]["input_tokens"] == 2 * x
            assert item.usage["scorers"]["input_tokens"] == 1000 + x

    def test_usage_is_null_when_capture_is_not_active(self, tracer):
        def task(x):
            with _llm(tracer, **{PROMPT: 1}):
                pass
            return x

        result = evaluate(
            name="u", dataset=_cases(1), task=task, scorers=[lambda ctx: 1.0], local=True
        )
        assert result.item_results[0].usage is None
        assert result.usage is None
