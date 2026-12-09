"""A value the engine can't serialize for a span must not change the case's result (#210).

Recording a span attribute is bookkeeping, not part of the task or the scorer. Before this,
the task output was serialized inside the task's ``try``, so a task that returned normally was
reported as a task error and none of its scorers ran.
"""

import json

from traceroot.eval import Dataset, EvalCase, FakeTransport, evaluate
from traceroot.span_attributes import SpanAttributes


class Unserializable:
    """An object whose attribute introspection raises, as some proxies and lazy models do."""

    def __getattr__(self, name):
        raise RuntimeError("boom in __getattr__")

    @property
    def __dict__(self):
        raise RuntimeError("boom in __dict__")


def _one_case(input_value="x", expected=None):
    ds = Dataset(name="d")
    ds.upsert(EvalCase(input=input_value, id="c0", expected=expected))
    return ds


def always_one(ctx):
    return 1.0


def _by_name(spans):
    return {s.name: s for s in spans}


class TestTaskOutputThatCannotBeSerialized:
    def test_case_succeeds_and_scorers_run(self):
        result = evaluate(
            name="r", dataset=_one_case(), task=lambda x: Unserializable(), scorers=[always_one]
        )
        item = result.item_results[0]
        assert item.error is None
        assert [(s.name, s.value) for s in item.scores] == [("always_one", 1.0)]
        assert result.score_summary["always_one"].count == 1

    def test_scorer_receives_the_original_object(self):
        produced = Unserializable()
        seen = []

        def capture(ctx):
            seen.append(ctx.output)
            return 1.0

        evaluate(name="r", dataset=_one_case(), task=lambda x: produced, scorers=[capture])
        assert seen == [produced]

    def test_task_and_root_spans_say_why_the_output_is_missing(self, memory_exporter):
        evaluate(
            name="r",
            dataset=_one_case(),
            task=lambda x: Unserializable(),
            scorers=[always_one],
            report_to=FakeTransport(),
        )
        by = _by_name(memory_exporter.get_finished_spans())
        for span_name in ("task", "evaluation-item"):
            output = by[span_name].attributes[SpanAttributes.SPAN_OUTPUT]
            assert output.startswith("<value not captured: RuntimeError")
            assert SpanAttributes.EVAL_ERROR not in by[span_name].attributes
        # the scorer still ran and recorded its own output
        assert SpanAttributes.SPAN_OUTPUT in by["always_one"].attributes

    def test_scorer_span_input_falls_back_without_failing_the_scorer(self, memory_exporter):
        evaluate(
            name="r",
            dataset=_one_case(),
            task=lambda x: Unserializable(),
            scorers=[always_one],
            report_to=FakeTransport(),
        )
        scorer = _by_name(memory_exporter.get_finished_spans())["always_one"]
        assert scorer.attributes[SpanAttributes.SPAN_INPUT].startswith("<value not captured:")
        assert SpanAttributes.EVAL_ERROR not in scorer.attributes


class TestExceptionWhoseMessageAlsoRaises:
    def test_falls_back_to_the_exception_type(self, memory_exporter):
        class BadMessageError(Exception):
            def __str__(self):
                raise ValueError("no message either")

        class RaisesBadMessage:
            def __getattr__(self, name):
                raise BadMessageError()

            @property
            def __dict__(self):
                raise BadMessageError()

        result = evaluate(
            name="r",
            dataset=_one_case(),
            task=lambda x: RaisesBadMessage(),
            scorers=[always_one],
            report_to=FakeTransport(),
        )
        assert result.item_results[0].error is None
        task = _by_name(memory_exporter.get_finished_spans())["task"]
        assert (
            task.attributes[SpanAttributes.SPAN_OUTPUT] == "<value not captured: BadMessageError>"
        )


class TestUnchangedBehaviour:
    def test_tuple_keyed_output_from_the_issue_is_scored_and_captured(self, memory_exporter):
        result = evaluate(
            name="r",
            dataset=_one_case(),
            task=lambda x: {("cat", "dog"): 0.9},
            scorers=[always_one],
            report_to=FakeTransport(),
        )
        assert result.item_results[0].error is None
        assert result.score_summary["always_one"].mean == 1.0
        task = _by_name(memory_exporter.get_finished_spans())["task"]
        assert json.loads(task.attributes[SpanAttributes.SPAN_OUTPUT]) == {'["cat", "dog"]': 0.9}

    def test_a_task_that_raises_is_still_an_errored_case(self):
        def failing(x):
            raise ValueError("task broke")

        result = evaluate(name="r", dataset=_one_case(), task=failing, scorers=[always_one])
        item = result.item_results[0]
        assert item.error == "ValueError: task broke"
        assert item.scores == []

    def test_plain_output_is_captured_exactly_as_before(self, memory_exporter):
        evaluate(
            name="r",
            dataset=_one_case(),
            task=lambda x: {"answer": 42},
            scorers=[always_one],
            report_to=FakeTransport(),
        )
        task = _by_name(memory_exporter.get_finished_spans())["task"]
        assert json.loads(task.attributes[SpanAttributes.SPAN_OUTPUT]) == {"answer": 42}
