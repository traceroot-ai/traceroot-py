"""Finalization honesty.

The completion call runs in the engine's ``finally``, so it is the last thing that can go
wrong -- and the easiest place to lose the truth. Two rules:

  1. a completion failure never MASKS the error the run already failed with, and on its own
     it surfaces as ONE clear error (not a double traceback);
  2. per-case result POSTs that were dropped on the floor are COUNTED on the upload state,
     so a run that reports "uploaded" with silently-missing results is detectable.
"""

import asyncio

import pytest

from traceroot.eval import Dataset, EvalCase
from traceroot.eval.engine import _run
from traceroot.eval.results import UploadState
from traceroot.eval.transport import EvalCompletionError, FakeTransport


def _ds(n=1):
    ds = Dataset(name="d")
    for i in range(n):
        ds.upsert(EvalCase(input=i, id=f"c{i}", expected=i))
    return ds


def echo(x):
    return x


def ok(ctx):
    return 1.0


class _BrokenFinish(FakeTransport):
    """The live failure: /complete rejects the payload (400) after the run is done."""

    def finish_run(self, run, status=None, emitted_metrics=None):
        raise RuntimeError("HTTP 400: /complete rejected the payload")


class _DroppingResults(FakeTransport):
    """A backend that has not deployed the new per-case fields: every result POST 400s."""

    def record_item_result(self, run, item_result):
        raise RuntimeError("HTTP 400: unknown field 'passed'")


class _Registered(FakeTransport):
    """TraceRoot registers the run as ``platform-run-1``, as PlatformTransport records it."""

    def create_run(self, *args, **kwargs):
        self.run_id = "platform-run-1"
        return super().create_run(*args, **kwargs)


class _RegisteredBrokenFinish(_Registered, _BrokenFinish):
    """Registered, every result saved, and then /complete rejects closing the run."""


class _RegisteredDroppingBrokenFinish(_Registered, _DroppingResults, _BrokenFinish):
    """Registered, every result POST dropped, and then /complete rejects closing the run."""


class TestCompletionNeverMasksTheRealError:
    def test_run_failure_survives_a_failing_completion(self):
        # Body raises AND finish_run raises. The user must still see the real cause -- the
        # 400 buried a `RuntimeError: no running event loop` in the field.
        def boom(item, duration_ms):
            raise RuntimeError("no running event loop")

        with pytest.raises(RuntimeError) as excinfo:
            _run(
                name="r",
                data=_ds(1),
                task=echo,
                scorers=[ok],
                transport=_BrokenFinish(),
                on_case_complete=boom,
            )
        assert "no running event loop" in str(excinfo.value)
        assert not isinstance(excinfo.value, EvalCompletionError)
        # The completion failure is not lost either -- it rides along as secondary context.
        notes = " ".join(getattr(excinfo.value, "__notes__", []))
        assert "/complete rejected the payload" in notes

    def test_completion_failure_alone_is_one_clear_error(self):
        with pytest.raises(EvalCompletionError) as excinfo:
            _run(name="r", data=_ds(1), task=echo, scorers=[ok], transport=_BrokenFinish())
        err = excinfo.value
        assert "/complete rejected the payload" in str(err)  # names the completion failure
        assert "running" in str(err)  # says what it means for the run
        # One traceback, not two: the transport error is carried as data, not chained.
        assert err.__suppress_context__ is True
        assert err.__cause__ is None
        assert isinstance(err.completion_error, RuntimeError)


class TestARunWhoseCloseFailsIsHandedOver:
    """Every case ran and only closing the run on TraceRoot failed. The finished run is handed to
    ``on_run_result`` (the runner saves it from there) before the same EvalCompletionError is
    raised, as a run cancelled while closing is."""

    def test_the_finished_run_is_handed_over_before_the_error(self):
        handed = []
        with pytest.raises(EvalCompletionError) as excinfo:
            _run(
                name="r",
                data=_ds(3),
                task=echo,
                scorers=[ok],
                transport=_RegisteredBrokenFinish(),
                on_run_result=handed.append,
            )
        assert str(excinfo.value) == (
            "the evaluation ran but the run could not be finalized on the platform: "
            "RuntimeError: HTTP 400: /complete rejected the payload. The run stays 'running' "
            "until a retry completes it."
        )
        assert len(handed) == 1
        retained = handed[0]
        # Saved as a run TraceRoot didn't close: no link, nothing dropped, the close unconfirmed.
        assert retained.upload_state == UploadState(
            status="uploaded",
            dashboard_url=None,
            failed_result_count=0,
            unconfirmed_result_count=0,
            close_confirmed=False,
        )
        assert retained.run_id == "platform-run-1"
        assert [it.case_id for it in retained.item_results] == ["c0", "c1", "c2"]
        assert [[s.value for s in it.scores] for it in retained.item_results] == [[1.0]] * 3

        # Everything but the close is what the same run records when TraceRoot closes it.
        closed = _run(name="r", data=_ds(3), task=echo, scorers=[ok], transport=_Registered())
        assert retained.dataset == closed.dataset
        assert retained.score_summary == closed.score_summary
        assert retained.scorer_specs == closed.scorer_specs
        assert retained.emitted_metrics == closed.emitted_metrics
        assert retained.metadata == closed.metadata
        assert retained.local_run_id != closed.local_run_id

    def test_the_handed_over_run_counts_the_results_traceroot_dropped(self):
        handed = []
        with pytest.raises(EvalCompletionError):
            _run(
                name="r",
                data=_ds(2),
                task=echo,
                scorers=[ok],
                transport=_RegisteredDroppingBrokenFinish(),
                on_run_result=handed.append,
            )
        assert handed[0].upload_state.failed_result_count == 2
        assert handed[0].upload_state.close_confirmed is False

    def test_a_run_that_failed_before_closing_is_not_handed_over(self):
        handed = []

        def boom(item, duration_ms):
            raise RuntimeError("no running event loop")

        with pytest.raises(RuntimeError, match="no running event loop"):
            _run(
                name="r",
                data=_ds(1),
                task=echo,
                scorers=[ok],
                transport=_RegisteredBrokenFinish(),
                on_case_complete=boom,
                on_run_result=handed.append,
            )
        assert handed == []


class TestDroppedResultsAreCounted:
    def test_dropped_result_posts_are_surfaced_on_the_upload_state(self):
        run = _run(name="r", data=_ds(3), task=echo, scorers=[ok], transport=_DroppingResults())
        assert run.upload_state.status == "uploaded"
        assert run.upload_state.failed_result_count == 3
        assert run.upload_state.partial is True
        assert run.upload_state.to_dict()["failed_result_count"] == 3

    def test_a_clean_run_reports_no_dropped_results(self):
        run = _run(name="r", data=_ds(2), task=echo, scorers=[ok], transport=FakeTransport())
        assert run.upload_state.failed_result_count == 0
        assert run.upload_state.partial is False


class TestAnUnfinishedRunIsNotCompleted:
    """A run whose body did not get through its cases is ``incomplete``, whatever the reason.

    The completion call lives in the ``finally``, so it runs on the way out of a Ctrl-C too. Left
    to derive its own status it reports ``completed`` -- the platform then shows a green run for an
    evaluation that scored two cases out of five, disagreeing with the local artifact (which says
    ``incomplete``) and with the TypeScript SDK (which reports ``incomplete``)."""

    def test_a_keyboard_interrupt_finishes_the_run_incomplete(self):
        def interrupted(x):
            raise KeyboardInterrupt

        t = FakeTransport()
        with pytest.raises(KeyboardInterrupt):
            _run(name="r", data=_ds(1), task=interrupted, scorers=[ok], transport=t)
        assert ("finish_run", "incomplete") in t.calls

    def test_a_cancelled_run_finishes_the_run_incomplete(self):
        def cancelled(x):
            raise asyncio.CancelledError

        t = FakeTransport()
        with pytest.raises(asyncio.CancelledError):
            _run(name="r", data=_ds(1), task=cancelled, scorers=[ok], transport=t)
        assert ("finish_run", "incomplete") in t.calls

    def test_a_run_that_finished_its_cases_still_derives_its_own_status(self):
        t = FakeTransport()
        _run(name="r", data=_ds(2), task=echo, scorers=[ok], transport=t)
        # None = "you work it out from the error counts" (the transport's completed /
        # completed_with_errors rule). An errored CASE is not an unfinished RUN.
        assert ("finish_run", None) in t.calls
