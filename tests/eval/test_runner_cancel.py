"""Ctrl+C while TraceRoot is slow to answer a cancelled run.

A result upload is a blocking call on a worker thread. Cancelling the run can't stop it, and
TraceRoot may already have saved the result when only its reply is late. A cancelled run keeps
that case, reported once and counted as unconfirmed when no reply came. A second Ctrl+C ends the
wait for the reply at once, and the case is kept and counted the same way.

Closing the run on TraceRoot is the last step before a cancelled run is saved. It gets what is left
of ``_CANCEL_SAVE_S`` after the cancellation; a close TraceRoot hasn't acknowledged by then is left
behind, and the run is saved with ``close_confirmed`` false. A close already under way when the run
is stopped gets the same budget, counted from the signal; that run had run every case, so it keeps
its status, and the suite stops after it. Either way the run file is written within traceroot-cli's
10 s grace. A second signal means "save now": the run stops waiting for result replies, and the
close gets at most ``_SAVE_NOW_CLOSE_S``, so the run file is written within the 2 s the CLI
leaves after a second Ctrl+C.

These tests interrupt a run with SIGINT, as the terminal does, while a fake TraceRoot holds the
reply to one saved result or to closing the run. SIGTERM and SIGHUP, which traceroot-cli forwards
too, stop a run the same way.
"""

import asyncio
import http.server
import json
import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path

import pytest

import traceroot
from traceroot.eval import Dataset, Evaluation, engine, runner
from traceroot.eval.engine import _CANCEL_SAVE_S, _SAVE_NOW_CLOSE_S
from traceroot.eval.platform import PlatformTransport
from traceroot.eval.runner import (
    Emitter,
    _CancelledError,
    _partial_result,
    _run_one,
    _stop_signals_as_ctrl_c,
)
from traceroot.eval.transport import FakeTransport

# traceroot-cli sends SIGTERM to the runner this long after Ctrl+C, or at once on a second Ctrl+C,
# and SIGKILL _CLI_KILL_S later.
_CLI_GRACE_S = 10.0
_CLI_KILL_S = 2.0
# The result POST's socket timeout: the longest TraceRoot can hold a reply.
_HOLD_S = 30.0


@pytest.fixture(autouse=True)
def _isolate():
    yield
    try:
        traceroot.shutdown()
    except Exception:
        pass
    traceroot._client = None


class _HeldReply(FakeTransport):
    """A TraceRoot that saves each result as it arrives (``calls``, as FakeTransport records them)
    but holds its reply to ``held``'s until ``reply`` is set, for up to ``_HOLD_S``. A result for
    ``failing`` is rejected instead.

    ``close`` is how it answers closing the run: at once (None), ``"silent"`` (it takes the close
    but replies only once ``close_reply`` is set, for up to ``_HOLD_S``), ``"failing"`` (it
    rejects the close) or ``"failing-late"`` (it takes the close and rejects it once
    ``close_reply`` is set). ``closing`` is set once it has taken the close."""

    def __init__(
        self, held: str | None = None, failing: str | None = None, close: str | None = None
    ) -> None:
        super().__init__()
        self.held = held
        self.failing = failing
        self.close = close
        self.held_saved = threading.Event()
        self.reply = threading.Event()
        self.replied = threading.Event()
        self.close_reply = threading.Event()
        self.close_replied = threading.Event()
        self.closing = threading.Event()

    def record_item_result(self, run, item_result):
        if item_result.case_id == self.failing:
            raise RuntimeError("HTTP 400: rejected")
        super().record_item_result(run, item_result)
        if item_result.case_id == self.held:
            self.held_saved.set()
            self.reply.wait(_HOLD_S)
            self.replied.set()

    def finish_run(self, run, status=None, emitted_metrics=None):
        state = super().finish_run(run, status, emitted_metrics)
        self.closing.set()
        if self.close == "failing":
            raise RuntimeError("HTTP 503: unavailable")
        if self.close == "silent":
            self.close_reply.wait(_HOLD_S)
            self.close_replied.set()
        if self.close == "failing-late":
            self.close_reply.wait(_HOLD_S)
            raise RuntimeError("HTTP 503: unavailable")
        return state

    def saved(self) -> list[str]:
        return sorted(c[1] for c in self.calls if c[0] == "record_item_result")


class _HeldReplyTakingTimeout(_HeldReply):
    """A ``_HeldReply`` whose close takes the time it is offered (``offered``), as
    PlatformTransport's does, but ignores it, so only the run's own wait bounds the save."""

    offered: float | None = None

    def finish_run(self, run, status=None, emitted_metrics=None, timeout=None):
        self.offered = timeout
        return super().finish_run(run, status, emitted_metrics)


class _HeldPlatformReply(PlatformTransport):
    """TraceRoot behind PlatformTransport's request seam: it saves each result as it arrives but
    holds its reply to ``held``'s until ``release`` is set, for up to ``_HOLD_S``. ``completed``
    is the body that closed the run."""

    def __init__(self, held: str) -> None:
        super().__init__("ds_held", api_key="tr-test-key", host_url="http://127.0.0.1:9")
        self.held = held
        self.held_saved = threading.Event()
        self.release = threading.Event()
        self.completed: dict | None = None

    def _request(self, method, path, body=None):
        if path == "/api/v1/public/evaluation-runs":
            return {"evaluation_run_id": "run_1"}
        if path.endswith("/results") and body["test_case_id"] == self.held:
            self.held_saved.set()
            self.release.wait(_HOLD_S)
        if path.endswith("/complete"):
            self.completed = body
        return {}


async def _task(x):
    if x == "stalled":
        await asyncio.sleep(60)  # still computing when Ctrl+C arrives
    return x


def _ok(ctx):
    return 1.0


def _evaluation(transport: FakeTransport, case_ids: list[str]) -> Evaluation:
    ds = Dataset("cancel")
    for case_id in case_ids:
        ds.add(input=case_id, id=case_id, expected=case_id)
    return Evaluation(
        name="cancel",
        dataset=ds,
        task=_task,
        scorers=[_ok],
        report_to=transport,
        max_concurrency=len(case_ids),
    )


def _saved(events: list[dict]) -> tuple[dict, list[str]]:
    """The run file and the case ids in the cases file the run's terminal event points at."""
    done = next(e for e in events if e["type"] == "evaluation_completed")
    run_doc = json.loads(Path(done["artifact"]["run"]).read_text())
    lines = Path(done["artifact"]["cases"]).read_text().splitlines()
    return run_doc, sorted(json.loads(line)["case_id"] for line in lines)


def _completed(events: list[dict]) -> list[str]:
    return [e["case_id"] for e in events if e["type"] == "case_completed"]


def _started(events: list[dict], case_id: str) -> bool:
    return any(e["type"] == "case_started" and e["case_id"] == case_id for e in events)


def _ctrl_c_when(ready: Callable[[], bool], then: Callable[[], None] | None = None) -> dict:
    """Send SIGINT to the main thread, where asyncio.run handles it, once ``ready()`` holds; then
    call ``then``. Returns a dict that gets ``at``, the monotonic time it was sent."""
    sent: dict[str, float] = {}
    main = threading.main_thread().ident

    def interrupt() -> None:
        deadline = time.monotonic() + 30
        while not ready():
            if time.monotonic() > deadline:
                return  # never sent: the run's own assertions report what was missing
            time.sleep(0.01)
        sent["at"] = time.monotonic()
        signal.pthread_kill(main, signal.SIGINT)
        if then is not None:
            then()

    threading.Thread(target=interrupt, daemon=True).start()
    return sent


def _interrupted_run(transport, case_ids, ready, tmp_path, then=None):
    """Run the evaluation through the runner, Ctrl+C it once ``ready(events)`` holds, and return
    (events, run file, cases file case ids, seconds from SIGINT until the files were written)."""
    # asyncio.run turns SIGINT into a cancellation of the run only over Python's default handler.
    assert signal.getsignal(signal.SIGINT) is signal.default_int_handler
    events: list[dict] = []
    emitter = Emitter(lambda line: events.append(json.loads(line)))
    sent = _ctrl_c_when(lambda: ready(events), then)
    out = tmp_path / "runs"
    with pytest.raises(_CancelledError):
        _run_one(
            _evaluation(transport, case_ids),
            {"reporting": True, "out_dir": str(out)},
            emitter,
        )
    written_after = time.monotonic() - sent["at"]
    run_doc, case_ids_saved = _saved(events)
    return events, run_doc, case_ids_saved, written_after


@pytest.mark.skipif(sys.platform == "win32", reason="signal.pthread_kill is POSIX")
class TestHeldReply:
    def test_a_saved_result_whose_reply_is_held_is_kept_once_and_counted_unconfirmed(
        self, tmp_path, monkeypatch
    ):
        thread_errors = []
        monkeypatch.setattr(threading, "excepthook", thread_errors.append)
        t = _HeldReply(held="slow")
        try:
            events, run_doc, case_ids, written_after = _interrupted_run(
                t,
                ["a", "b", "c", "slow", "stalled"],
                lambda events: (
                    t.held_saved.is_set()
                    and len(_completed(events)) == 3
                    and _started(events, "stalled")
                ),
                tmp_path,
            )
        finally:
            t.reply.set()  # TraceRoot replies only after the run was saved

        # Saved well within the CLI's grace, although the reply is held for up to _HOLD_S.
        assert written_after < _CLI_GRACE_S - 2, f"run file written {written_after:.1f}s after"

        # The case whose result TraceRoot saved is kept and reported once; the one still
        # computing is left out and never uploaded.
        assert sorted(_completed(events)) == ["a", "b", "c", "slow"]
        assert case_ids == ["a", "b", "c", "slow"]
        assert sorted(c["case_id"] for c in run_doc["cases"]) == ["a", "b", "c", "slow"]
        assert run_doc["status"] == "incomplete"
        assert run_doc["is_final"] is False
        assert run_doc["upload"]["unconfirmed_result_count"] == 1
        assert run_doc["upload"]["failed_result_count"] == 0
        assert run_doc["upload"]["close_confirmed"] is True
        done = next(e for e in events if e["type"] == "evaluation_completed")
        assert done["status"] == "incomplete"
        assert done["counts"]["cases"] == 4

        # TraceRoot holds the same cases, and the run was closed incomplete.
        assert t.saved() == case_ids
        assert ("finish_run", "incomplete") in t.calls

        # The late reply, after the run was saved, reports nothing a second time.
        assert t.replied.wait(5)
        time.sleep(0.2)  # let the upload thread finish with it
        assert sorted(_completed(events)) == ["a", "b", "c", "slow"]
        assert thread_errors == []

    def test_a_reply_that_comes_while_the_run_waits_is_confirmed(self, tmp_path):
        t = _HeldReply(held="slow")

        def reply_soon() -> None:
            time.sleep(0.5)
            t.reply.set()

        events, run_doc, case_ids, written_after = _interrupted_run(
            t,
            ["a", "b", "slow", "stalled"],
            lambda events: (
                t.held_saved.is_set()
                and len(_completed(events)) == 2
                and _started(events, "stalled")
            ),
            tmp_path,
            then=reply_soon,
        )
        # The run waited for the reply, not for a bound it no longer needed.
        assert written_after < 3, f"run file written {written_after:.1f}s after"
        assert sorted(_completed(events)) == ["a", "b", "slow"]
        assert case_ids == ["a", "b", "slow"]
        assert run_doc["upload"]["unconfirmed_result_count"] == 0
        assert run_doc["upload"]["failed_result_count"] == 0
        assert run_doc["upload"]["close_confirmed"] is True
        assert t.saved() == case_ids

    def test_a_second_ctrl_c_while_a_reply_is_held_keeps_the_case_unconfirmed(self, tmp_path):
        # Ctrl+C again 1 s after the first ends the wait for the held reply at once. The case is
        # kept all the same and counted as unconfirmed, and closing the run doesn't count it as
        # scored, since TraceRoot never acknowledged it.
        t = _HeldPlatformReply(held="slow")
        main = threading.main_thread().ident

        def ctrl_c_again() -> None:
            time.sleep(1.0)
            signal.pthread_kill(main, signal.SIGINT)

        try:
            events, run_doc, case_ids, written_after = _interrupted_run(
                t,
                ["a", "b", "slow", "stalled"],
                lambda events: (
                    t.held_saved.is_set()
                    and len(_completed(events)) == 2
                    and _started(events, "stalled")
                ),
                tmp_path,
                then=ctrl_c_again,
            )
        finally:
            t.release.set()

        # Saved right after the second Ctrl+C, not at the end of the drain.
        assert written_after < 2.5, f"run file written {written_after:.1f}s after"
        assert sorted(_completed(events)) == ["a", "b", "slow"]
        assert case_ids == ["a", "b", "slow"]
        assert sorted(c["case_id"] for c in run_doc["cases"]) == ["a", "b", "slow"]
        assert run_doc["status"] == "incomplete"
        assert run_doc["upload"]["unconfirmed_result_count"] == 1
        assert run_doc["upload"]["failed_result_count"] == 0
        assert t.completed is not None
        assert t.completed["status"] == "incomplete"
        assert t.completed["scored_count"] == 2

    def test_an_interrupted_run_keeps_its_failed_result_count(self, tmp_path):
        t = _HeldReply(failing="bad")
        _events, run_doc, case_ids, _ = _interrupted_run(
            t,
            ["a", "bad", "stalled"],
            lambda events: len(_completed(events)) == 2 and _started(events, "stalled"),
            tmp_path,
        )
        # The case is kept, as on a completed run; its upload failure is counted.
        assert case_ids == ["a", "bad"]
        assert t.saved() == ["a"]
        assert run_doc["upload"]["failed_result_count"] == 1
        assert run_doc["upload"]["unconfirmed_result_count"] == 0
        assert run_doc["upload"]["close_confirmed"] is True


class _SlowRegistration(_HeldReply):
    """A ``_HeldReply`` that takes ``register_s`` to register the run (``registering`` is set as
    it starts) and gives it an id, as TraceRoot does, or rejects it when ``rejected``."""

    def __init__(self, register_s: float, rejected: bool = False, **kwargs) -> None:
        super().__init__(**kwargs)
        self.register_s = register_s
        self.rejected = rejected
        self.registering = threading.Event()

    def create_run(self, *args, **kwargs):
        self.registering.set()
        time.sleep(self.register_s)
        if self.rejected:
            raise RuntimeError("HTTP 400: rejected")
        handle = super().create_run(*args, **kwargs)
        self.run_id = "run_1"
        return handle


@pytest.mark.skipif(sys.platform == "win32", reason="signal.pthread_kill is POSIX")
class TestCancelledWhileRegistering:
    def test_the_registered_run_is_closed_within_the_budget_from_the_signal(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.setattr(engine, "_CANCEL_SAVE_S", 1.5)
        t = _SlowRegistration(register_s=0.5, close="silent")
        try:
            events, run_doc, case_ids, written_after = _interrupted_run(
                t, ["a", "b"], lambda events: t.registering.is_set(), tmp_path
            )
        finally:
            t.close_reply.set()

        # The registration isn't cut short, but the budget counts from the signal, not from its end.
        assert 1.25 <= written_after < 1.9, f"run file written {written_after:.1f}s after"
        assert case_ids == []
        assert _completed(events) == []
        assert run_doc["status"] == "incomplete"
        assert run_doc["run_id"] == "run_1"
        assert run_doc["upload"]["close_confirmed"] is False
        assert ("finish_run", "incomplete") in t.calls

    def test_a_run_stopped_again_before_traceroot_answers_its_registration_is_unconfirmed(
        self, tmp_path
    ):
        # Ctrl+C during the registration, then Ctrl+C again before TraceRoot answers it. The run is
        # saved without the answer. TraceRoot may still create a run that nothing closes, so the run
        # file can't say the close was confirmed.
        t = _SlowRegistration(register_s=1.5)
        main = threading.main_thread().ident

        def ctrl_c_again() -> None:
            time.sleep(0.3)
            signal.pthread_kill(main, signal.SIGINT)

        events, run_doc, case_ids, _ = _interrupted_run(
            t, ["a", "b"], lambda events: t.registering.is_set(), tmp_path, then=ctrl_c_again
        )
        assert case_ids == []
        assert _completed(events) == []
        assert run_doc["status"] == "incomplete"
        assert run_doc["run_id"] is None
        assert run_doc["upload"]["close_confirmed"] is False
        assert not any(c[0] == "finish_run" for c in t.calls)

    def test_a_registration_traceroot_rejects_leaves_no_run_to_close(self, tmp_path):
        # A registration that fails created no run, so a run saved after it has nothing unclosed.
        t = _SlowRegistration(register_s=0.3, rejected=True)
        _events, run_doc, case_ids, _ = _interrupted_run(
            t, ["a", "b"], lambda events: t.registering.is_set(), tmp_path
        )
        assert case_ids == []
        assert run_doc["run_id"] is None
        assert run_doc["upload"]["close_confirmed"] is True
        assert not any(c[0] == "finish_run" for c in t.calls)

    def test_a_run_cancelled_before_it_registers_is_not_registered(
        self, monkeypatch, memory_exporter
    ):
        # Publishing the dataset blocks the run's own thread, so a Ctrl+C during it is seen only
        # once it ends, and then the run isn't registered at all.
        # With an API key set, the run initializes tracing, so the suite's shared provider
        # (memory_exporter) has to be registered first, or the later tracing tests get no spans.
        publishing = threading.Event()

        def publish(data):
            publishing.set()
            time.sleep(0.3)

        t = FakeTransport()
        monkeypatch.setenv("TRACEROOT_API_KEY", "tr-test-key")
        monkeypatch.setattr(engine, "_auto_publish", publish)
        monkeypatch.setattr(engine, "_auto_transport", lambda *a, **k: t)
        ds = Dataset("unsynced")
        ds.add(input="a", id="a", expected="a")
        assert signal.getsignal(signal.SIGINT) is signal.default_int_handler
        _ctrl_c_when(publishing.is_set)
        with pytest.raises(KeyboardInterrupt):
            engine._run(name="r", data=ds, task=_task, scorers=[_ok])
        assert publishing.is_set()
        assert [c[0] for c in t.calls] == []


@pytest.mark.skipif(sys.platform == "win32", reason="signal.pthread_kill is POSIX")
class TestSlowClose:
    """Closing a cancelled run gets what is left of ``_CANCEL_SAVE_S`` after the cancellation.
    Shortened here; the end-to-end tests below use the real bounds."""

    def test_a_close_traceroot_never_answers_is_left_behind_and_the_run_saved(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.setattr(engine, "_CANCEL_SAVE_S", 1.0)
        thread_errors = []
        monkeypatch.setattr(threading, "excepthook", thread_errors.append)
        t = _HeldReplyTakingTimeout(close="silent")
        try:
            events, run_doc, case_ids, written_after = _interrupted_run(
                t,
                ["a", "b", "stalled"],
                lambda events: len(_completed(events)) == 2 and _started(events, "stalled"),
                tmp_path,
            )
        finally:
            t.close_reply.set()  # TraceRoot answers only after the run was saved

        # The close was offered the whole budget, and the run didn't wait past it.
        assert t.offered is not None and 0.75 < t.offered <= 1.0, t.offered
        assert 0.9 <= written_after < 1.5, f"run file written {written_after:.1f}s after"
        assert case_ids == ["a", "b"]
        assert sorted(_completed(events)) == ["a", "b"]
        assert run_doc["status"] == "incomplete"
        assert run_doc["upload"]["close_confirmed"] is False
        assert ("finish_run", "incomplete") in t.calls

        # The late answer, after the run was saved, changes nothing and raises nowhere.
        assert t.close_replied.wait(5)
        time.sleep(0.2)  # let the close thread finish with it
        assert thread_errors == []

    def test_the_close_gets_only_what_the_drain_left_of_the_budget(self, tmp_path, monkeypatch):
        # Nothing else is running, so the run sees its cancellation only once the held result's
        # drain ends. The budget still counts from the cancellation.
        monkeypatch.setattr(engine, "_CANCEL_DRAIN_S", 1.5)
        monkeypatch.setattr(engine, "_CANCEL_SAVE_S", 3.0)
        t = _HeldReplyTakingTimeout(held="slow", close="silent")
        try:
            _events, run_doc, case_ids, written_after = _interrupted_run(
                t,
                ["a", "b", "slow"],
                lambda events: t.held_saved.is_set() and len(_completed(events)) == 2,
                tmp_path,
            )
        finally:
            t.reply.set()
            t.close_reply.set()

        # The close was offered what the drain left.
        assert t.offered is not None and 1.25 < t.offered <= 1.5, t.offered
        assert 2.5 <= written_after < 3.75, f"run file written {written_after:.1f}s after"
        assert case_ids == ["a", "b", "slow"]
        assert run_doc["upload"]["unconfirmed_result_count"] == 1
        assert run_doc["upload"]["close_confirmed"] is False

    def test_a_second_ctrl_c_while_a_result_drains_gives_the_close_only_what_is_left(
        self, tmp_path
    ):
        # Ctrl+C again 1 s after the first, while a held result's reply is awaited: the run stops
        # waiting for it, and closing the run is offered at most _SAVE_NOW_CLOSE_S.
        t = _HeldReplyTakingTimeout(held="slow", close="silent")
        main = threading.main_thread().ident

        def ctrl_c_again() -> None:
            time.sleep(1.0)
            signal.pthread_kill(main, signal.SIGINT)

        try:
            _events, run_doc, case_ids, written_after = _interrupted_run(
                t,
                ["a", "b", "slow", "stalled"],
                lambda events: (
                    t.held_saved.is_set()
                    and len(_completed(events)) == 2
                    and _started(events, "stalled")
                ),
                tmp_path,
                then=ctrl_c_again,
            )
        finally:
            t.reply.set()
            t.close_reply.set()

        assert t.offered is not None and 0.75 < t.offered <= _SAVE_NOW_CLOSE_S, t.offered
        assert 1.75 <= written_after < 2.5, f"run file written {written_after:.1f}s after"
        # The finished cases are saved. What happens to the held result's case is the subject of
        # the held-reply tests.
        assert {"a", "b"} <= set(case_ids)
        assert run_doc["status"] == "incomplete"
        assert run_doc["upload"]["close_confirmed"] is False
        assert ("finish_run", "incomplete") in t.calls

    @pytest.mark.parametrize("answer_s", [None, 0.5], ids=["never-answered", "answered-in-time"])
    @pytest.mark.parametrize("stalled", [True, False], ids=["cancelled-close", "ordinary-close"])
    def test_a_second_ctrl_c_while_the_close_waits_gives_it_at_most_a_second_more(
        self, tmp_path, stalled, answer_s
    ):
        # Ctrl+C, then Ctrl+C again while TraceRoot holds the reply to closing the run: the close
        # the cancelled run sent, or the ordinary one a run that ran every case was waiting on.
        # From the second Ctrl+C the close gets _SAVE_NOW_CLOSE_S, and a reply within it counts.
        t = _HeldReply(close="silent")
        main = threading.main_thread().ident
        second: dict[str, float] = {}

        def ctrl_c_again() -> None:
            t.closing.wait(5)
            time.sleep(0.2)
            second["at"] = time.monotonic()
            signal.pthread_kill(main, signal.SIGINT)
            if answer_s is not None:
                time.sleep(answer_s)
                t.close_reply.set()

        if stalled:
            case_ids, status = ["a", "stalled"], "incomplete"

            def ready(events):
                return len(_completed(events)) == 1 and _started(events, "stalled")

        else:
            case_ids, status = ["a", "b"], "completed"

            def ready(events):
                return t.closing.is_set()

        try:
            _events, run_doc, saved_ids, _ = _interrupted_run(
                t, case_ids, ready, tmp_path, then=ctrl_c_again
            )
            saved_after = time.monotonic() - second["at"]
        finally:
            t.close_reply.set()

        if answer_s is None:
            assert 0.9 <= saved_after < 1.5, f"run file written {saved_after:.1f}s after the second"
            assert run_doc["upload"]["close_confirmed"] is False
        else:
            assert answer_s <= saved_after < 0.9, f"run file written {saved_after:.1f}s after"
            assert run_doc["upload"]["close_confirmed"] is True
        assert saved_ids == [c for c in case_ids if c != "stalled"]
        assert run_doc["status"] == status

    def test_a_close_that_takes_no_timeout_is_still_bounded(self, tmp_path, monkeypatch):
        # A transport whose finish_run has no timeout parameter isn't offered one.
        monkeypatch.setattr(engine, "_CANCEL_SAVE_S", 1.0)
        t = _HeldReply(close="silent")
        try:
            _events, run_doc, case_ids, written_after = _interrupted_run(
                t,
                ["a", "stalled"],
                lambda events: len(_completed(events)) == 1 and _started(events, "stalled"),
                tmp_path,
            )
        finally:
            t.close_reply.set()
        assert 0.9 <= written_after < 1.5, f"run file written {written_after:.1f}s after"
        assert case_ids == ["a"]
        assert run_doc["upload"]["close_confirmed"] is False

    def test_a_run_stopped_while_it_closes_keeps_its_status_within_the_budget(
        self, tmp_path, monkeypatch
    ):
        # Every case finished and the run was closing as usual, unbounded, when Ctrl+C came. From
        # then on the close gets the budget a cancelled run's close does, counted from the signal,
        # and the run keeps the status the close sent.
        monkeypatch.setattr(engine, "_CANCEL_SAVE_S", 1.0)
        thread_errors = []
        monkeypatch.setattr(threading, "excepthook", thread_errors.append)
        t = _HeldReplyTakingTimeout(close="silent")
        try:
            events, run_doc, case_ids, written_after = _interrupted_run(
                t, ["a", "b"], lambda events: t.closing.is_set(), tmp_path
            )
        finally:
            t.close_reply.set()  # TraceRoot answers only after the run was saved

        # The close was the ordinary one, sent before the signal: no status and no bound.
        assert ("finish_run", None) in t.calls
        assert t.offered is None
        assert 0.9 <= written_after < 1.5, f"run file written {written_after:.1f}s after"
        assert case_ids == ["a", "b"]
        assert sorted(_completed(events)) == ["a", "b"]
        done = next(e for e in events if e["type"] == "evaluation_completed")
        assert done["status"] == "completed"
        assert run_doc["status"] == "completed"
        assert run_doc["is_final"] is True
        assert run_doc["upload"]["close_confirmed"] is False

        # The late answer, after the run was saved, changes nothing and raises nowhere.
        assert t.close_replied.wait(5)
        time.sleep(0.2)  # let the close thread finish with it
        assert thread_errors == []

    def test_a_run_stopped_while_it_closes_is_saved_when_the_close_then_fails(
        self, tmp_path, monkeypatch
    ):
        # TraceRoot rejects the close shortly after Ctrl+C. The run is saved all the same, with
        # the status the close sent and an unconfirmed close.
        monkeypatch.setattr(engine, "_CANCEL_SAVE_S", 3.0)
        t = _HeldReply(close="failing-late")

        def reject_soon() -> None:
            time.sleep(0.3)
            t.close_reply.set()

        events, run_doc, case_ids, written_after = _interrupted_run(
            t, ["a", "b"], lambda events: t.closing.is_set(), tmp_path, then=reject_soon
        )
        # Saved once the close failed, not at the end of the budget.
        assert written_after < 1.5, f"run file written {written_after:.1f}s after"
        assert case_ids == ["a", "b"]
        done = next(e for e in events if e["type"] == "evaluation_completed")
        assert done["status"] == "completed"
        assert run_doc["status"] == "completed"
        assert run_doc["upload"]["close_confirmed"] is False
        assert ("finish_run", None) in t.calls

    def test_a_close_traceroot_rejects_is_recorded_with_the_counts(self, tmp_path):
        t = _HeldReply(failing="bad", close="failing")
        _events, run_doc, case_ids, _ = _interrupted_run(
            t,
            ["a", "bad", "stalled"],
            lambda events: len(_completed(events)) == 2 and _started(events, "stalled"),
            tmp_path,
        )
        assert case_ids == ["a", "bad"]
        assert run_doc["status"] == "incomplete"
        assert run_doc["upload"]["close_confirmed"] is False
        assert run_doc["upload"]["failed_result_count"] == 1
        assert ("finish_run", "incomplete") in t.calls


class TestRunSavedBeforeItWasFinalized:
    """A run saved without the engine having reported how it was finalized (stopped again while
    it was being closed, say) can't claim that TraceRoot closed it."""

    def test_a_registered_run_is_saved_with_an_unconfirmed_close(self):
        evaluation = _evaluation(FakeTransport(), ["a"])
        partial = _partial_result(evaluation, [], None, "local_1", "run_1")
        assert partial.upload_state.close_confirmed is False

    def test_a_run_that_never_registered_has_nothing_to_close(self):
        evaluation = _evaluation(FakeTransport(), ["a"])
        assert _partial_result(evaluation, [], None).upload_state.close_confirmed is True


@pytest.mark.skipif(sys.platform == "win32", reason="SIGHUP and raise_signal semantics are POSIX")
class TestStopSignals:
    """SIGTERM and SIGHUP are handled exactly as SIGINT is at that moment."""

    @pytest.fixture(autouse=True)
    def _restore_handlers(self):
        saved = {s: signal.getsignal(s) for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)}
        yield
        for signum, handler in saved.items():
            signal.signal(signum, handler)

    def test_they_reach_the_sigint_handler_and_are_restored_after(self):
        seen = []
        signal.signal(signal.SIGINT, lambda signum, frame: seen.append(signum))
        with _stop_signals_as_ctrl_c():
            signal.raise_signal(signal.SIGTERM)
            signal.raise_signal(signal.SIGHUP)
        assert seen == [signal.SIGINT, signal.SIGINT]
        assert signal.getsignal(signal.SIGTERM) is signal.SIG_DFL
        assert signal.getsignal(signal.SIGHUP) is signal.SIG_DFL

    def test_the_first_cancels_a_run_and_the_next_is_a_second_ctrl_c(self):
        assert signal.getsignal(signal.SIGINT) is signal.default_int_handler
        second: list[type] = []

        async def run():
            signal.raise_signal(signal.SIGTERM)
            try:
                await asyncio.sleep(5)
            except asyncio.CancelledError:
                try:
                    signal.raise_signal(signal.SIGHUP)
                except KeyboardInterrupt as exc:
                    second.append(type(exc))
                raise

        with _stop_signals_as_ctrl_c(), pytest.raises(KeyboardInterrupt):
            asyncio.run(run())
        assert second == [KeyboardInterrupt]

    def test_outside_a_run_they_raise_keyboard_interrupt(self):
        with _stop_signals_as_ctrl_c(), pytest.raises(KeyboardInterrupt):
            signal.raise_signal(signal.SIGTERM)

    def test_nothing_is_installed_when_sigint_is_ignored(self):
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        with _stop_signals_as_ctrl_c():
            assert signal.getsignal(signal.SIGTERM) is signal.SIG_DFL
            assert signal.getsignal(signal.SIGHUP) is signal.SIG_DFL

    def test_an_ignored_signal_stays_ignored(self):
        signal.signal(signal.SIGHUP, signal.SIG_IGN)
        with _stop_signals_as_ctrl_c():
            assert signal.getsignal(signal.SIGHUP) is signal.SIG_IGN
            assert signal.getsignal(signal.SIGTERM) is not signal.SIG_DFL
        assert signal.getsignal(signal.SIGHUP) is signal.SIG_IGN

    def test_nothing_is_installed_off_the_main_thread(self):
        seen = []

        def enter() -> None:
            with _stop_signals_as_ctrl_c():
                seen.append(signal.getsignal(signal.SIGTERM))

        thread = threading.Thread(target=enter)
        thread.start()
        thread.join()
        assert seen == [signal.SIG_DFL]


# ---------------------------------------------------------------------------
# The runner as traceroot-cli drives it: a process group of its own, SIGINT to the group, and the
# group killed if it is still alive when the CLI's grace runs out.
# ---------------------------------------------------------------------------
_EVAL_SRC = """
from traceroot import Dataset, Evaluation

ds = Dataset("held-reply")
for case_id in ("a", "b", "c", "slow"):
    ds.add(input=case_id, id=case_id, expected=case_id)

def task(x):
    return x

def scored(ctx):
    return 1.0

held_reply = Evaluation(
    name="held-reply",
    dataset=ds,
    task=task,
    scorers=[scored],
    dataset_id="ds_held",
    max_concurrency=4,
)
"""

# Two evaluations in one file, run in turn.
_TWO_EVALS_SRC = """
from traceroot import Dataset, Evaluation

def task(x):
    return x

def scored(ctx):
    return 1.0

first_ds = Dataset("first")
for case_id in ("a", "b"):
    first_ds.add(input=case_id, id=case_id, expected=case_id)

second_ds = Dataset("second")
second_ds.add(input="z", id="z", expected="z")

first = Evaluation(
    name="first", dataset=first_ds, task=task, scorers=[scored], dataset_id="ds_first"
)
second = Evaluation(
    name="second", dataset=second_ds, task=task, scorers=[scored], dataset_id="ds_second"
)
"""

# Three cases finish and one is still computing when the run is stopped. The process's atexit
# handlers leave a file in the runner's directory when they run.
_STALLED_EVAL_SRC = """
import asyncio
import atexit
from pathlib import Path

from traceroot import Dataset, Evaluation

atexit.register(lambda: Path("atexit-ran").write_text("1"))

ds = Dataset("stalled")
for case_id in ("a", "b", "c", "stalled"):
    ds.add(input=case_id, id=case_id, expected=case_id)

async def task(x):
    if x == "stalled":
        await asyncio.sleep(60)
    return x

def scored(ctx):
    return 1.0

stalled = Evaluation(
    name="stalled",
    dataset=ds,
    task=task,
    scorers=[scored],
    dataset_id="ds_stalled",
    max_concurrency=4,
)
"""

# As above, but the case still computing is a sync task blocked in a call the cancellation can't
# interrupt, as a task reading a provider's stream can be: its thread outlives the run.
_STUCK_EVAL_SRC = """
import atexit
import time
from pathlib import Path

from traceroot import Dataset, Evaluation

atexit.register(lambda: Path("atexit-ran").write_text("1"))

ds = Dataset("stuck")
for case_id in ("a", "b", "c", "stuck"):
    ds.add(input=case_id, id=case_id, expected=case_id)

def task(x):
    if x == "stuck":
        print("stuck-task-output")
        time.sleep(60)
    return x

def scored(ctx):
    return 1.0

stuck = Evaluation(
    name="stuck",
    dataset=ds,
    task=task,
    scorers=[scored],
    dataset_id="ds_stuck",
    max_concurrency=4,
)
"""

# As above, but the stuck case's thread is blocked writing to stdout, a pipe nobody reads: the pipe
# is full and the thread holds the stream with output it can't write.
_STUCK_WRITING_EVAL_SRC = """
import sys

from traceroot import Dataset, Evaluation

ds = Dataset("stuck-writing")
for case_id in ("a", "b", "c", "stuck"):
    ds.add(input=case_id, id=case_id, expected=case_id)

def task(x):
    if x == "stuck":
        sys.stdout.write("x" * (1 << 20))  # more than any pipe holds
        sys.stdout.flush()
    return x

def scored(ctx):
    return 1.0

stuck_writing = Evaluation(
    name="stuck-writing",
    dataset=ds,
    task=task,
    scorers=[scored],
    dataset_id="ds_stuck_writing",
    max_concurrency=4,
)
"""

# How long the fake TraceRoot holds a reply it never sends: past the end of any test.
_NEVER_S = 120.0


class _FakeTraceRoot(http.server.ThreadingHTTPServer):
    """Just the endpoints an uploaded run calls. Saves each case result as it arrives, but holds
    its reply to ``held``'s for ``hold_s``. With ``silent_close`` it takes the request closing the
    run and never answers it, and with ``silent_traces`` each span export, the first arriving at
    ``traces_at`` (wall-clock time). It answers the run's registration ``register_s`` after it arrives (at
    ``registered_at``). Serves while used as a context manager."""

    def __init__(
        self,
        held: str | None = None,
        hold_s: float = 0.0,
        silent_close: bool = False,
        register_s: float = 0.0,
        silent_traces: bool = False,
    ) -> None:
        self.held = held
        self.hold_s = hold_s
        self.silent_close = silent_close
        self.register_s = register_s
        self.silent_traces = silent_traces
        self.registered_at: float | None = None
        self.traces_at: float | None = None
        self.results: list[str] = []
        self.completed_as: str | None = None
        self.close_requests = 0
        self.held_saved = threading.Event()
        self.release = threading.Event()
        super().__init__(("127.0.0.1", 0), _FakeTraceRootHandler)

    def __enter__(self):
        threading.Thread(target=self.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *exc):
        self.release.set()
        self.shutdown()
        self.server_close()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server_address[1]}"

    def handle_error(self, request, client_address):
        pass  # the runner exits without reading a held reply: a broken pipe is expected


class _FakeTraceRootHandler(http.server.BaseHTTPRequestHandler):
    server: _FakeTraceRoot

    def log_message(self, format, *args):
        pass

    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        if self.path == "/api/v1/public/evaluation-runs":
            self.server.registered_at = time.monotonic()
            time.sleep(self.server.register_s)
            return self._reply({"evaluation_run_id": "run_1"})
        if self.path.endswith("/results"):
            case_id = json.loads(body)["test_case_id"]
            self.server.results.append(case_id)
            if case_id == self.server.held:
                self.server.held_saved.set()
                self.server.release.wait(self.server.hold_s)
            return self._reply({})
        if self.path.endswith("/complete"):
            self.server.completed_as = json.loads(body)["status"]
            self.server.close_requests += 1
            if self.server.silent_close:
                self.server.release.wait(_NEVER_S)
                return None  # the runner is gone by now
        if self.path.endswith("/traces") and self.server.silent_traces:
            if self.server.traces_at is None:
                self.server.traces_at = time.time()
            self.server.release.wait(_NEVER_S)
            return None
        return self._reply({})  # completion, span export

    def _reply(self, payload: dict) -> None:
        data = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def _read_events(path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _stopped_runner(
    tmp_path,
    host,
    src,
    ready,
    signum=signal.SIGINT,
    unread_stdout=False,
    again_after=None,
    again_signum=signal.SIGTERM,
):
    """Run the evaluation in ``src`` through the runner as traceroot-cli does for an uploaded run:
    in a process group of its own, ``signum`` sent to the group once ``ready(events)`` holds, and
    the group killed if it is still running ``_CLI_GRACE_S`` later. With ``again_after``, SIGTERM
    follows that many seconds after the first signal, as traceroot-cli sends it on a second
    Ctrl+C (or ``again_signum``, the SIGINT a terminal sends the group on a second Ctrl+C), and the
    group is killed if it is still running ``_CLI_KILL_S`` after that. With
    ``unread_stdout`` the runner's stdout is a pipe nobody reads until it has exited; its stderr is
    still logged.

    Returns (exit status, or None when it had to be killed; events; runner output; wall-clock time
    the last signal was sent; seconds from the last signal until the runner exited)."""
    evals = tmp_path / "evals"
    evals.mkdir()
    (evals / "stopped_eval.py").write_text(src)
    event_file = tmp_path / "events.ndjson"
    env = {k: v for k, v in os.environ.items() if not k.startswith(("TRACEROOT_", "OTEL_"))}
    # What the CLI sets for an uploaded run.
    env.update(
        TRACEROOT_API_KEY="tr-test-key",
        TRACEROOT_HOST_URL=host.url,
        TRACEROOT_EVAL_EVENT_FILE=str(event_file),
        TRACEROOT_EVAL_OPTIONS=json.dumps({"reporting": True, "out_dir": str(tmp_path / "runs")}),
    )
    log_path = tmp_path / "runner.log"
    status: int | None = None
    with open(log_path, "w") as log_file:
        child = subprocess.Popen(
            [sys.executable, "-m", "traceroot.eval.runner", str(evals)],
            env=env,
            cwd=tmp_path,
            stdout=subprocess.PIPE if unread_stdout else log_file,
            stderr=log_file,
            start_new_session=True,  # a process group of its own, as the CLI spawns it
        )
        try:
            deadline = time.monotonic() + 60
            while not ready(_read_events(event_file)):
                assert child.poll() is None, log_path.read_text()
                assert time.monotonic() < deadline, log_path.read_text()
                time.sleep(0.05)

            sent_at = time.time()
            sent = time.monotonic()
            os.killpg(child.pid, signum)
            grace = _CLI_GRACE_S
            if again_after is not None:
                time.sleep(again_after)
                assert child.poll() is None, log_path.read_text()
                sent_at = time.time()
                sent = time.monotonic()
                os.killpg(child.pid, again_signum)
                grace = _CLI_KILL_S
            try:
                status = child.wait(grace)
            except subprocess.TimeoutExpired:
                pass
            exited_after = time.monotonic() - sent
        finally:
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
            if child.stdout is not None:
                child.stdout.close()
    return status, _read_events(event_file), log_path.read_text(), sent_at, exited_after


def _written_at(events: list[dict]) -> float:
    """Wall-clock time the run's terminal event's run file and cases file were last written."""
    done = next(e for e in events if e["type"] == "evaluation_completed")
    return max(Path(done["artifact"][k]).stat().st_mtime for k in ("run", "cases"))


@pytest.mark.skipif(sys.platform == "win32", reason="process groups and these signals are POSIX")
@pytest.mark.parametrize(
    ("signame", "hold_s"),
    [("SIGINT", 8.0), ("SIGINT", _HOLD_S), ("SIGTERM", 8.0), ("SIGHUP", 8.0)],
    ids=["held-8s", "held-to-timeout", "sigterm-held-8s", "sighup-held-8s"],
)
def test_a_stopped_run_keeps_a_result_traceroot_saved_but_had_not_acknowledged(
    tmp_path, signame, hold_s
):
    # SIGTERM and SIGHUP stop a run exactly as Ctrl+C does.
    with _FakeTraceRoot(held="slow", hold_s=hold_s) as host:
        status, events, log, _, _ = _stopped_runner(
            tmp_path,
            host,
            _EVAL_SRC,
            lambda events: host.held_saved.is_set() and len(_completed(events)) == 3,
            signum=getattr(signal, signame),
        )

    assert status is not None, f"still running {_CLI_GRACE_S}s after {signame}\n{log}"
    assert status == 130, log

    assert events[-1] == {"type": "suite_completed", "evaluations": 1, "cancelled": True}
    done = next(e for e in events if e["type"] == "evaluation_completed")
    assert done["status"] == "incomplete"
    assert done["counts"]["cases"] == 4
    assert _completed(events).count("slow") == 1

    run_doc, case_ids = _saved(events)
    assert run_doc["status"] == "incomplete"
    assert run_doc["is_final"] is False
    assert sorted(c["case_id"] for c in run_doc["cases"]) == ["a", "b", "c", "slow"]
    assert case_ids == ["a", "b", "c", "slow"]
    assert run_doc["upload"]["unconfirmed_result_count"] == 1
    assert run_doc["upload"]["failed_result_count"] == 0
    assert run_doc["upload"]["close_confirmed"] is True
    # TraceRoot holds the same four, and the run was closed incomplete.
    assert sorted(host.results) == case_ids
    assert host.completed_as == "incomplete"


@pytest.mark.skipif(sys.platform == "win32", reason="process groups and SIGINT are POSIX")
@pytest.mark.parametrize("held", [None, "slow"], ids=["nothing-uploading", "after-a-held-result"])
def test_ctrl_c_saves_the_run_when_traceroot_never_answers_closing_it(tmp_path, held):
    with _FakeTraceRoot(held=held, hold_s=_NEVER_S, silent_close=True) as host:
        if held is None:
            src, expected = _STALLED_EVAL_SRC, ["a", "b", "c"]

            def ready(events):
                return len(_completed(events)) == 3 and _started(events, "stalled")

        else:
            # Nothing else is running, so the run sees its cancellation only once the held
            # result's drain ends; the close still gets only what is left of the budget.
            src, expected = _EVAL_SRC, ["a", "b", "c", "slow"]

            def ready(events):
                return host.held_saved.is_set() and len(_completed(events)) == 3

        status, events, log, sent_at, exited_after = _stopped_runner(tmp_path, host, src, ready)

    assert status is not None, f"the runner was still running {_CLI_GRACE_S}s after SIGINT\n{log}"
    assert status == 130, log
    # Saved once the budget ran out, not before and not after, and exited right after that.
    written_after = _written_at(events) - sent_at
    assert _CANCEL_SAVE_S - 1 <= written_after < _CANCEL_SAVE_S + 0.5, f"{written_after:.1f}s"
    assert exited_after < _CANCEL_SAVE_S + 1.5, f"exited {exited_after:.1f}s after SIGINT\n{log}"

    assert events[-1] == {"type": "suite_completed", "evaluations": 1, "cancelled": True}
    run_doc, case_ids = _saved(events)
    assert run_doc["status"] == "incomplete"
    assert case_ids == expected
    assert run_doc["upload"]["close_confirmed"] is False
    assert run_doc["upload"]["unconfirmed_result_count"] == (0 if held is None else 1)
    # The close was sent, as incomplete, once: no retry fits in what is left of the budget.
    assert host.completed_as == "incomplete"
    assert host.close_requests == 1
    if held is None:
        # No thread outlived the run, so the process exited the ordinary way.
        assert (tmp_path / "atexit-ran").exists()


@pytest.mark.skipif(sys.platform == "win32", reason="process groups and these signals are POSIX")
@pytest.mark.parametrize("held", [None, "slow"], ids=["while-it-closes", "while-a-reply-is-held"])
def test_a_second_signal_saves_the_run_when_traceroot_never_answers_closing_it(tmp_path, held):
    # Ctrl+C, then 1 s later the SIGTERM traceroot-cli sends on a second Ctrl+C, while TraceRoot
    # never answers closing the run. The CLI kills the runner 2 s after the second signal, so the
    # second means "save now": the close gets _SAVE_NOW_CLOSE_S from it, whether the run was
    # already closing or still waiting for the reply to a held result.
    with _FakeTraceRoot(held=held, hold_s=_NEVER_S, silent_close=True) as host:
        if held is None:
            src = _STALLED_EVAL_SRC

            def ready(events):
                return len(_completed(events)) == 3 and _started(events, "stalled")

        else:
            src = _EVAL_SRC

            def ready(events):
                return host.held_saved.is_set() and len(_completed(events)) == 3

        status, events, log, sent_at, _ = _stopped_runner(
            tmp_path, host, src, ready, again_after=1.0
        )

    assert status is not None, f"still running {_CLI_KILL_S}s after the second signal\n{log}"
    assert status == 130, log
    written_after = _written_at(events) - sent_at
    limits = (_SAVE_NOW_CLOSE_S - 0.25, _SAVE_NOW_CLOSE_S + 0.5)
    assert limits[0] <= written_after < limits[1], f"{written_after:.1f}s after the second"

    assert events[-1] == {"type": "suite_completed", "evaluations": 1, "cancelled": True}
    run_doc, case_ids = _saved(events)
    assert run_doc["status"] == "incomplete"
    # The finished cases are saved. What happens to the held result's case is the subject of the
    # held-reply tests.
    assert {"a", "b", "c"} <= set(case_ids)
    assert run_doc["upload"]["close_confirmed"] is False
    # The close was sent, as incomplete, once.
    assert host.completed_as == "incomplete"
    assert host.close_requests == 1


@pytest.mark.skipif(sys.platform == "win32", reason="process groups and these signals are POSIX")
@pytest.mark.parametrize("again", ["SIGTERM", "SIGINT"])
def test_a_signal_during_a_cancelled_runs_span_flush_ends_it_without_a_traceback(tmp_path, again):
    # The cancelled run is saved, and its span flush then waits on a TraceRoot that never answers,
    # until a second signal: traceroot-cli's SIGTERM, or the terminal's SIGINT on a second Ctrl+C.
    with _FakeTraceRoot(silent_traces=True) as host:
        status, events, log, sent_at, exited_after = _stopped_runner(
            tmp_path,
            host,
            _STALLED_EVAL_SRC,
            lambda events: len(_completed(events)) == 3 and _started(events, "stalled"),
            again_after=1.0,
            again_signum=getattr(signal, again),
        )
        flush_at = host.traces_at

    assert flush_at is not None and flush_at < sent_at, "the flush hadn't started"
    assert status == 130, log
    assert exited_after < _CLI_KILL_S, f"exited {exited_after:.1f}s after {again}\n{log}"
    assert "Traceback" not in log, log
    assert "span flush stopped" in log, log

    run_doc, case_ids = _saved(events)
    assert run_doc["status"] == "incomplete"
    assert case_ids == ["a", "b", "c"]


@pytest.mark.skipif(sys.platform == "win32", reason="process groups and these signals are POSIX")
def test_ctrl_c_ends_a_span_flush_traceroot_never_answers_within_the_grace(tmp_path):
    # The cancelled run is saved, and its span flush then waits on a TraceRoot that never answers.
    # No second signal comes: the runner gives the flush up and exits 130 on its own, without the
    # CLI having to stop it.
    with _FakeTraceRoot(silent_traces=True) as host:
        status, events, log, sent_at, exited_after = _stopped_runner(
            tmp_path,
            host,
            _STALLED_EVAL_SRC,
            lambda events: len(_completed(events)) == 3 and _started(events, "stalled"),
        )
        flush_at = host.traces_at

    assert status is not None, f"the runner was still running {_CLI_GRACE_S}s after SIGINT\n{log}"
    assert status == 130, log
    assert flush_at is not None, "the flush never reached TraceRoot"
    written_after = _written_at(events) - sent_at
    flush_limit = runner._CANCELLED_FLUSH_S + runner._CANCELLED_EXIT_GRACE_S + 0.5
    assert exited_after < written_after + flush_limit, f"exited {exited_after:.1f}s after SIGINT"
    assert "Traceback" not in log, log
    assert "span flush stopped" in log, log

    run_doc, case_ids = _saved(events)
    assert run_doc["status"] == "incomplete"
    assert case_ids == ["a", "b", "c"]


@pytest.mark.skipif(sys.platform == "win32", reason="process groups and these signals are POSIX")
@pytest.mark.parametrize("signame", ["SIGINT", "SIGTERM", "SIGHUP"])
def test_a_signal_while_the_run_closes_keeps_its_status_within_the_budget(tmp_path, signame):
    # Every case finished and the run was closing as usual when the signal came. TraceRoot never
    # answers the close. SIGTERM and SIGHUP stop the run exactly as Ctrl+C does.
    with _FakeTraceRoot(silent_close=True) as host:
        status, events, log, sent_at, exited_after = _stopped_runner(
            tmp_path,
            host,
            _EVAL_SRC,
            lambda events: host.close_requests == 1,
            signum=getattr(signal, signame),
        )

    assert status is not None, f"still running {_CLI_GRACE_S}s after {signame}\n{log}"
    assert status == 130, log
    # The close got the budget from the signal, as a cancelled run's close does.
    written_after = _written_at(events) - sent_at
    assert _CANCEL_SAVE_S - 1 <= written_after < _CANCEL_SAVE_S + 0.5, f"{written_after:.1f}s"
    assert exited_after < _CANCEL_SAVE_S + 1.5, f"exited {exited_after:.1f}s after {signame}\n{log}"

    assert events[-1] == {"type": "suite_completed", "evaluations": 1, "cancelled": True}
    run_doc, case_ids = _saved(events)
    # The status the close sent, once, before the signal.
    assert host.completed_as == "completed"
    assert host.close_requests == 1
    assert run_doc["status"] == "completed"
    assert run_doc["is_final"] is True
    assert case_ids == ["a", "b", "c", "slow"]
    assert run_doc["upload"]["close_confirmed"] is False


@pytest.mark.skipif(sys.platform == "win32", reason="process groups and SIGINT are POSIX")
def test_ctrl_c_while_the_first_evaluation_closes_stops_the_second(tmp_path):
    # Two evaluations in one file. Ctrl+C comes while the first, every case run, is closing.
    with _FakeTraceRoot(silent_close=True) as host:
        status, events, log, sent_at, _ = _stopped_runner(
            tmp_path, host, _TWO_EVALS_SRC, lambda events: host.close_requests == 1
        )

    assert status is not None, f"the runner was still running {_CLI_GRACE_S}s after SIGINT\n{log}"
    assert status == 130, log
    written_after = _written_at(events) - sent_at
    assert _CANCEL_SAVE_S - 1 <= written_after < _CANCEL_SAVE_S + 0.5, f"{written_after:.1f}s"

    # The first is saved as it finished; the second never starts, and the suite is cancelled.
    assert [e["name"] for e in events if e["type"] == "evaluation_started"] == ["first"]
    assert [(e["name"], e["status"]) for e in events if e["type"] == "evaluation_completed"] == [
        ("first", "completed")
    ]
    assert events[-1] == {"type": "suite_completed", "evaluations": 1, "cancelled": True}
    run_doc, case_ids = _saved(events)
    assert run_doc["status"] == "completed"
    assert case_ids == ["a", "b"]
    assert run_doc["upload"]["close_confirmed"] is False
    assert host.close_requests == 1


@pytest.mark.skipif(sys.platform == "win32", reason="process groups and SIGINT are POSIX")
def test_ctrl_c_while_the_run_registers_counts_the_budget_from_the_signal(tmp_path):
    # TraceRoot takes 2 s to register the run and never answers closing it; Ctrl+C lands 100 ms
    # into the registration.
    with _FakeTraceRoot(silent_close=True, register_s=2.0) as host:
        status, events, log, sent_at, exited_after = _stopped_runner(
            tmp_path,
            host,
            _STALLED_EVAL_SRC,
            lambda events: (
                host.registered_at is not None and time.monotonic() - host.registered_at >= 0.1
            ),
        )

    assert status is not None, f"the runner was still running {_CLI_GRACE_S}s after SIGINT\n{log}"
    assert status == 130, log
    # The registration finished; the close got only what was left of the budget.
    written_after = _written_at(events) - sent_at
    assert _CANCEL_SAVE_S - 1 <= written_after < _CANCEL_SAVE_S + 0.5, f"{written_after:.1f}s"
    assert exited_after < _CANCEL_SAVE_S + 1.5, f"exited {exited_after:.1f}s after SIGINT\n{log}"

    run_doc, case_ids = _saved(events)
    assert run_doc["status"] == "incomplete"
    assert case_ids == []
    # Saved under the run TraceRoot registered, which was closed as incomplete.
    assert run_doc["run_id"] == "run_1"
    assert run_doc["upload"]["close_confirmed"] is False
    assert host.completed_as == "incomplete"
    assert host.close_requests == 1


@pytest.mark.skipif(sys.platform == "win32", reason="process groups and SIGINT are POSIX")
def test_ctrl_c_exits_although_a_task_thread_cannot_be_stopped(tmp_path):
    with _FakeTraceRoot(silent_close=True) as host:
        status, events, log, sent_at, exited_after = _stopped_runner(
            tmp_path,
            host,
            _STUCK_EVAL_SRC,
            lambda events: len(_completed(events)) == 3 and _started(events, "stuck"),
        )

    assert status is not None, f"the runner was still running {_CLI_GRACE_S}s after SIGINT\n{log}"
    assert status == 130, log
    written_after = _written_at(events) - sent_at
    assert _CANCEL_SAVE_S - 1 <= written_after < _CANCEL_SAVE_S + 0.5, f"{written_after:.1f}s"
    # Ended without waiting for the blocked thread, well inside the CLI's grace.
    assert exited_after < _CLI_GRACE_S - 0.5, f"exited {exited_after:.1f}s after SIGINT\n{log}"
    # ... which skips the process's atexit handlers: the run was saved and its spans flushed.
    assert not (tmp_path / "atexit-ran").exists()
    # What the task printed was still written out.
    assert "stuck-task-output" in log

    assert events[-1] == {"type": "suite_completed", "evaluations": 1, "cancelled": True}
    run_doc, case_ids = _saved(events)
    assert run_doc["status"] == "incomplete"
    assert case_ids == ["a", "b", "c"]
    assert run_doc["upload"]["close_confirmed"] is False


@pytest.mark.skipif(sys.platform == "win32", reason="process groups and SIGINT are POSIX")
def test_ctrl_c_exits_although_stdout_is_a_full_pipe_nobody_reads(tmp_path):
    # The stuck case's thread is blocked writing to stdout, which nobody reads, so flushing stdout
    # would block as well. The runner must still end once the exit grace runs out.
    with _FakeTraceRoot() as host:
        status, events, log, _, exited_after = _stopped_runner(
            tmp_path,
            host,
            _STUCK_WRITING_EVAL_SRC,
            lambda events: len(_completed(events)) == 3 and _started(events, "stuck"),
            unread_stdout=True,
        )

    assert status is not None, f"the runner was still running {_CLI_GRACE_S}s after SIGINT\n{log}"
    assert status == 130, log
    limit = runner._CANCELLED_EXIT_GRACE_S + 2
    assert exited_after < limit, f"exited {exited_after:.1f}s after SIGINT\n{log}"

    # The run file and the events were written before the grace began.
    assert events[-1] == {"type": "suite_completed", "evaluations": 1, "cancelled": True}
    run_doc, case_ids = _saved(events)
    assert run_doc["status"] == "incomplete"
    assert case_ids == ["a", "b", "c"]
    assert host.completed_as == "incomplete"
