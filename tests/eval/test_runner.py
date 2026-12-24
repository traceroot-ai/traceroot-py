"""The traceroot.eval.runner module (discovery, events, artifacts, local-only)."""

import dataclasses
import itertools
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import traceroot
from traceroot.eval import evaluate
from traceroot.eval.runner import Emitter, discover, run_suite, write_artifacts
from traceroot.utils import serialize_value

# ---------------------------------------------------------------------------
# Eval fixtures written to disk (real modules the runner imports)
# ---------------------------------------------------------------------------
SUCCESS_EVAL = """
from traceroot import Dataset, Evaluation
from traceroot.eval import FakeTransport

def route(x):
    return {"r": "billing" if "charge" in x["m"] else "general"}

def acc(ctx):
    return 1.0 if ctx.output == ctx.expected else 0.0

ds = Dataset("tickets")
ds.add(input={"m": "charge"}, id="a", expected={"r": "billing"})
ds.add(input={"m": "hello"}, id="b", expected={"r": "general"})

# Cloud-only: a run reports through a transport. In this test the eval file configures a
# non-network FakeTransport (a real eval would report to the platform with credentials).
billing_eval = Evaluation(
    name="billing-routing", dataset=ds, task=route, scorers=[acc], report_to=FakeTransport()
)
"""

MIXED_EVAL = """
from traceroot import Dataset, Evaluation, Score

def task(x):
    if x == "boom":
        raise ValueError("kaboom")
    return x

def good(ctx):
    return 1.0

def bad(ctx):
    raise RuntimeError("scorer down")

ds = Dataset("d")
ds.add(input="ok", id="ok", expected="ok")
ds.add(input="boom", id="err", expected="boom")

mixed_eval = Evaluation(name="mixed", dataset=ds, task=task, scorers=[good, bad])
"""

ODD_METADATA_EVAL = """
from traceroot.eval import Dataset, Evaluation

class Unprintable(Exception):
    def __str__(self):
        raise ValueError("no text")

class Refuses:
    def __init__(self, error):
        self.error = error

    def __getattribute__(self, name):
        raise object.__getattribute__(self, "error")

def nested(levels):
    value = 1
    for _ in range(levels):
        value = {{"n": value}}
    return value

ds = Dataset("d")
ds.add("a", id="a")
odd_metadata_eval = Evaluation(
    name="odd-metadata",
    dataset=ds,
    task=str,
    scorers=[lambda ctx: 1.0],
    metadata={{"suite": "nightly", {key}: {value}, "tags": {{"b", "a"}}}},
)
"""

INSTRUMENTED_EVAL = """
import traceroot
# The evaluated app already configured traceroot instrumentation:
traceroot.initialize(api_key="tr-fake-key", host_url="http://127.0.0.1:9")

from traceroot import Dataset, Evaluation

def echo(x):
    return x

def acc(ctx):
    return 1.0

ds = Dataset("d")
ds.add(input=1, id="a", expected=1)

inst_eval = Evaluation(name="instrumented", dataset=ds, task=echo, scorers=[acc])
"""


CANCEL_EVAL = """
from traceroot import Dataset, Evaluation

_n = {"i": 0}

async def task(x):
    _n["i"] += 1
    if _n["i"] == 2:      # simulate a SIGINT arriving after the first case finished
        raise KeyboardInterrupt()
    return x

def acc(ctx):
    return 1.0

ds = Dataset("d")
ds.add(input=1, id="c0", expected=1)
ds.add(input=2, id="c1", expected=2)
ds.add(input=3, id="c2", expected=3)

cancel_eval = Evaluation(name="cancel", dataset=ds, task=task, scorers=[acc])
"""


# TraceRoot registers the run as platform-run-1. With FAIL it then rejects closing the run, after
# every case ran and every result was saved; with REJECT_REGISTRATION it never registers it.
CLOSE_EVAL = """
from traceroot import Dataset, Evaluation
from traceroot.eval import FakeTransport

FAIL = {fail}
REJECT_REGISTRATION = {reject_registration}

class TraceRoot(FakeTransport):
    def create_run(self, *args, **kwargs):
        if REJECT_REGISTRATION:
            raise RuntimeError("POST /evaluation-runs returned 503")
        self.run_id = "platform-run-1"
        return super().create_run(*args, **kwargs)

    def finish_run(self, run, status=None, emitted_metrics=None):
        if FAIL:
            raise RuntimeError("POST /complete returned 503")
        return super().finish_run(run, status, emitted_metrics)

def task(x):
    if x == "boom":
        raise ValueError("kaboom")
    return x.upper()

def exact(ctx):
    return ctx.output == ctx.expected

def picky(ctx):
    if ctx.input == "beta":
        raise RuntimeError("scorer down")
    return 1.0

{data}

close_eval = Evaluation(
    name="close",
    dataset=data,
    task=task,
    scorers=[{scorers}],
    select={select},
    report_to=TraceRoot(),
)
"""

# A Dataset of four, of which `select` runs three.
SELECTED_DATASET = """
data = Dataset("close")
for word in ("alpha", "beta", "gamma", "delta"):
    data.add(input=word, id=word, expected=word.upper())
"""
SELECT_THREE = 'lambda c: c.input != "delta"'

INLINE_DATA = """
data = [
    {"input": "alpha", "id": "alpha", "expected": "ALPHA"},
    {"input": "beta", "id": "beta", "expected": "BETA"},
]
"""

ERRORS_DATASET = """
data = Dataset("close")
for word in ("alpha", "beta", "boom"):
    data.add(input=word, id=word, expected=word.upper())
"""

# Scorers whose metrics are named in every way the run file must record faithfully.
OWNERSHIP_EVAL = """
from traceroot import Dataset, Evaluation, Score
from traceroot.eval import scorer

@scorer(version="1")
def exact_match(input, output, expected=None):
    return output == expected                       # emits its own name

@scorer(version="1", threshold=0.5)
def grade(input, output):
    return Score(name="quality", value=0.9)        # a metric under another name

@scorer(version="1", threshold=0.5)
def multi(input, output):
    return {"ok": True, "conf": 0.7}               # a metric map

@scorer(version="1")
def silent(input, output):
    return None                                    # ran, emitted nothing

@scorer(version="1", threshold=0.9)
def strict(input, output):
    return Score(name="lenient", value=0.5)        # named after ANOTHER declared scorer

@scorer(version="1", threshold=0.1)
def lenient(input, output):
    return Score(name="lenient_extra", value=0.5)

ds = Dataset("owners")
for word in ("alpha", "beta"):
    ds.add(input=word, id=word, expected=word.upper())

owners = Evaluation(
    name="owners",
    dataset=ds,
    task=lambda x: x.upper(),
    scorers=[exact_match, grade, multi, silent, strict, lenient],
    metadata={"model": "m-1", "prompt": "v3"},
)
"""

# Every task raises, so no scorer runs on any case.
NO_SCORER_RAN_EVAL = """
from traceroot import Dataset, Evaluation
from traceroot.eval import scorer

def task(x):
    raise ValueError("task down")

@scorer(version="1")
def exact_match(input, output, expected=None):
    return output == expected

ds = Dataset("none")
ds.add(input="alpha", id="alpha", expected="ALPHA")
none_ran = Evaluation(name="none-ran", dataset=ds, task=task, scorers=[exact_match])
"""


@pytest.fixture(autouse=True)
def _isolate():
    yield
    os.environ.pop("TRACEROOT_ENABLED", None)
    try:
        traceroot.shutdown()
    except Exception:
        pass
    traceroot._client = None


def _write_eval(tmp_path, name, body):
    d = tmp_path / "evals"
    d.mkdir(exist_ok=True)
    (d / name).write_text(body)
    return d


def _collect(paths, options):
    events = []
    run_suite(
        [str(p) for p in paths], options, Emitter(lambda line: events.append(json.loads(line)))
    )
    return events


# ---------------------------------------------------------------------------
class TestDiscovery:
    def test_finds_module_level_evaluations(self, tmp_path):
        d = _write_eval(tmp_path, "billing_eval.py", SUCCESS_EVAL)
        found = discover([str(d)])
        assert [e.name for _, e in found] == ["billing-routing"]

    def test_list_mode_emits_definitions_without_running(self, tmp_path):
        d = _write_eval(tmp_path, "billing_eval.py", SUCCESS_EVAL)
        events = _collect([d], {"mode": "list", "reporting": True})
        types = [e["type"] for e in events]
        assert types == ["hello", "definitions"]
        assert events[1]["evaluations"][0]["name"] == "billing-routing"

    def test_no_definitions_still_terminates(self, tmp_path):
        d = tmp_path / "evals"
        d.mkdir()
        (d / "empty.py").write_text("x = 1\n")
        events = _collect([d], {"reporting": True})
        assert events[0]["type"] == "hello"
        assert events[-1] == {"type": "suite_completed", "evaluations": 0, "cancelled": False}


class TestHandshakeEvent:
    def test_hello_is_first(self, tmp_path):
        d = _write_eval(tmp_path, "billing_eval.py", SUCCESS_EVAL)
        events = _collect([d], {"reporting": True})
        hello = events[0]
        assert hello["type"] == "hello"
        assert hello["eval_api_version"] == 1
        assert hello["capabilities"]["cancellation"] is True
        assert hello["sdk_version"]


class TestSuccessStream:
    def test_full_event_sequence(self, tmp_path):
        d = _write_eval(tmp_path, "billing_eval.py", SUCCESS_EVAL)
        events = _collect([d], {"reporting": True, "no_artifact": True})
        types = [e["type"] for e in events]
        assert types[0] == "hello"
        assert "evaluation_started" in types
        assert types.count("case_started") == 2
        assert types.count("case_completed") == 2
        assert types.count("evaluation_completed") == 1
        assert types[-1] == "suite_completed"
        done = next(e for e in events if e["type"] == "evaluation_completed")
        assert done["status"] == "completed"
        # Both cases ran cleanly with no error -> not_scored at the case level (per-score
        # verdicts live on each score); no headline passed/failed count.
        assert done["counts"]["not_scored"] == 2
        assert done["counts"]["errored"] == 0


class TestIndependentErrorFields:
    def test_task_failure_and_scorer_failure_are_independent(self, tmp_path):
        d = _write_eval(tmp_path, "mixed_eval.py", MIXED_EVAL)
        events = _collect([d], {"reporting": True, "no_artifact": True})
        cases = {e["case_id"]: e for e in events if e["type"] == "case_completed"}

        # Task failure: task_error set, scores empty (scorers skipped), status errored.
        err = cases["err"]
        assert err["status"] == "errored"
        assert "kaboom" in err["task_error"]
        assert err["scores"] == []

        # Partial scorer failure: successful score PRESERVED alongside the scorer error.
        ok = cases["ok"]
        assert ok["task_error"] is None
        assert [s["scorer_name"] for s in ok["scores"]] == ["good"]  # survived
        assert [se["scorer_name"] for se in ok["scorer_errors"]] == ["bad"]
        assert ok["scores"][0]["value"] == 1.0  # a scorer error never erased this

    def test_completed_with_errors_status(self, tmp_path):
        d = _write_eval(tmp_path, "mixed_eval.py", MIXED_EVAL)
        events = _collect([d], {"reporting": True, "no_artifact": True})
        done = next(e for e in events if e["type"] == "evaluation_completed")
        assert done["status"] == "completed_with_errors"
        assert done["counts"]["task_errors"] == 1
        assert done["counts"]["scorer_errors"] == 1

    def test_completed_counts_keys_are_the_cross_sdk_protocol(self, tmp_path):
        """The counts block is the JSONL protocol traceroot-cli parses; both SDKs emit these
        exact keys (no `scored`/`passed`/`failed` — the SDK derives no case-level verdict)."""
        d = _write_eval(tmp_path, "billing_eval.py", SUCCESS_EVAL)
        events = _collect([d], {"reporting": True, "no_artifact": True})
        done = next(e for e in events if e["type"] == "evaluation_completed")
        assert list(done["counts"]) == [
            "cases",
            "errored",
            "task_errors",
            "scorer_errors",
            "not_scored",
        ]


class TestArtifacts:
    def test_two_file_artifact(self, tmp_path):
        d = _write_eval(tmp_path, "billing_eval.py", SUCCESS_EVAL)
        out = tmp_path / "runs"
        events = _collect([d], {"reporting": True, "out_dir": str(out)})
        done = next(e for e in events if e["type"] == "evaluation_completed")
        run_path = done["artifact"]["run"]
        cases_path = done["artifact"]["cases"]
        assert run_path.endswith(".json") and cases_path.endswith(".cases.jsonl")

        run_doc = json.loads(Path(run_path).read_text())
        assert next(iter(run_doc)) == "schema_version"
        assert run_doc["counts"]["cases"] == 2
        # run.json holds per-case METADATA, not full input payloads
        assert "input" not in run_doc["cases"][0]

        case_lines = [json.loads(x) for x in Path(cases_path).read_text().splitlines()]
        assert len(case_lines) == 2
        assert "input" in case_lines[0]  # full payloads live here
        assert case_lines[0]["schema_version"] == "1"


class TestLocalOnlyNoNetwork:
    def test_instrumented_app_sends_nothing_to_traceroot(self, tmp_path, monkeypatch):
        # Spy on the reporting/dataset HTTP seam - it must never be called.
        calls = []
        monkeypatch.setattr(
            "traceroot.eval.platform._http_json",
            lambda *a, **k: calls.append(a) or {},
        )
        d = _write_eval(tmp_path, "inst_eval.py", INSTRUMENTED_EVAL)

        events = _collect([d], {})  # reporting OFF (default) -> local-only enforced

        # 1. No reporting/dataset-sync HTTP happened.
        assert calls == []
        # 2. Span export is disabled: the app's initialize() produced a DISABLED client,
        #    so no telemetry is exported to traceroot (trace_id is None).
        client = traceroot.get_client()
        assert client is not None and client.enabled is False
        case = next(e for e in events if e["type"] == "case_completed")
        assert case["trace_id"] is None
        # 3. The run still executed (not a silent no-op).
        done = next(e for e in events if e["type"] == "evaluation_completed")
        assert done["counts"]["cases"] == 1


class TestInterrupt:
    def test_partial_run_is_finalized_and_persisted(self, tmp_path):
        # A task that raises KeyboardInterrupt mid-suite = a real SIGINT arriving
        # while a later case runs. max_concurrency=1 makes ordering deterministic.
        d = _write_eval(tmp_path, "cancel_eval.py", CANCEL_EVAL)
        out = tmp_path / "runs"
        events = []
        cancelled = run_suite(
            [str(d)],
            {"reporting": True, "out_dir": str(out), "max_concurrency": 1},
            Emitter(lambda line: events.append(json.loads(line))),
        )

        # The suite reports cancellation (drives the 130 exit).
        assert cancelled is True
        suite = events[-1]
        assert suite == {"type": "suite_completed", "evaluations": 1, "cancelled": True}

        # The interrupted evaluation still emits a terminal event, marked incomplete.
        done = next(e for e in events if e["type"] == "evaluation_completed")
        assert done["status"] == "incomplete"

        # Cases that finished BEFORE the interrupt are preserved (partial, not empty).
        completed_ids = [e["case_id"] for e in events if e["type"] == "case_completed"]
        assert completed_ids == ["c0"]  # c0 finished; c1 raised; c2 never ran
        assert done["counts"]["cases"] == 1

        # Partial artifacts are written to disk (both files), flagged non-final.
        run_doc = json.loads(Path(done["artifact"]["run"]).read_text())
        assert run_doc["is_final"] is False
        assert run_doc["status"] == "incomplete"
        assert run_doc["counts"]["cases"] == 1
        case_lines = Path(done["artifact"]["cases"]).read_text().splitlines()
        assert len(case_lines) == 1
        assert json.loads(case_lines[0])["case_id"] == "c0"

    def test_main_exits_130_on_cancel(self, tmp_path, monkeypatch):
        d = _write_eval(tmp_path, "cancel_eval.py", CANCEL_EVAL)
        event_file = tmp_path / "events.ndjson"
        out = tmp_path / "runs"
        monkeypatch.setenv("TRACEROOT_EVAL_EVENT_FILE", str(event_file))
        monkeypatch.setenv(
            "TRACEROOT_EVAL_OPTIONS",
            json.dumps({"out_dir": str(out), "max_concurrency": 1}),
        )
        from traceroot.eval import runner

        code = runner.main([str(d)])
        assert code == 130  # SIGINT exit convention, chosen by the runner contract

        events = [json.loads(x) for x in event_file.read_text().splitlines()]
        done = next(e for e in events if e["type"] == "evaluation_completed")
        assert done["status"] == "incomplete"


def _run_close_eval(
    tmp_path,
    monkeypatch,
    label,
    *,
    fail,
    data=SELECTED_DATASET,
    select="None",
    scorers="exact",
    reject_registration=False,
    options=None,
):
    """Run CLOSE_EVAL through the runner's entry point, as traceroot-cli does with --upload, with
    ``options`` or reporting into the run directory. Returns (exit code, events, run directory)."""
    evals = tmp_path / label / "evals"
    evals.mkdir(parents=True)
    (evals / "close_eval.py").write_text(
        CLOSE_EVAL.format(
            fail=fail,
            reject_registration=reject_registration,
            data=data,
            select=select,
            scorers=scorers,
        )
    )
    out = tmp_path / label / "runs"
    event_file = tmp_path / label / "events.ndjson"
    monkeypatch.setenv("TRACEROOT_EVAL_EVENT_FILE", str(event_file))
    if options is None:
        options = {"reporting": True, "out_dir": str(out)}
    monkeypatch.setenv("TRACEROOT_EVAL_OPTIONS", json.dumps(options))
    from traceroot.eval import runner

    code = runner.main([str(evals)])
    events = [json.loads(x) for x in event_file.read_text().splitlines()]
    return code, events, out


def _saved_run(events):
    """The run file and the case lines the evaluation_completed event points at."""
    done = next(e for e in events if e["type"] == "evaluation_completed")
    run_doc = json.loads(Path(done["artifact"]["run"]).read_text())
    lines = Path(done["artifact"]["cases"]).read_text().splitlines()
    return run_doc, [json.loads(x) for x in lines]


# The message a run whose close failed is reported with.
_CLOSE_FAILED = (
    "EvalCompletionError: the evaluation ran but the run could not be finalized on the platform: "
    "RuntimeError: POST /complete returned 503. The run stays 'running' until a retry completes it."
)

# What differs between any two runs of the same cases: their own ids, time and paths, and how the
# upload went. Per case, the trace and the timing.
_PER_RUN = {"local_run_id", "created_at", "artifact", "upload", "cases"}
_PER_CASE = {"trace_id", "duration_ms"}


def _run_content(run_doc):
    return {k: v for k, v in run_doc.items() if k not in _PER_RUN}


def _case_content(case):
    return {k: v for k, v in case.items() if k not in _PER_CASE}


class TestAFinishedRunWhoseCloseFails:
    """Every case ran and every result was saved, and only closing the run on TraceRoot failed.
    The run is saved as the finished run it is, recording that TraceRoot didn't confirm closing
    it, and the failure is still reported."""

    @pytest.mark.parametrize(
        ("data", "select", "case_ids"),
        [
            (SELECTED_DATASET, SELECT_THREE, ["alpha", "beta", "gamma"]),
            (INLINE_DATA, "None", ["alpha", "beta"]),
        ],
        ids=["dataset-with-select", "inline-data"],
    )
    def test_it_is_saved_as_the_run_it_is(self, tmp_path, monkeypatch, data, select, case_ids):
        _, closed_events, _ = _run_close_eval(
            tmp_path, monkeypatch, "closed", fail=False, data=data, select=select
        )
        _, events, out = _run_close_eval(
            tmp_path, monkeypatch, "failing", fail=True, data=data, select=select
        )

        run_doc, cases = _saved_run(events)
        assert (out / f"{run_doc['local_run_id']}.json").is_file()
        assert (out / f"{run_doc['local_run_id']}.cases.jsonl").is_file()
        assert [c["case_id"] for c in cases] == case_ids
        assert all(c["output"] == c["expected"] for c in cases)
        assert run_doc["status"] == "completed"
        assert run_doc["is_final"] is True
        assert run_doc["run_id"] == "platform-run-1"  # the id TraceRoot registered it under
        assert run_doc["dataset"]["case_count"] == len(case_ids)
        assert run_doc["dataset"]["revision"] != "rev_partial"
        assert run_doc["upload"] == {
            "status": "uploaded",
            "dashboard_url": None,
            "failed_result_count": 0,
            "unconfirmed_result_count": 0,
            "close_confirmed": False,
        }

        # Payloads, scores, counts and the dataset block are those of the run TraceRoot closed.
        closed_doc, closed_cases = _saved_run(closed_events)
        assert closed_doc["upload"]["close_confirmed"] is True
        assert _run_content(run_doc) == _run_content(closed_doc)
        # That includes the ownership and the SDK, recorded as for any run.
        assert run_doc["emitted_metrics"] == {"exact": ["exact"]}
        assert run_doc["sdk_language"] == "python"
        assert run_doc["sdk_version"] == events[0]["sdk_version"]  # the hello event's
        assert run_doc["dataset"] == closed_doc["dataset"]
        assert [_case_content(c) for c in run_doc["cases"]] == [
            _case_content(c) for c in closed_doc["cases"]
        ]
        assert [_case_content(c) for c in cases] == [_case_content(c) for c in closed_cases]

    def test_task_and_scorer_errors_keep_their_status_and_counts(self, tmp_path, monkeypatch):
        _, events, _ = _run_close_eval(
            tmp_path, monkeypatch, "failing", fail=True, data=ERRORS_DATASET, scorers="exact, picky"
        )
        run_doc, cases = _saved_run(events)
        assert run_doc["status"] == "completed_with_errors"
        assert run_doc["counts"]["cases"] == 3
        assert run_doc["counts"]["task_errors"] == 1
        assert run_doc["counts"]["scorer_errors"] == 1
        by_id = {c["case_id"]: c for c in cases}
        assert "kaboom" in by_id["boom"]["task_error"]
        assert [e["scorer_name"] for e in by_id["beta"]["scorer_errors"]] == ["picky"]
        assert run_doc["upload"]["close_confirmed"] is False

    def test_a_run_traceroot_never_registered_saves_nothing(self, tmp_path, monkeypatch):
        code, events, out = _run_close_eval(
            tmp_path, monkeypatch, "unregistered", fail=True, reject_registration=True
        )
        assert code == 0  # a harness failure is reported by its fatal event
        types = [e["type"] for e in events]
        assert "case_started" not in types
        assert "evaluation_completed" not in types
        fatal = events[-1]
        assert fatal["type"] == "fatal"
        assert fatal["kind"] == "harness_error"
        assert fatal["message"] == "RuntimeError: POST /evaluation-runs returned 503"
        assert "local_run_id" not in fatal
        assert not out.exists()

    def test_the_saved_run_is_reported_then_the_failure_names_it(self, tmp_path, monkeypatch):
        code, events, _ = _run_close_eval(
            tmp_path, monkeypatch, "failing", fail=True, select=SELECT_THREE
        )
        assert code == 0  # fatal -> exit 0; the event stream is authoritative
        types = [e["type"] for e in events]
        assert types[:2] == ["hello", "evaluation_started"]
        assert types.count("case_completed") == 3
        assert types[-2:] == ["evaluation_completed", "fatal"]
        assert "suite_completed" not in types  # a fatal still ends the suite

        done, fatal = events[-2], events[-1]
        run_doc, _ = _saved_run(events)
        assert done["local_run_id"] == run_doc["local_run_id"]
        assert done["run_id"] is None  # not uploaded: TraceRoot didn't confirm closing it
        assert run_doc["run_id"] == "platform-run-1"
        assert done["status"] == "completed"
        assert done["counts"] == run_doc["counts"]
        assert done["counts"]["cases"] == 3

        assert fatal["kind"] == "harness_error"
        assert fatal["message"] == _CLOSE_FAILED
        assert fatal["local_run_id"] == run_doc["local_run_id"]
        # The traceback is that failure's own: it ends with it, and shows no other.
        lines = fatal["traceback"].rstrip().splitlines()
        assert lines[-1] == f"traceroot.eval.transport.{_CLOSE_FAILED}"
        assert lines.count("Traceback (most recent call last):") == 1

    def test_without_artifacts_the_run_is_still_reported_then_named(self, tmp_path, monkeypatch):
        # no_artifact writes no files, as for any run: the run is reported all the same, and the
        # failure names it.
        monkeypatch.chdir(tmp_path)  # where the default run directory would be created
        code, events, _ = _run_close_eval(
            tmp_path,
            monkeypatch,
            "failing",
            fail=True,
            options={"reporting": True, "no_artifact": True},
        )
        assert code == 0
        assert [e["type"] for e in events][-2:] == ["evaluation_completed", "fatal"]
        done, fatal = events[-2], events[-1]
        assert done["artifact"] is None
        assert done["run_id"] is None
        assert done["status"] == "completed"
        assert done["local_run_id"].startswith("run_")
        assert fatal["kind"] == "harness_error"
        assert fatal["message"] == _CLOSE_FAILED
        assert fatal["local_run_id"] == done["local_run_id"]
        assert not (tmp_path / ".traceroot").exists()

    def test_a_run_file_that_cannot_be_written_is_the_failure_reported(self, tmp_path, monkeypatch):
        # Closing the run failed, and the run file can't be written either. As for any run whose
        # file can't be written, that failure is the one reported: no run was saved. It also says
        # the run was left unfinished on TraceRoot.
        blocker = tmp_path / "not-a-directory"
        blocker.write_text("")
        options = {"reporting": True, "out_dir": str(blocker / "runs")}
        code, events, _ = _run_close_eval(
            tmp_path, monkeypatch, "failing", fail=True, options=options
        )
        assert code == 0
        types = [e["type"] for e in events]
        assert "evaluation_completed" not in types
        assert types.count("fatal") == 1
        fatal = events[-1]
        assert fatal["type"] == "fatal"
        assert fatal["kind"] == "harness_error"
        write_failed, also, close_failed = fatal["message"].partition(
            "; the run also couldn't be finalized on TraceRoot: "
        )
        assert write_failed.startswith(("NotADirectoryError:", "FileExistsError:"))
        assert also
        assert "EvalCompletionError: " + close_failed == _CLOSE_FAILED
        assert "local_run_id" not in fatal
        # The traceback shows both: the write's failure, raised from the close's.
        lines = fatal["traceback"].rstrip().splitlines()
        assert lines[-1].startswith(("NotADirectoryError:", "FileExistsError:"))
        assert "The above exception was the direct cause of the following exception:" in lines
        assert any(line.endswith(_CLOSE_FAILED) for line in lines)

        # A run TraceRoot did close has only the write's failure to report.
        _, events, _ = _run_close_eval(tmp_path, monkeypatch, "closed", fail=False, options=options)
        assert events[-1]["type"] == "fatal"
        assert events[-1]["message"] == write_failed

    @pytest.mark.parametrize("chained", ["during handling", "direct cause"])
    def test_what_led_to_the_write_failure_stays_in_the_traceback(
        self, tmp_path, monkeypatch, chained
    ):
        from traceroot.eval import runner

        def refuse(path, text):
            if chained == "direct cause":
                raise OSError("the run file was not written") from OSError("the disk is full")
            try:
                raise OSError("the disk is full")
            finally:
                raise OSError("the run file was not written")

        monkeypatch.setattr(runner, "_atomic_write", refuse)
        _, events, _ = _run_close_eval(tmp_path, monkeypatch, "failing", fail=True)
        fatal = events[-1]
        assert fatal["message"].startswith("OSError: the run file was not written; the run also ")
        # The close's failure, what went wrong first, then the failure reported.
        lines = fatal["traceback"].rstrip().splitlines()
        errors = [line for line in lines if line.startswith(("OSError: ", "traceroot."))]
        assert errors == [
            f"traceroot.eval.transport.{_CLOSE_FAILED}",
            "OSError: the disk is full",
            "OSError: the run file was not written",
        ]
        assert lines[-1] == errors[-1]


def _run_capturing_result(tmp_path, monkeypatch, name, body):
    """Run one eval file through run_suite, keeping the EvalRunResult the engine returned.
    Returns (run file, result)."""
    from traceroot.eval.evaluation import Evaluation

    returned = []
    run = Evaluation.run
    monkeypatch.setattr(
        Evaluation, "run", lambda self, **kw: returned.append(run(self, **kw)) or returned[-1]
    )
    d = _write_eval(tmp_path, name, body)
    events = _collect([d], {"out_dir": str(tmp_path / "runs")})
    run_doc, _ = _saved_run(events)
    return run_doc, returned[0]


class TestRunFileOwnershipAndProvenance:
    """The run file records which scorer emitted which metric, exactly as the engine saw it, the
    SDK that wrote it, and the run's metadata, as a saved result does."""

    def test_ownership_is_recorded_as_the_engine_saw_it(self, tmp_path, monkeypatch):
        run_doc, _ = _run_capturing_result(tmp_path, monkeypatch, "owners.py", OWNERSHIP_EVAL)
        assert run_doc["emitted_metrics"] == {
            "exact_match": ["exact_match"],
            "grade": ["quality"],
            "multi": ["conf", "ok"],
            "silent": [],
            # Recorded as produced, not corrected by name: strict emitted "lenient".
            "strict": ["lenient"],
            "lenient": ["lenient_extra"],
        }

    def test_a_run_in_which_no_scorer_ran_records_null(self, tmp_path, monkeypatch):
        run_doc, _ = _run_capturing_result(tmp_path, monkeypatch, "none_ran.py", NO_SCORER_RAN_EVAL)
        assert "emitted_metrics" in run_doc
        assert run_doc["emitted_metrics"] is None
        assert [s["name"] for s in run_doc["scorer_specs"]] == ["exact_match"]

    def test_policy_ownership_and_metadata_equal_what_the_result_saves(self, tmp_path, monkeypatch):
        run_doc, result = _run_capturing_result(tmp_path, monkeypatch, "owners.py", OWNERSHIP_EVAL)
        saved_path = tmp_path / "saved.json"
        result.save(str(saved_path))
        saved = json.loads(saved_path.read_text())
        assert run_doc["scorer_specs"] == saved["scorer_specs"]
        assert run_doc["emitted_metrics"] == saved["emitted_metrics"]
        assert run_doc["metadata"] == saved["metadata"]
        assert run_doc["metadata"]["model"] == "m-1"
        assert run_doc["metadata"]["prompt"] == "v3"

    @pytest.mark.parametrize(
        ("value", "reason"),
        [
            ("Refuses(RuntimeError('refused'))", "RuntimeError: refused"),
            ("Refuses(Unprintable())", "Unprintable"),
            ("nested(600)", "RecursionError: maximum recursion depth exceeded"),
            ("'\\ud800'", "UnicodeEncodeError: 'utf-8' codec can't encode"),
            ("10**5000", "ValueError: Exceeds the limit (4300 digits)"),
        ],
        ids=["raises", "raises-unprintable", "deep-nesting", "lone-surrogate", "huge-int"],
    )
    def test_metadata_json_cannot_hold_costs_only_its_key(
        self, tmp_path, monkeypatch, value, reason
    ):
        body = ODD_METADATA_EVAL.format(key='"odd"', value=value)
        run_doc, _ = _run_capturing_result(tmp_path, monkeypatch, "odd.py", body)
        metadata = run_doc["metadata"]
        assert metadata["suite"] == "nightly"
        assert metadata["tags"] == ["a", "b"]
        assert metadata["odd"].keys() == {"unserializable", "reason"}
        assert metadata["odd"]["unserializable"] is True
        assert metadata["odd"]["reason"].startswith(reason)

    def test_a_metadata_key_json_cannot_hold_costs_only_itself(self, tmp_path, monkeypatch):
        body = ODD_METADATA_EVAL.format(key="'\\ud800'", value="1")
        run_doc, _ = _run_capturing_result(tmp_path, monkeypatch, "odd.py", body)
        metadata = run_doc["metadata"]
        assert metadata["suite"] == "nightly"
        assert metadata["tags"] == ["a", "b"]
        odd = [v for k, v in metadata.items() if k.startswith("<unserializable key ")]
        assert [v["unserializable"] for v in odd] == [True]

    def test_metadata_is_saved_however_deep_it_is(self, tmp_path):
        # A value that converts on its own sits deeper in the file. Around the limit, whichever
        # way each one goes, the file is written.
        def nested(levels):
            value = 1
            for _ in range(levels):
                value = {"n": value}
            return value

        def converts(levels):
            try:
                serialize_value(nested(levels))
            except RecursionError:
                return False
            return True

        result = evaluate(
            name="n", dataset=[{"input": 1}], task=str, scorers=[lambda ctx: 1.0], local=True
        )
        limit = next(levels for levels in itertools.count(0, 10) if not converts(levels))
        kept = set()
        for levels in range(limit - 30, limit + 1):
            run_path = tmp_path / "run.json"
            write_artifacts(
                dataclasses.replace(result, metadata={"suite": "s", "deep": nested(levels)}),
                run_path,
                tmp_path / "run.cases.jsonl",
                status="completed",
                run_mode="full",
                is_final=True,
                sample_count=None,
                sample_seed=None,
                candidate_version=None,
            )
            metadata = json.loads(run_path.read_text())["metadata"]
            assert metadata["suite"] == "s"
            kept.add(metadata["deep"] == nested(levels))
        assert kept == {True, False}  # both sides of the limit were tried


class TestModuleInvocation:
    def test_python_m_runner_over_event_file(self, tmp_path):
        d = _write_eval(tmp_path, "billing_eval.py", SUCCESS_EVAL)
        event_file = tmp_path / "events.ndjson"
        env = {k: v for k, v in os.environ.items() if not k.startswith("TRACEROOT_")}
        env["TRACEROOT_EVAL_EVENT_FILE"] = str(event_file)
        env["TRACEROOT_EVAL_OPTIONS"] = json.dumps({"no_artifact": True})
        proc = subprocess.run(
            [sys.executable, "-m", "traceroot.eval.runner", str(d)],
            env=env,
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, proc.stderr
        events = [json.loads(x) for x in event_file.read_text().splitlines()]
        types = [e["type"] for e in events]
        assert types[0] == "hello"
        assert types[-1] == "suite_completed"
        assert "case_completed" in types
