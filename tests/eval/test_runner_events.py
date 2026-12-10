"""Runner/event correctness."""

import json
import os
from pathlib import Path

import pytest

import traceroot
from traceroot.eval import Dataset
from traceroot.eval.evaluation import Evaluation
from traceroot.eval.runner import Emitter, _subset, run_suite


@pytest.fixture(autouse=True)
def _isolate():
    yield
    os.environ.pop("TRACEROOT_ENABLED", None)
    try:
        traceroot.shutdown()
    except Exception:
        pass
    traceroot._client = None


def _collect(paths, options):
    events = []
    run_suite([str(p) for p in paths], options, Emitter(lambda ln: events.append(json.loads(ln))))
    return events


CONC_EVAL = """
from traceroot import Dataset, Evaluation
ds = Dataset("d")
for i in range(3):
    ds.add(input=i, id=f"c{i}", expected=i)
def task(x): return x
def acc(ctx): return 1.0
# The definition's own concurrency must be honored when the option is omitted.
conc = Evaluation(name="conc", dataset=ds, task=task, scorers=[acc], max_concurrency=3)
"""

SIMPLE_EVAL = """
from traceroot import Dataset, Evaluation
ds = Dataset("d")
ds.dataset_id = "ds_remote"
ds.dataset_version_id = "dsv_5"
for i in range(4):
    ds.add(input=i, id=f"c{i}", expected=i)
def task(x): return x
def acc(ctx): return 1.0
simple = Evaluation(name="routing", dataset=ds, task=task, scorers=[acc])
"""


def _write(tmp_path, name, body):
    d = tmp_path / "evals"
    d.mkdir(exist_ok=True)
    (d / name).write_text(body)
    return d


class TestSeededSamplingReproducible:
    def test_same_seed_selects_same_content_with_stable_ids(self):
        # Re-authoring the same dataset yields STABLE, identical case ids (convergence),
        # and seeded sampling still selects the same CASES by stable order/position.
        def mk():
            ds = Dataset("d")
            for i in range(10):
                ds.add(input=i)  # stable id from (dataset key, insertion position)
            return ds

        ds1, ds2 = mk(), mk()
        assert [c.id for c in ds1] == [c.id for c in ds2]  # stable ids converge
        c1, _, _ = _subset(ds1, None, 3, 42)
        c2, _, _ = _subset(ds2, None, 3, 42)
        inputs1 = sorted(c.input for c in ds1 if c.id in c1)
        inputs2 = sorted(c.input for c in ds2 if c.id in c2)
        assert len(inputs1) == 3
        assert inputs1 == inputs2  # same content selected despite different ids


class TestEventEnrichment:
    def test_started_event_reports_full_case_count_and_identity(self, tmp_path):
        d = _write(tmp_path, "simple_eval.py", SIMPLE_EVAL)
        events = _collect([d], {"reporting": True, "no_artifact": True})
        started = next(e for e in events if e["type"] == "evaluation_started")
        assert started["dataset"]["case_count"] == 4  # full run count, not None
        assert started["dataset"]["dataset_id"] == "ds_remote"
        assert started["dataset"]["dataset_version_id"] == "dsv_5"
        assert "created_at" in started

    def test_completed_event_has_run_id_and_created_at(self, tmp_path):
        d = _write(tmp_path, "simple_eval.py", SIMPLE_EVAL)
        events = _collect([d], {"reporting": True, "no_artifact": True})
        done = next(e for e in events if e["type"] == "evaluation_completed")
        assert done["local_run_id"].startswith("run_")  # ULID-based; created_at derived from it
        assert "created_at" in done
        assert done["dataset"]["dataset_id"] == "ds_remote"

    def test_run_file_names_the_sdk_the_hello_event_names(self, tmp_path):
        d = _write(tmp_path, "simple_eval.py", SIMPLE_EVAL)
        out = tmp_path / "runs"
        events = _collect([d], {"out_dir": str(out)})
        hello = events[0]
        assert hello["type"] == "hello"
        done = next(e for e in events if e["type"] == "evaluation_completed")
        run_doc = json.loads(Path(done["artifact"]["run"]).read_text())
        assert run_doc["sdk_language"] == "python"
        assert run_doc["sdk_version"] == hello["sdk_version"]
        assert isinstance(run_doc["sdk_version"], str) and run_doc["sdk_version"]

    def test_artifact_has_created_at(self, tmp_path):
        d = _write(tmp_path, "simple_eval.py", SIMPLE_EVAL)
        out = tmp_path / "runs"
        events = _collect([d], {"reporting": True, "out_dir": str(out)})
        done = next(e for e in events if e["type"] == "evaluation_completed")
        run_doc = json.loads(Path(done["artifact"]["run"]).read_text())
        assert "created_at" in run_doc
        assert run_doc["local_run_id"].startswith("run_")


class TestConcurrencyOverride:
    def test_definition_concurrency_honored_when_option_absent(self, tmp_path, monkeypatch):
        captured = []
        orig = Evaluation.run
        monkeypatch.setattr(
            Evaluation, "run", lambda self, **kw: captured.append(kw) or orig(self, **kw)
        )
        d = _write(tmp_path, "conc_eval.py", CONC_EVAL)

        _collect([d], {"reporting": True, "no_artifact": True})  # NO max_concurrency option
        assert "max_concurrency" not in captured[0]  # definition's value (3) stands

        captured.clear()
        _collect([d], {"reporting": True, "no_artifact": True, "max_concurrency": 7})
        assert captured[0]["max_concurrency"] == 7  # explicit override applied


class TestFatalExitZero:
    def test_fatal_event_and_exit_zero(self, tmp_path, monkeypatch):
        bad = tmp_path / "evals"
        bad.mkdir()
        (bad / "boom.py").write_text("import nonexistent_module_xyz\n")
        event_file = tmp_path / "events.ndjson"
        monkeypatch.setenv("TRACEROOT_EVAL_EVENT_FILE", str(event_file))
        monkeypatch.setenv("TRACEROOT_EVAL_OPTIONS", json.dumps({"no_artifact": True}))

        from traceroot.eval import runner

        code = runner.main([str(bad)])
        assert code == 0  # fatal -> exit 0; the event stream is authoritative
        events = [json.loads(x) for x in event_file.read_text().splitlines()]
        fatal = next(e for e in events if e["type"] == "fatal")
        assert fatal["kind"] == "import_error"
        assert "local_run_id" not in fatal  # no run was saved


CLOSE_FAILS_EVAL = """
from traceroot import Dataset, Evaluation
from traceroot.eval import FakeTransport

class TraceRoot(FakeTransport):
    # Registers the run, saves every result, then rejects closing the run.
    def create_run(self, *args, **kwargs):
        self.run_id = "platform-run-1"
        return super().create_run(*args, **kwargs)

    def finish_run(self, run, status=None, emitted_metrics=None):
        raise RuntimeError("POST /complete returned 503")

ds = Dataset("d")
for i in range(3):
    ds.add(input=i, id=f"c{i}", expected=i)
def task(x): return x
def acc(ctx): return 1.0
close_fails = Evaluation(name="close-fails", dataset=ds, task=task, scorers=[acc], report_to=TraceRoot())
"""


class TestARunWhoseCloseFails:
    """Every case ran and only closing the run on TraceRoot failed: the saved run is reported
    completed, without a TraceRoot run id since TraceRoot didn't confirm it, and then the failure
    is reported as before, naming the saved run."""

    def test_the_saved_run_is_reported_then_the_failure_names_it(self, tmp_path, monkeypatch):
        d = _write(tmp_path, "close_fails_eval.py", CLOSE_FAILS_EVAL)
        event_file = tmp_path / "events.ndjson"
        out = tmp_path / "runs"
        monkeypatch.setenv("TRACEROOT_EVAL_EVENT_FILE", str(event_file))
        monkeypatch.setenv(
            "TRACEROOT_EVAL_OPTIONS", json.dumps({"reporting": True, "out_dir": str(out)})
        )
        from traceroot.eval import runner

        code = runner.main([str(d)])
        assert code == 0  # fatal -> exit 0; the event stream is authoritative
        events = [json.loads(x) for x in event_file.read_text().splitlines()]
        types = [e["type"] for e in events]
        assert types[:2] == ["hello", "evaluation_started"]
        assert types.count("case_completed") == 3
        assert types[-2:] == ["evaluation_completed", "fatal"]
        assert "suite_completed" not in types  # a fatal still ends the suite

        done, fatal = events[-2], events[-1]
        run_doc = json.loads(Path(done["artifact"]["run"]).read_text())
        assert done["local_run_id"] == run_doc["local_run_id"]
        assert done["run_id"] is None  # not uploaded: TraceRoot didn't confirm closing it
        assert run_doc["run_id"] == "platform-run-1"
        assert done["status"] == "completed"
        assert done["counts"] == run_doc["counts"]
        assert done["counts"]["cases"] == 3

        assert fatal["kind"] == "harness_error"
        assert fatal["message"] == (
            "EvalCompletionError: the evaluation ran but the run could not be finalized on the "
            "platform: RuntimeError: POST /complete returned 503. The run stays 'running' until "
            "a retry completes it."
        )
        assert fatal["local_run_id"] == run_doc["local_run_id"]
        assert "EvalCompletionError" in fatal["traceback"]

    def test_without_artifacts_the_run_is_still_reported_then_named(self, tmp_path, monkeypatch):
        # no_artifact writes no files, as for any run: the run is reported all the same, and the
        # failure names it.
        d = _write(tmp_path, "close_fails_eval.py", CLOSE_FAILS_EVAL)
        event_file = tmp_path / "events.ndjson"
        monkeypatch.chdir(tmp_path)  # where the default run directory would be created
        monkeypatch.setenv("TRACEROOT_EVAL_EVENT_FILE", str(event_file))
        monkeypatch.setenv(
            "TRACEROOT_EVAL_OPTIONS", json.dumps({"reporting": True, "no_artifact": True})
        )
        from traceroot.eval import runner

        assert runner.main([str(d)]) == 0
        events = [json.loads(x) for x in event_file.read_text().splitlines()]
        assert [e["type"] for e in events][-2:] == ["evaluation_completed", "fatal"]
        done, fatal = events[-2], events[-1]
        assert done["artifact"] is None
        assert done["run_id"] is None
        assert done["status"] == "completed"
        assert done["local_run_id"].startswith("run_")
        assert fatal["kind"] == "harness_error"
        assert fatal["message"] == (
            "EvalCompletionError: the evaluation ran but the run could not be finalized on the "
            "platform: RuntimeError: POST /complete returned 503. The run stays 'running' until "
            "a retry completes it."
        )
        assert fatal["local_run_id"] == done["local_run_id"]
        assert not (tmp_path / ".traceroot").exists()
