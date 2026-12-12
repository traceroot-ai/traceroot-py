"""One canonical run-artifact reader. EvalRunResult.load understands BOTH the
save() shape and the runner's run.json, so a loaded run reconstructs cases + scores."""

import json

from traceroot.eval import (
    Dataset,
    EvalCase,
    EvalRunResult,
    FakeTransport,
    Score,
    evaluate,
    scorer,
)
from traceroot.eval.runner import write_artifacts


def _ds(n=3):
    ds = Dataset(name="d")
    for i in range(n):
        ds.upsert(EvalCase(input=i, id=f"c{i}", expected=i))
    return ds


def echo(x):
    return x


def acc(ctx):
    return 1.0 if ctx.output == ctx.expected else 0.0


def _write_runner_artifact(result, tmp_path):
    run_p = tmp_path / "run_x.json"
    cases_p = tmp_path / "run_x.cases.jsonl"
    write_artifacts(
        result,
        run_p,
        cases_p,
        status="completed",
        run_mode="full",
        is_final=True,
        sample_count=None,
        sample_seed=None,
        candidate_version=None,
    )
    return run_p


class TestRunArtifactReader:
    def test_native_save_load_round_trip(self, tmp_path):
        run = evaluate(name="r", dataset=_ds(2), task=echo, scorers=[acc])
        p = tmp_path / "native.json"
        run.save(str(p))
        loaded = EvalRunResult.load(str(p))
        assert loaded.to_dict() == run.to_dict()  # native shape still round-trips

    def test_load_runner_artifact_reconstructs_cases_and_scores(self, tmp_path):
        run = evaluate(name="billing", dataset=_ds(3), task=echo, scorers=[acc])
        run_p = _write_runner_artifact(run, tmp_path)

        loaded = EvalRunResult.load(str(run_p))  # the runner run.json, NOT save()
        assert loaded.name == "billing"
        assert [it.case_id for it in loaded.item_results] == ["c0", "c1", "c2"]
        # scores are preserved (what row-matched comparison needs)
        assert loaded.item_results[0].scores[0].name == "acc"
        assert loaded.item_results[0].scores[0].value == 1.0

    def test_runner_artifact_round_trips_the_scorer_policy(self, tmp_path):
        # A run loaded from run.json is re-uploadable; without the retained policy the re-upload
        # re-registers thresholds-less and its per-score `passed` disagrees with the original run.
        specs = [{"name": "acc", "value_type": "numeric", "threshold": 0.8}]
        run = evaluate(name="billing", dataset=_ds(2), task=echo, scorers=[acc])
        run.scorer_specs = specs
        run_p = _write_runner_artifact(run, tmp_path)

        assert EvalRunResult.load(str(run_p)).scorer_specs == specs


class TestRunnerFileRoundTrip:
    """A runner run file loads back with the policy, ownership and metadata the run recorded, and
    re-uploads with them: the scorer specs at registration, the run's metadata on create_run and
    the ownership manifest on finish_run."""

    def test_policy_ownership_and_metadata_survive_load_and_reupload(self, tmp_path, monkeypatch):
        from traceroot.eval import platform as platform_mod

        @scorer(version="2", threshold=0.5)
        def grade(input, output):
            return Score(name="quality", value=0.9)

        @scorer(version="1")
        def multi(input, output):
            return {"ok": True, "conf": 0.7}

        @scorer(version="1")
        def silent(input, output):
            return None

        result = evaluate(
            name="r",
            dataset=_ds(1),
            task=echo,
            scorers=[grade, multi, silent],
            metadata={"model": "m-1"},
        )
        assert result.emitted_metrics == {
            "grade": ["quality"],
            "multi": ["conf", "ok"],
            "silent": [],
        }
        loaded = EvalRunResult.load(str(_write_runner_artifact(result, tmp_path)))
        assert loaded.scorer_specs == result.scorer_specs
        assert loaded.emitted_metrics == result.emitted_metrics
        assert loaded.metadata == result.metadata
        assert loaded.metadata["model"] == "m-1"

        # The re-upload builds a PlatformTransport from the loaded run: record what it declares.
        built = []

        class _Platform(FakeTransport):
            def __init__(self, dataset_id, **kwargs):
                super().__init__()
                self.kwargs = kwargs
                built.append(self)

        monkeypatch.setattr(platform_mod, "PlatformTransport", _Platform)
        loaded.upload()
        assert built[0].kwargs["scorer_specs"] == result.scorer_specs
        assert built[0].last_run_metadata == result.metadata
        assert built[0].last_emitted_metrics == result.emitted_metrics

    def test_a_runner_file_without_the_fields_still_loads(self, tmp_path):
        run = evaluate(name="r", dataset=_ds(1), task=echo, scorers=[acc])
        older = json.loads(_write_runner_artifact(run, tmp_path).read_text())
        for key in ("scorer_specs", "emitted_metrics", "metadata", "sdk_language", "sdk_version"):
            older.pop(key, None)
        loaded = EvalRunResult.from_dict(older)
        assert loaded.local_run_id == run.local_run_id
        assert loaded.scorer_specs is None
        assert loaded.emitted_metrics is None
        assert loaded.metadata is None
        assert loaded.item_results[0].scores[0].value == 1.0


class TestUploadBlock:
    """The ``upload`` block loads whichever fields it carries: an older run file has fewer keys,
    and one written by a newer SDK may have a key this version doesn't know."""

    def _shapes(self, upload, tmp_path):
        run = evaluate(name="r", dataset=_ds(1), task=echo, scorers=[acc])
        native = run.to_dict()
        runner = json.loads(_write_runner_artifact(run, tmp_path).read_text())
        native["upload"] = runner["upload"] = upload
        return {"save": native, "runner": runner}

    def test_the_counts_round_trip_through_both_shapes(self, tmp_path):
        upload = {
            "status": "uploaded",
            "dashboard_url": None,
            "failed_result_count": 2,
            "unconfirmed_result_count": 1,
            "close_confirmed": False,
        }
        for shape, d in self._shapes(upload, tmp_path).items():
            state = EvalRunResult.from_dict(d).upload_state
            assert state.failed_result_count == 2, shape
            assert state.unconfirmed_result_count == 1, shape
            assert state.close_confirmed is False, shape
            assert state.to_dict() == upload, shape

    def test_an_older_upload_block_reads_zero_counts(self, tmp_path):
        upload = {"status": "uploaded", "dashboard_url": None}
        for shape, d in self._shapes(upload, tmp_path).items():
            state = EvalRunResult.from_dict(d).upload_state
            assert state.failed_result_count == 0, shape
            assert state.unconfirmed_result_count == 0, shape

    def test_an_upload_block_without_close_confirmed_reads_a_confirmed_close(self, tmp_path):
        # Run files from before the field was written: their runs were closed before saving.
        upload = {"status": "uploaded", "dashboard_url": None, "failed_result_count": 0}
        for shape, d in self._shapes(upload, tmp_path).items():
            assert EvalRunResult.from_dict(d).upload_state.close_confirmed is True, shape

    def test_a_closed_run_writes_close_confirmed_true(self, tmp_path):
        run = evaluate(name="r", dataset=_ds(1), task=echo, scorers=[acc])
        assert run.upload_state.close_confirmed is True
        runner = json.loads(_write_runner_artifact(run, tmp_path).read_text())
        assert runner["upload"]["close_confirmed"] is True
        assert run.to_dict()["upload"]["close_confirmed"] is True

    def test_an_unknown_upload_key_does_not_fail_the_load(self, tmp_path):
        upload = {
            "status": "uploaded",
            "dashboard_url": "https://app.example/run_1",
            "failed_result_count": 1,
            "a_count_from_a_newer_sdk": 3,
        }
        for shape, d in self._shapes(upload, tmp_path).items():
            state = EvalRunResult.from_dict(d).upload_state
            assert state.dashboard_url == "https://app.example/run_1", shape
            assert state.failed_result_count == 1, shape
