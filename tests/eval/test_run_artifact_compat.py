"""One canonical run-artifact reader. EvalRunResult.load understands BOTH the
save() shape and the runner's run.json, so a loaded run reconstructs cases + scores."""

import json
from unittest.mock import Mock

import pytest

from traceroot.eval import Dataset, EvalCase, EvalRunResult, evaluate
from traceroot.eval.results import EvalItemResult, UploadState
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
    def test_upload_replays_case_payloads_after_moving_artifact(self, tmp_path):
        items = [
            EvalItemResult("a", {"q": 1}, ["first"], None, [], {}, None, None),
            EvalItemResult("b", "", False, 0, [], {}, None, None),
        ]
        run = EvalRunResult("r", items, {}, UploadState(), local_run_id="local")
        path = _write_runner_artifact(run, tmp_path)
        moved = tmp_path / "download"
        moved.mkdir()
        path.rename(moved / path.name)
        cases = path.with_suffix(".cases.jsonl")
        # Payloads are associated by case ID, even if rows arrive in a different order.
        rows = cases.read_text().splitlines()
        cases.unlink()
        (moved / cases.name).write_text("\n".join(reversed(rows)), encoding="utf-8")
        transport = Mock()
        EvalRunResult.load(str(moved / path.name)).upload(transport)
        assert [call.args[1] for call in transport.record_item_result.call_args_list] == items

    def test_summary_without_sidecar_and_mismatched_sidecar(self, tmp_path):
        item = EvalItemResult("a", "q", "answer", None, [], {}, None, None)
        path = _write_runner_artifact(EvalRunResult("r", [item], {}, UploadState()), tmp_path)
        cases = path.with_suffix(".cases.jsonl")
        cases.unlink()
        assert EvalRunResult.load(str(path)).results[0].case_id == "a"
        cases.write_text("", encoding="utf-8")
        with pytest.raises(ValueError, match="Missing case payloads"):
            EvalRunResult.load(str(path))
        cases.write_text(json.dumps({"case_id": "different"}), encoding="utf-8")
        with pytest.raises(ValueError, match="Unexpected or repeated case ID"):
            EvalRunResult.load(str(path))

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
