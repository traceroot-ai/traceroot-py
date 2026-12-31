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


def _write_runner_artifact(result, tmp_path, *, cases_name="run_x.cases.jsonl", **options):
    run_p = tmp_path / "run_x.json"
    cases_p = tmp_path / cases_name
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
        **options,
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

    def test_repeated_sidecar_row_is_rejected(self, tmp_path):
        item = EvalItemResult("a", "q", "answer", None, [], {}, None, None)
        path = _write_runner_artifact(EvalRunResult("r", [item], {}, UploadState()), tmp_path)
        cases = path.with_suffix(".cases.jsonl")
        cases.write_text(cases.read_text() * 2)
        with pytest.raises(ValueError, match="Unexpected or repeated case ID"):
            EvalRunResult.load(str(path))

    def test_duplicate_case_ids_keep_their_own_payloads(self, tmp_path):
        items = [EvalItemResult("a", n, n, None, [], {}, None, None) for n in (1, 2)]
        path = _write_runner_artifact(EvalRunResult("r", items, {}, UploadState()), tmp_path)
        assert EvalRunResult.load(str(path)).results == items

    def test_legacy_runner_without_kind_loads_sidecar(self, tmp_path):
        item = EvalItemResult("a", "q", "answer", None, [], {}, None, None)
        path = _write_runner_artifact(EvalRunResult("r", [item], {}, UploadState()), tmp_path)
        doc = json.loads(path.read_text())
        del doc["kind"]
        path.write_text(json.dumps(doc))
        assert EvalRunResult.load(str(path)).results == [item]

    def test_custom_sidecar_name_moves_with_the_summary(self, tmp_path):
        item = EvalItemResult("a", "q", "answer", None, [], {}, None, None)
        path = _write_runner_artifact(
            EvalRunResult("r", [item], {}, UploadState()), tmp_path, cases_name="examples.jsonl"
        )
        moved = tmp_path / "download"
        moved.mkdir()
        path.rename(moved / path.name)
        (tmp_path / "examples.jsonl").rename(moved / "examples.jsonl")
        assert EvalRunResult.load(str(moved / path.name)).results == [item]

    @pytest.mark.parametrize("max_payload_bytes", [None, 128])
    def test_lossy_fields_do_not_replace_case_data_with_marker_objects(
        self, tmp_path, max_payload_bytes
    ):
        class UnreadableDict(dict):
            def items(self):
                raise ValueError("cannot serialize contents")

        literal = {"unserializable": True, "reason": "literal case data"}
        items = [
            EvalItemResult("a", "x" * 1000, False, 0, [], {}, None, None),
            EvalItemResult("b", None, UnreadableDict(), literal, [], {}, None, None),
        ]
        path = _write_runner_artifact(
            EvalRunResult("r", items, {}, UploadState()),
            tmp_path,
            max_payload_bytes=max_payload_bytes,
        )
        assert json.loads(path.read_text())["artifact"]["payloads"] == "truncated"
        a, b = EvalRunResult.load(str(path)).results
        assert a.input == (None if max_payload_bytes else items[0].input)
        assert (a.output, a.expected) == (False, 0)
        assert (b.input, b.output, b.expected) == (None, None, literal)

    def test_older_sidecar_markers_and_explicit_path(self, tmp_path):
        item = EvalItemResult("a", "x" * 1000, 42, None, [], {}, None, None)
        path = _write_runner_artifact(
            EvalRunResult("r", [item], {}, UploadState()), tmp_path, max_payload_bytes=128
        )
        cases = path.with_suffix(".cases.jsonl")
        row = json.loads(cases.read_text())
        row.pop("unavailable_payloads")
        row["expected"] = {"unserializable": True, "reason": "unavailable"}
        cases.unlink()
        separate = tmp_path / "case-data" / "records.jsonl"
        separate.parent.mkdir()
        separate.write_text(json.dumps(row))
        loaded = EvalRunResult.load(str(path), cases_path=separate).results[0]
        assert (loaded.input, loaded.output, loaded.expected) == (None, 42, None)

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
