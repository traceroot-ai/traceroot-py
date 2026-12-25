"""Registration counts the cases selected for the run, not the entire dataset or finished items."""

import pytest

from traceroot.eval import Dataset, EvalCase, Evaluation, evaluate, platform
from traceroot.eval.platform import PlatformTransport
from traceroot.eval.results import EvalRunResult
from traceroot.eval.runner import Emitter, _CancelledError, _run_one
from traceroot.eval.transport import FakeTransport


@pytest.fixture
def registrations(monkeypatch):
    bodies = []

    def record(self, method, path, body=None):
        if (method, path) == ("POST", "/api/v1/public/evaluation-runs"):
            bodies.append(body)
            return {"evaluation_run_id": "run_1"}
        return {}

    monkeypatch.setattr(platform, "_resolve_credentials", lambda a, b: ("unused", "https://h"))
    monkeypatch.setattr(PlatformTransport, "_request", record)
    return bodies


@pytest.fixture
def dataset():
    ds = Dataset(name="d")
    for i in range(3):
        ds.upsert(EvalCase(id=f"c{i}", input=i))
    ds.dataset_id = "ds_1"
    ds.dataset_version_id = "dsv_1"
    return ds


def _run(data, transport, task=lambda x: x, **kwargs):
    return evaluate(
        name="suite",
        dataset=data,
        task=task,
        scorers=[lambda ctx: 1.0],
        transport=transport,
        **kwargs,
    )


def test_full_dataset(dataset, registrations):
    _run(dataset, PlatformTransport("ds_1"))
    assert registrations[0]["case_count"] == 3


def test_selected_subset(dataset, registrations):
    _run(dataset, PlatformTransport("ds_1"), select=lambda c: c.id != "c1")
    assert registrations[0]["case_count"] == 2


def test_inline_cases(registrations):
    _run([EvalCase(id="a", input=1), EvalCase(id="b", input=2)], PlatformTransport("ds_1"))
    assert registrations[0]["case_count"] == 2


def test_saved_run_upload(dataset, registrations, tmp_path):
    transport = FakeTransport()
    run = _run(dataset, transport, select=lambda c: c.id != "c0")
    assert not hasattr(transport, "case_count")
    path = str(tmp_path / "run.json")
    run.save(path)
    EvalRunResult.load(path).upload()
    assert registrations[0]["case_count"] == 2


def test_reused_transport_counts_each_selection(dataset, registrations):
    transport = PlatformTransport("ds_1")
    _run(dataset, transport, select=lambda c: c.id == "c0")
    _run(dataset, transport)
    assert [body["case_count"] for body in registrations] == [1, 3]


def test_reused_transport_counts_each_saved_run(dataset, registrations, tmp_path):
    subset = _run(dataset, FakeTransport(), select=lambda c: c.id != "c0")
    full = _run(dataset, FakeTransport())
    transport = PlatformTransport("ds_1")
    for name, run in (("subset", subset), ("full", full)):
        path = str(tmp_path / f"{name}.json")
        run.save(path)
        EvalRunResult.load(path).upload(transport)
    assert [body["case_count"] for body in registrations] == [2, 3]

    without_dataset = EvalRunResult.from_dict({**full.to_dict(), "dataset": None})
    without_dataset.upload(transport)
    assert "case_count" not in registrations[2]


def test_task_errors_do_not_reduce_count(dataset, registrations):
    def task(x):
        if x == 1:
            raise ValueError("failed case")
        return x

    run = _run(dataset, PlatformTransport("ds_1"), task=task)
    assert run.task_error_count == 1
    assert registrations[0]["case_count"] == 3


def test_cancelled_run_upload_keeps_selection(dataset, registrations, tmp_path, monkeypatch):
    evaluation = Evaluation(
        name="suite",
        dataset=dataset,
        task=lambda x: x,
        scorers=[lambda ctx: 1.0],
        select=lambda c: c.id != "c0",
        report_to=FakeTransport(),
    )

    def interrupt(**kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(evaluation, "run", interrupt)
    path = str(tmp_path / "run.json")
    options = {"out_run": path, "out_cases": str(tmp_path / "cases.jsonl")}
    with pytest.raises(_CancelledError):
        _run_one(evaluation, options, Emitter(lambda line: None))
    run = EvalRunResult.load(path)
    assert run.case_count == 0
    run.upload(PlatformTransport("ds_1"))
    assert registrations[0]["case_count"] == 2
