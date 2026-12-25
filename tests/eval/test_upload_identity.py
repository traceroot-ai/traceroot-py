"""Regression coverage for evaluation identity across persisted uploads."""

import json

import pytest

from traceroot.eval import Dataset, evaluate
from traceroot.eval.platform import PlatformTransport
from traceroot.eval.results import EvalRunResult


@pytest.mark.no_default_transport
@pytest.mark.parametrize("explicit_transport", [False, True])
def test_saved_run_reuploads_with_original_identity(monkeypatch, tmp_path, explicit_transport):
    registrations = []

    def request(self, method, path, body=None):
        if method == "POST" and path == "/api/v1/public/evaluation-runs":
            registrations.append(body)
            return {"evaluation_run_id": "run_1", "dataset_version_id": "v1"}
        return {}

    monkeypatch.setattr(
        "traceroot.eval.platform._resolve_credentials",
        lambda api_key, host_url: ("local-test", "http://127.0.0.1:1"),
    )
    monkeypatch.setenv("TRACEROOT_ENABLED", "false")
    monkeypatch.setattr(PlatformTransport, "_request", request)

    dataset = Dataset("cities")
    dataset.add("Paris", expected="Paris")

    def exact(input, output, expected=None):
        return output == expected

    transport = (
        PlatformTransport(dataset.dataset_id, evaluation_key="custom-key", environment="qa")
        if explicit_transport
        else None
    )
    result = evaluate(
        name="City lookup",
        dataset=dataset,
        dataset_id=dataset.dataset_id,
        transport=transport,
        task=lambda input: input,
        scorers=[exact],
        evaluation_key="capitals-ci",
        environment="staging",
        progress=False,
    )
    path = tmp_path / "run.json"
    result.save(str(path))
    EvalRunResult.load(str(path)).upload()

    # Version 1 files written by older SDKs omit these optional fields.
    legacy_doc = json.loads(path.read_text())
    legacy_doc.pop("evaluation_key")
    legacy_doc.pop("environment")
    path.write_text(json.dumps(legacy_doc))
    EvalRunResult.load(str(path)).upload()

    key, environment = ("custom-key", "qa") if explicit_transport else ("capitals-ci", "staging")
    assert [
        (body["evaluation_key"], body["environment"], body["client_run_id"])
        for body in registrations
    ] == [
        (key, environment, result.local_run_id),
        (key, environment, result.local_run_id),
        ("City lookup", "evaluation", result.local_run_id),
    ]
