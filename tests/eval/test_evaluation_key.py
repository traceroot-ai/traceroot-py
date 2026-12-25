"""``evaluation_key``: the stable identity a run is grouped by, separate from its display name.

The backend groups runs by ``evaluation_key`` and falls back to ``evaluation_name`` when the SDK
sends none -- which makes the display name the identity, so renaming an evaluation forks its
history, and a Python and a TypeScript run of the SAME evaluation only group if their names happen
to match character for character. The SDK therefore always sends a key (defaulting to the name, so
nothing changes for a caller who never sets one) and lets it be set explicitly. Same design as a
scorer's ``key``. Parity with traceroot-ts/tests/eval-evaluation-key.test.ts.
"""

from __future__ import annotations

from traceroot.eval import Dataset, EvalCase, EvalRunResult, evaluate
from traceroot.eval import platform as platform_mod
from traceroot.eval.platform import PlatformTransport


class _Recording(PlatformTransport):
    """PlatformTransport with the HTTP seam replaced by a recorder."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.requests: list[tuple] = []

    def _request(self, method, path, body=None):
        self.requests.append((method, path, body))
        if path == "/api/v1/public/evaluation-runs":
            return {"evaluation_run_id": "run_1"}
        return {}

    @property
    def register_body(self) -> dict:
        return next(b for _m, p, b in self.requests if p == "/api/v1/public/evaluation-runs")


def _transport(**kwargs) -> _Recording:
    return _Recording("ds_1", api_key="tr-x", host_url="https://h", **kwargs)


def _ds() -> Dataset:
    d = Dataset(name="d")
    d.upsert(EvalCase(input=1, id="c0", expected=1))
    d.dataset_id = "ds_1"
    d.dataset_version_id = "dsv_1"
    return d


class TestRegistrationAlwaysCarriesAKey:
    def test_it_defaults_to_the_evaluation_name(self):
        t = _transport()
        t.create_run("regression suite", "d", None)
        assert t.register_body["evaluation_key"] == "regression suite"
        # The display name is still sent; the key is identity, the name is presentation.
        assert t.register_body["evaluation_name"] == "regression suite"

    def test_an_explicit_key_overrides_the_name(self):
        t = _transport(evaluation_key="checkout-flow")
        t.create_run("Checkout Flow (nightly)", "d", None)
        assert t.register_body["evaluation_key"] == "checkout-flow"
        assert t.register_body["evaluation_name"] == "Checkout Flow (nightly)"

    def test_the_key_is_sent_verbatim_for_cross_language_grouping(self):
        """The value on the wire is the key as written -- no normalization, no language marker --
        so a Python and a TypeScript run under the same key land in the same group."""
        t = _transport(evaluation_key="checkout-flow")
        t.create_run("py runner", "d", None)
        assert t.register_body["evaluation_key"] == "checkout-flow"


class TestEvaluateThreadsTheKey:
    def test_evaluate_forwards_an_explicit_key_to_registration(self):
        t = _transport()
        evaluate(
            name="Nightly regression",
            dataset=_ds(),
            task=lambda x: x,
            scorers=[lambda ctx: 1.0],
            transport=t,
            evaluation_key="nightly-regression",
        )
        assert t.register_body["evaluation_key"] == "nightly-regression"

    def test_without_one_the_name_is_the_key(self):
        t = _transport()
        evaluate(
            name="Nightly regression",
            dataset=_ds(),
            task=lambda x: x,
            scorers=[lambda ctx: 1.0],
            transport=t,
        )
        assert t.register_body["evaluation_key"] == "Nightly regression"

    def test_a_key_set_on_the_transport_is_not_overwritten(self):
        t = _transport(evaluation_key="from-the-transport")
        evaluate(
            name="n",
            dataset=_ds(),
            task=lambda x: x,
            scorers=[lambda ctx: 1.0],
            transport=t,
            evaluation_key="from-the-call",
        )
        assert t.register_body["evaluation_key"] == "from-the-transport"


def _capture_upload_transport(monkeypatch) -> list[dict]:
    """Patch the transport ``upload()`` builds internally so a test can inspect the
    re-registration body it puts on the wire. Returns the list of registration bodies sent."""
    bodies: list[dict] = []

    class _UploadCapture(_Recording):
        def __init__(self, dataset_id, **kwargs):
            super().__init__(dataset_id, api_key="tr-x", host_url="https://h", **kwargs)

        def _request(self, method, path, body=None):
            if path == "/api/v1/public/evaluation-runs":
                bodies.append(body)
            return super()._request(method, path, body)

    monkeypatch.setattr(platform_mod, "PlatformTransport", _UploadCapture)
    return bodies


class TestReuploadKeepsTheIdentity:
    """Regression (traceroot-ai/traceroot#3656): a run saved and re-uploaded through
    ``EvalRunResult.load(...).upload()`` re-registered under the display name and the default
    environment instead of the identity it ran under. The platform resolves ``evaluation_key``
    before looking up ``client_run_id`` within that evaluation, so the retry landed in a
    different evaluation history under the same idempotency key."""

    def test_reupload_sends_the_original_key_environment_and_run_id(self, monkeypatch, tmp_path):
        result = evaluate(
            name="City lookup",
            dataset=_ds(),
            task=lambda x: x,
            scorers=[lambda ctx: 1.0],
            # An explicit transport's own environment is what registration sends (the engine has
            # no environment seam onto a caller transport); "staging" here stands in for the
            # environment the auto-built transport would get from evaluate(environment=...).
            transport=_transport(environment="staging"),
            evaluation_key="capitals-ci",
        )
        artifact = tmp_path / "run.json"
        result.save(str(artifact))

        bodies = _capture_upload_transport(monkeypatch)
        EvalRunResult.load(str(artifact)).upload()

        (body,) = bodies
        assert body["evaluation_key"] == "capitals-ci"
        assert body["environment"] == "staging"
        assert body["client_run_id"] == result.local_run_id

    def test_reupload_without_a_key_still_falls_back_to_the_name(self, monkeypatch, tmp_path):
        """A run with no explicit key keeps the pre-existing grouping: name as key, the
        ``evaluation`` environment -- identical wire values on registration and re-upload."""
        result = evaluate(
            name="City lookup",
            dataset=_ds(),
            task=lambda x: x,
            scorers=[lambda ctx: 1.0],
            transport=_transport(),
        )
        artifact = tmp_path / "run.json"
        result.save(str(artifact))

        bodies = _capture_upload_transport(monkeypatch)
        EvalRunResult.load(str(artifact)).upload()

        (body,) = bodies
        assert body["evaluation_key"] == "City lookup"
        assert body["environment"] == "evaluation"
        assert body["client_run_id"] == result.local_run_id
