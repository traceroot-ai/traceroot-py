"""Platform reporting transport for offline evaluation.

Implements the ``EvalTransport`` seam against the traceroot backend's offline-eval
reporting endpoints (see the backend ``offline-eval-sdk-contract.md``):

    POST /api/v1/public/evaluation-runs                    (register/start a run)
    POST /api/v1/public/evaluation-runs/{id}/results       (upsert one result + scores)
    POST /api/v1/public/evaluation-runs/{id}/complete      (finish a run)
    GET  /api/v1/public/datasets/{id}                       (fetch dataset -> version id)
    GET  /api/v1/public/dataset-versions/{id}               (fetch immutable snapshot)

Auth is ``Authorization: Bearer <api_key>`` (an existing project Access Key) - the
same credential and host as trace ingestion. Uses only the standard library.

The SDK is reporting-only by contract: the server owns dataset_id / test_case_id /
dataset_version_id, so datasets are FETCHED (``pull_dataset``), not created here.
"""

from __future__ import annotations

import json
import math
import re
import threading
import time
import urllib.error
import urllib.request
import warnings
import weakref
from typing import Any
from urllib.parse import quote, urlparse

from traceroot.eval.ids import new_run_id, stable_dataset_id
from traceroot.eval.results import EvalItemResult, UploadState
from traceroot.eval.results import case_status as _case_status
from traceroot.eval.transport import PublishResult, RunHandle, _takes_parameter
from traceroot.eval.types import Dataset, EvalCase, Score, _content_revision
from traceroot.transport.span_processor import Redact, redact_attributes
from traceroot.utils import serialize_value

_DEFAULT_PASS_THRESHOLD = 1.0

# The backend's public contract requires a NON-EMPTY scorer version string
# (ScorerRefSchema/ScoreInputSchema: z.string().min(1)). The SDK data model and the
# event/artifact path stays honest with version=None for an unversioned scorer;
# only at this reporting boundary do we map None -> an explicit "unversioned" sentinel
# so the request validates. This is a clear marker, not an invented version number.
_UNVERSIONED_SCORER = "unversioned"

# --- Contract caps (frontend/packages/core/src/eval-contract.ts) -------------
# The backend REJECTS an over-cap field, and a 400 on one result aborts the whole run. The
# SDK clamps at this serialization boundary instead, with an explicit marker so a consumer
# never mistakes a cap for real data. Keep these values (and the marker) identical to the
# TypeScript SDK's src/eval/platform.ts.
_TRUNCATION_SUFFIX = "...[truncated]"
_STRING_VALUE_MAX = 2_000
_EXPLANATION_MAX = 5_000
_SCORE_ERROR_MAX = 5_000
_TASK_ERROR_MAX = 10_000
_PAYLOAD_TEXT_MAX = 1_000_000
_SCORER_SOURCE_MAX = 50_000
_METADATA_MAX = 64_000


def _clamp(text: str | None, limit: int) -> str | None:
    """Bound one string field to ``limit`` characters, marking any truncation. The result
    is exactly ``limit`` characters long when it had to be cut."""
    if text is None or len(text) <= limit:
        return text
    return text[: limit - len(_TRUNCATION_SUFFIX)] + _TRUNCATION_SUFFIX


def _clamp_metadata(value: Any, limit: int) -> Any:
    """Bound a free-form metadata object by its SERIALIZED size (the contract's rule).
    Over-cap metadata collapses to an explicit truncation marker rather than 400ing."""
    if value is None:
        return None
    try:
        text = json.dumps(serialize_value(value))
    except Exception:
        return value
    if len(text) <= limit:
        return value
    # The MARKER is what gets sent, so the marker -- not the preview inside it -- has to fit the
    # cap. Re-encoding escapes every quote and backslash in the preview, which can push it back
    # over the limit the truncation existed to respect; shrink until the encoded marker fits.
    preview = _clamp(text, limit - 32)
    marker = {"truncated": True, "preview": preview}
    while len(preview) > len(_TRUNCATION_SUFFIX):
        overflow = len(json.dumps(marker)) - limit
        if overflow <= 0:
            break
        preview = _clamp(preview, max(len(_TRUNCATION_SUFFIX), len(preview) - overflow))
        marker = {"truncated": True, "preview": preview}
    return marker


def _as_text(value: Any) -> str | None:
    """Coerce a value to a string for the backend's z.string() fields.

    Strings pass through as-is; None stays None (for nullable fields); everything
    else is JSON-encoded (dicts/lists/numbers become their JSON text).
    """
    if value is None or isinstance(value, str):
        return value
    return json.dumps(serialize_value(value))


def _duration_ms(value: float | None) -> int | None:
    """Per-case wall-clock duration for the wire: a nonnegative INTEGer of milliseconds
    (backend ``z.number().int().nonnegative()``). Unknown stays None -- never 0."""
    if value is None:
        return None
    return max(0, round(value))


# NOTE: dataset case ``input``/``expected``/``metadata`` cross the HTTP boundary as
# NATIVE JSON values. The backend owns the single JSON encode/decode at its storage
# column (dataset authoring schema is ``z.unknown()``; the pull route JSON-decodes
# before returning). The SDK must NOT add its own json.dumps/json.loads for these --
# that would double-encode/decode and corrupt genuine JSON-looking strings. Explicit
# JSON text is retained only where the wire genuinely requires a string: the
# evaluation-RESULT reporting fields (``_as_text``) and local file persistence
# (``Dataset.save``/``EvalRunResult.save``).


def _is_non_finite(value: Any) -> bool:
    """True for a NaN/Infinity score value (bools and ints never are)."""
    return isinstance(value, float) and not math.isfinite(value)


def _non_finite_token(value: float) -> str:
    """ONE language-neutral spelling for a non-finite value. Python renders these ``nan``/
    ``inf`` and JavaScript ``NaN``/``Infinity``; the wire uses the JSON-familiar spelling in
    both SDKs so the same scorer bug reads identically whichever one produced it."""
    if math.isnan(value):
        return "NaN"
    return "Infinity" if value > 0 else "-Infinity"


def _non_finite_error(name: str, value: float) -> str:
    """The scorer error a non-finite score is reported as. Byte-identical to the TypeScript SDK."""
    return (
        f"ValueError: scorer '{name}' returned a non-finite score value "
        f"({_non_finite_token(value)}); a numeric score must be finite"
    )


def _numeric_score(value: Any) -> float | None:
    """The numeric value of a score (bool -> 1.0/0.0), or None for categorical/None."""
    if isinstance(value, bool):  # bool before int: True->1.0, False->0.0
        return 1.0 if value else 0.0
    if isinstance(value, (int, float)):
        return float(value)
    return None


# --- pinned-content bookkeeping ---------------------------------------------
# The content revision each Dataset had at the moment it became pinned to a server version
# (pulled, or published). A Dataset is mutable and ``evaluate()`` is re-runnable, so a run must
# not pin a version that no longer describes what it scored; comparing the current revision to
# this one detects that WITHOUT a round trip. Weak keys: this bookkeeping never keeps a dataset
# alive, and an unknown dataset simply has no opinion (see pinned_content_changed).
_PINNED_REVISION: weakref.WeakKeyDictionary[Dataset, str] = weakref.WeakKeyDictionary()


def remember_pinned_content(dataset: Dataset) -> None:
    """Record that ``dataset``'s CURRENT content is exactly the version it is pinned to."""
    try:
        _PINNED_REVISION[dataset] = _content_revision(tuple(dataset.cases()))
    except TypeError:  # not weak-referenceable (exotic subclass) -> just don't remember
        pass


def pinned_content_changed(dataset: Dataset) -> bool:
    """True only when the dataset is KNOWN to have drifted from the version it is pinned to.

    An unremembered dataset (loaded from disk, or with an id assigned by hand) returns False: the
    SDK has no evidence either way and inventing a republish would surprise a caller whose dataset
    is fine. Everything it pinned itself -- ``pull_dataset``, the engine's auto-publish -- is
    remembered, which covers mutate-then-rerun and pull-then-mutate.
    """
    remembered = _PINNED_REVISION.get(dataset)
    return remembered is not None and remembered != _content_revision(tuple(dataset.cases()))


def _resolve_credentials(api_key: str | None, host_url: str | None) -> tuple[str, str]:
    """Fill api_key/host_url from the global client when not explicitly given.

    The eval endpoints are served by the Python backend under ``/api/v1/public/*``
    (a proxy to the app) - the SAME host as trace ingestion - so a single
    ``host_url`` reaches both traces and eval calls.
    """
    if api_key is None or host_url is None:
        from traceroot import get_client

        client = get_client()
        if client is not None:
            api_key = api_key if api_key is not None else client.api_key
            host_url = host_url if host_url is not None else client.host_url
    return api_key or "", host_url or ""


# Free-text fields of eval uploads that the configured redact rewrites. Each request body (and each
# score) goes through as its own flat dict of just these keys, so ids, status and score values are
# never passed in and can never be blanked.
_REDACTABLE_FIELDS = (
    "input",
    "expected_output",
    "candidate_output",
    "task_error",
    "explanation",
    "error",
    "string_value",
)


def _configured_redact() -> Redact | None:
    """The global client's redact, without creating a client."""
    import traceroot

    return getattr(traceroot._client, "_redact", None)


def _redact_text(body: dict[str, Any]) -> dict[str, Any]:
    """Apply the configured redact to ``body``'s free-text fields (no-op when unset)."""
    redact = _configured_redact()
    text = {k: body[k] for k in _REDACTABLE_FIELDS if body.get(k) is not None}
    if redact is None or not text:
        return body
    redacted = redact_attributes(redact, text)
    return {**body, **{k: redacted.get(k) for k in text}}


# Contract limits of those fields, applied after redact so it always sees the whole value.
_TEXT_LIMITS = {
    "input": _PAYLOAD_TEXT_MAX,
    "expected_output": _PAYLOAD_TEXT_MAX,
    "candidate_output": _PAYLOAD_TEXT_MAX,
    "task_error": _TASK_ERROR_MAX,
    "explanation": _EXPLANATION_MAX,
    "error": _SCORE_ERROR_MAX,
    "string_value": _STRING_VALUE_MAX,
}


def _clamp_text(body: dict[str, Any]) -> dict[str, Any]:
    """Clamp ``body``'s free-text fields to their contract limits."""
    return {**body, **{k: _clamp(body[k], n) for k, n in _TEXT_LIMITS.items() if k in body}}


def _redact_metadata(metadata: dict) -> Any:
    """Pass run metadata to the configured redact as JSON text under ``metadata``. Anything that
    does not parse back to a JSON object (including a failed redact) is omitted (None)."""
    redact = _configured_redact()
    if redact is None:
        return metadata
    try:
        text = json.dumps(serialize_value(metadata))
        parsed = json.loads(redact_attributes(redact, {"metadata": text}).get("metadata"))
    except (TypeError, ValueError):
        return None
    return parsed if isinstance(parsed, dict) else None


# Socket timeout for a request to TraceRoot.
_HTTP_TIMEOUT_S = 30.0


class _RedirectHandler(urllib.request.HTTPRedirectHandler):
    """Redirect handler that does not forward credentials to a different host.

    The default handler copies every header (including ``Authorization``) onto
    the redirected request regardless of destination. Strip ``Authorization``
    when the redirect target host differs from the original host, matching
    browser and ``fetch`` behavior; keep it for same-host redirects.
    """

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is None:
            return None
        original_host = (urlparse(req.full_url).hostname or "").lower()
        new_host = (urlparse(newurl).hostname or "").lower()
        if new_host != original_host and new_req.has_header("Authorization"):
            new_req.remove_header("Authorization")
        return new_req


def _http_json(
    method: str,
    url: str,
    api_key: str,
    body: dict | None = None,
    timeout: float = _HTTP_TIMEOUT_S,
) -> dict:
    # Serialize the body consistently (like _json_dumps) so valid but non-JSON-native SDK metadata
    # doesn't fail locally with a TypeError before the request is even sent.
    data = json.dumps(serialize_value(body)).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method)
    req.add_header("Authorization", f"Bearer {api_key}")
    if data is not None:
        req.add_header("Content-Type", "application/json")
    opener = urllib.request.build_opener(_RedirectHandler())
    try:
        with opener.open(req, timeout=timeout) as resp:
            raw = resp.read().decode()
            return json.loads(raw) if raw else {}
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode(errors="replace")
        location = exc.headers.get("Location", "") if exc.headers else ""
        blob = f"{location} {detail}".lower()
        if exc.code in (301, 302, 303, 307, 308) and ("sign-in" in blob or "/auth/" in blob):
            raise RuntimeError(
                f"{method} {url} -> HTTP {exc.code} redirect to sign-in. The API key was not "
                "honored: the backend's /api/public route is behind the app's session gate. "
                "The app auth middleware must exempt /api/public (server-side fix; not the SDK "
                "or your key)."
            ) from exc
        raise RuntimeError(f"{method} {url} -> HTTP {exc.code}: {detail}") from exc


def _http_get_json(url: str, api_key: str) -> dict:
    return _http_json("GET", url, api_key)


# --- bounded retry for the two lifecycle calls -------------------------------
# Statuses that mean "try again", not "your request is wrong". Keep identical to the TypeScript
# SDK's RETRYABLE_STATUS.
_RETRYABLE_STATUS = frozenset({429, 500, 502, 503, 504})
_HTTP_STATUS_RE = re.compile(r"-> HTTP (\d{3}):")
_RETRY_ATTEMPTS = 3
_RETRY_BASE_DELAY_MS = 500


def _retry_delay_ms(attempt: int, base_ms: float) -> float:
    """Exponential backoff for retry ``attempt`` (1-based). Identical in both SDKs."""
    return base_ms * (2 ** (attempt - 1))


def _is_retryable(exc: BaseException) -> bool:
    """Whether a failed request is worth repeating. A 4xx never is."""
    match = _HTTP_STATUS_RE.search(str(exc))
    if match is None:
        # No HTTP status at all -- a reset socket, a DNS hiccup, our own read timeout. Exactly the
        # blip a retry is for. A programming error is not an OSError, so it still propagates.
        return isinstance(exc, OSError)
    return int(match.group(1)) in _RETRYABLE_STATUS


def _warn_on_metric_name_collisions(contributors: dict[str, list[str]]) -> None:
    """Warn once per metric name emitted by more than one scorer DEFINITION.

    The engine already rejects two scorers resolving to the same name before the run. What survives
    to here is the dynamic case: a metric-map scorer whose emitted names are only known once it has
    run. The platform keys a metric's direction/threshold on the metric name, so a name owned by two
    definitions has ambiguous policy and is compared non-directionally. Never raises -- the run has
    already succeeded and the platform degrades gracefully; failing the completion would be worse.
    """
    for metric in sorted(contributors):
        owners = contributors[metric]
        if len(owners) < 2:
            continue
        listed = ", ".join(repr(o) for o in sorted(owners))
        warnings.warn(
            f"scorers {listed} all emit the metric name {metric!r}; the platform keys a metric's "
            f"direction and threshold on its name, so {metric!r} will be compared "
            "non-directionally. Give each scorer a distinct metric name (or key).",
            UserWarning,
            stacklevel=2,
        )


class PlatformTransport:
    """Reports an evaluation run to the traceroot backend. One instance per run."""

    def __init__(
        self,
        dataset_id: str,
        *,
        scorer_names: list[str] | None = None,
        candidate_version: str | None = None,
        environment: str = "evaluation",
        dataset_version_id: str | None = None,
        client_run_id: str | None = None,
        scorer_specs: list[dict[str, Any]] | None = None,
        evaluation_key: str | None = None,
        api_key: str | None = None,
        host_url: str | None = None,
    ) -> None:
        self.dataset_id = dataset_id
        # Stable identity for the evaluation this run belongs to, separate from its display name
        # (same split as a scorer's key). Defaults to the name at registration, so a caller who
        # never sets one is unaffected; set it to group runs across renames and across SDKs.
        self.evaluation_key = evaluation_key
        self.scorer_names = scorer_names or []
        # Rich scorer descriptors (name/version/value_type/direction/threshold). The engine
        # fills this from the actual scorer callables when the caller leaves it None; an
        # explicit value wins. Falls back to scorer_names when unset.
        self.scorer_specs = scorer_specs
        self.candidate_version = candidate_version or "sdk"
        self.environment = environment
        self.dataset_version_id = dataset_version_id
        self.client_run_id = client_run_id
        self.api_key, self.host_url = _resolve_credentials(api_key, host_url)
        if not self.api_key:
            raise ValueError(
                "PlatformTransport needs an API key. Call traceroot.initialize(api_key=...) "
                "or pass api_key=... (uploading requires credentials)."
            )
        self.host_url = self.host_url.rstrip("/")
        # Bounded retry for run registration/completion only (see _request_with_retry).
        self.retry_attempts = _RETRY_ATTEMPTS
        self.retry_base_delay_ms = _RETRY_BASE_DELAY_MS
        self.run_id: str | None = None
        self.run_url: str | None = None  # absolute UI run link, when the backend returns one
        self.run_path: str | None = None  # UI-relative run path (back-compat fallback)
        # Per-case contribution keyed by test_case_id, so a retried case (or a repeated
        # upload() with the same transport) REPLACES its contribution instead of
        # double-counting the completion totals.
        self._contrib: dict[str, tuple[bool, int, bool]] = {}
        # A cancelled run is completed without waiting for every result upload, so a late reply can
        # record its case on its upload thread while finish_run totals the cases.
        self._contrib_lock = threading.Lock()

    # --- HTTP seam (overridable in tests) ---
    def _request(
        self, method: str, path: str, body: dict | None = None, timeout: float = _HTTP_TIMEOUT_S
    ) -> dict:
        return _http_json(method, f"{self.host_url}{path}", self.api_key, body, timeout)

    def _request_with_retry(
        self, method: str, path: str, body: dict | None = None, deadline: float | None = None
    ) -> dict:
        """One LIFECYCLE request, with a small bounded retry.

        Per-case result POSTs are deliberately not retried: they are isolated (a dropped one costs
        one case and is counted on the upload state), and repeating each of them would multiply the
        load on a struggling backend by the retry count. Registration and completion are the two
        calls with no such isolation -- a blip on register aborts the evaluation before a single
        case runs, and one on complete leaves a finished run stuck in 'running' -- so those two
        alone get another chance. Only transient failures; a rejected payload is re-raised at once.

        ``deadline`` (a ``time.monotonic()`` mark) bounds the whole call: each attempt's socket
        timeout is cut to the time left (when ``_request`` takes one), and a retry whose backoff
        would end past it isn't made, so the last error is raised instead. Without one, every
        attempt is made as before.
        """
        for attempt in range(1, max(1, self.retry_attempts) + 1):
            try:
                if deadline is None:
                    return self._request(method, path, body)
                left = deadline - time.monotonic()
                if left <= 0:
                    raise TimeoutError(f"{method} {path}: no time left to make the request")
                if not _takes_parameter(self._request, "timeout"):
                    # An override of the request seam written without ``timeout``: the deadline
                    # still bounds its retries, and the run's own wait bounds the attempt.
                    return self._request(method, path, body)
                return self._request(method, path, body, timeout=min(_HTTP_TIMEOUT_S, left))
            except Exception as exc:
                if attempt >= self.retry_attempts or not _is_retryable(exc):
                    raise
                delay = _retry_delay_ms(attempt, self.retry_base_delay_ms) / 1000.0
                if deadline is not None and time.monotonic() + delay >= deadline:
                    raise
                time.sleep(delay)
        raise AssertionError("unreachable: the loop either returns or raises")

    # --- EvalTransport protocol ---
    def create_run(
        self,
        name: str,
        dataset_name: str,
        metadata: dict | None,
        client_run_id: str | None = None,
    ) -> RunHandle:
        body: dict[str, Any] = {
            "evaluation_name": name,
            # ALWAYS sent. The backend groups runs by evaluation_key and falls back to the name
            # when it is absent -- which quietly makes the display name the identity, so a rename
            # forks the history and a Python run only groups with a TypeScript one when their
            # names match character for character. Defaulting the key to the name reproduces
            # today's grouping exactly while giving the caller something stable to pin.
            "evaluation_key": self.evaluation_key or name,
            "dataset_id": self.dataset_id,
            "candidate_version": self.candidate_version,
            "environment": self.environment,
            "scorers": self._scorer_refs(),
        }
        if self.dataset_version_id is not None:
            body["dataset_version_id"] = self.dataset_version_id
        # Idempotency key: prefer the one the caller drives with, else our own, else a FRESH one —
        # always sent, so a registration retry (after a lost response) can never create a SECOND
        # run. evaluate()/upload() always supply a client_run_id; this covers a bare create_run().
        effective_crun = client_run_id or self.client_run_id or new_run_id()
        body["client_run_id"] = effective_crun
        # Free-form user metadata only; optional on the backend, so omit when empty to
        # match its absent-or-null rules rather than sending an empty object. Clamped like every
        # other capped field: metadata is whatever the caller put there (a whole prompt, a config
        # dump), and over the cap the REGISTRATION 400s -- the run then never starts at all.
        # Scorer definitions (`scorers`) are not redacted; only the run's free-form metadata is.
        sent_metadata = _redact_metadata(metadata) if metadata else None
        if sent_metadata:
            body["metadata"] = _clamp_metadata(sent_metadata, _METADATA_MAX)
        resp = self._request_with_retry("POST", "/api/v1/public/evaluation-runs", body)
        self.run_id = resp["evaluation_run_id"]
        # Optional, absent on older/self-hosted backends. Prefer the absolute run_url
        # (resolved against the UI origin) so the link is correct even when the API and
        # UI live on different origins; keep run_path as a same-origin fallback.
        self.run_url = resp.get("run_url")
        self.run_path = resp.get("run_path")
        return RunHandle(name=name, dataset_name=dataset_name, metadata=metadata)

    def _scorer_refs(self) -> list[dict[str, Any]]:
        """Scorer descriptors for run registration. Prefers rich specs (value_type/
        direction/threshold, forward-compatible) and falls back to name/version. The
        backend requires a non-empty version string, so unversioned scorers use the
        sentinel; optional metadata fields are omitted when unknown."""
        if self.scorer_specs:
            refs = []
            for spec in self.scorer_specs:
                ref: dict[str, Any] = {
                    "name": spec["name"],
                    "version": spec.get("version") or _UNVERSIONED_SCORER,
                }
                # Comparison metadata + the read-only definition (scorer_type + type-specific
                # fields). Absent fields are omitted, never null-filled.
                for k in (
                    "key",
                    "scorer_type",
                    "value_type",
                    "direction",
                    "threshold",
                    "output_type",
                    "description",
                    "metadata",
                    "required_inputs",
                    "language",
                    "source",
                    "model",
                    "messages",
                ):
                    if spec.get(k) is not None:
                        ref[k] = spec[k]
                # Contract-capped fields on the definition: a long captured source or a fat
                # metadata blob must not 400 the whole registration.
                if "source" in ref:
                    ref["source"] = _clamp(ref["source"], _SCORER_SOURCE_MAX)
                if "metadata" in ref:
                    ref["metadata"] = _clamp_metadata(ref["metadata"], _METADATA_MAX)
                refs.append(ref)
            return refs
        return [{"name": n, "version": _UNVERSIONED_SCORER} for n in self.scorer_names]

    def register_item(self, run: RunHandle, case: EvalCase) -> None:
        # The item->trace link is folded into the result upsert (contract), so no-op.
        return None

    def record_item_result(self, run: RunHandle, item_result: EvalItemResult) -> None:
        # A NaN/Infinity score is a scorer failure discovered at serialization time (see
        # _scores_payload), so it errors the case exactly like a raised scorer would.
        non_finite = sum(1 for s in item_result.scores if _is_non_finite(s.value))
        status = "errored" if non_finite else _case_status(item_result)
        body = {
            "test_case_id": item_result.case_id,
            "trace_id": item_result.trace_id,
            # The backend validates these as strings (z.string()); serialize
            # non-string values (dicts/numbers) to JSON text. `input` is a
            # REQUIRED string (not nullable) -> coerce a missing input to "".
            "input": _as_text(item_result.input) or "",
            "expected_output": _as_text(item_result.expected),
            "candidate_output": _as_text(item_result.output),
            "status": status,
            "task_error": item_result.error,
            # Total wall-clock for this case (task + its scorers); nonneg int ms, null
            # when unknown. Run duration is NOT summed from cases (they run concurrently).
            "duration_ms": _duration_ms(item_result.duration_ms),
            "scores": [_clamp_text(_redact_text(s)) for s in self._scores_payload(item_result)],
        }
        body = _clamp_text(_redact_text(body))
        body["input"] = body["input"] or ""  # required string; redact may have removed it
        self._request("POST", f"/api/v1/public/evaluation-runs/{self.run_id}/results", body)
        # Record this case's contribution only AFTER the upsert persisted, keyed by id so a
        # retry or repeated upload replaces (not adds to) the completion aggregate. A case
        # that produced at least one score (and no task error) counts toward scored_count;
        # the SDK derives no case-level pass/fail (every score carries its own `passed`).
        with self._contrib_lock:
            self._contrib[item_result.case_id] = (
                item_result.error is not None,
                len(item_result.scorer_errors) + non_finite,
                item_result.error is None and len(item_result.scores) > non_finite,
            )

    def record_scores(self, run: RunHandle, case_id: str, scores: list[Score]) -> None:
        # Already sent inside record_item_result (which carries the full item).
        return None

    def _resolved_scorer_manifest(self, emitted: dict[str, list[str]]) -> list[dict]:
        """The registration scorer refs augmented with the metrics each DEFINITION actually emitted
        during the run. The platform keys a metric's policy on the EMITTED-metric name, so a
        definition whose function name differs from its emitted metric (``grade`` -> ``quality``)
        must declare that ownership here or the platform can't resolve the metric's threshold/
        direction. Each emitted metric carries the definition's declared policy (a scorer's
        declaration governs whatever metric it emits). Rebuilt from the SAME refs registration sent,
        so completion merges by definition name without dropping the definition's detail."""
        out: list[dict] = []
        # metric name -> the definitions that contributed it, for the uniqueness check below.
        contributors: dict[str, list[str]] = {}
        for ref in self._scorer_refs():
            metrics = emitted.get(ref["name"])
            if metrics:
                policy = {
                    k: ref[k]
                    for k in ("value_type", "direction", "threshold")
                    if ref.get(k) is not None
                }
                ref = {**ref, "emitted_metrics": [{"name": m, **policy} for m in metrics]}
                for m in metrics:
                    contributors.setdefault(m, []).append(ref["name"])
            out.append(ref)
        _warn_on_metric_name_collisions(contributors)
        return out

    def finish_run(
        self,
        run: RunHandle,
        status: str | None = None,
        emitted_metrics: dict[str, list[str]] | None = None,
        timeout: float | None = None,
    ) -> UploadState:
        # ``timeout`` (seconds) bounds closing the run, retries included: a cancelled run is closed
        # within the time it has left to be saved. None leaves the usual attempts and timeouts.
        deadline = None if timeout is None else time.monotonic() + timeout
        # Pure reporter: the engine passes the terminal ``status`` (else derived from error counts).
        # Derive the aggregate from the per-case map so the totals always match the DISTINCT cases
        # actually persisted (no inflation from retries/replays).
        with self._contrib_lock:
            contrib = list(self._contrib.values())
        task_errors = sum(1 for task_error, _, _ in contrib if task_error)
        scorer_errors = sum(n for _, n, _ in contrib)
        scored = sum(1 for _, _, was_scored in contrib if was_scored)
        effective = status or (
            "completed_with_errors" if (task_errors or scorer_errors) else "completed"
        )
        body: dict[str, Any] = {
            "status": effective,
            "scored_count": scored,
            "task_error_count": task_errors,
            "scorer_error_count": scorer_errors,
        }
        # The RESOLVED scorer->emitted-metric manifest, discovered during execution. The platform
        # merges it (by definition name) into the stored manifest so each emitted metric's policy is
        # keyed on the metric name for reconciliation, read-back, and comparison. Additive.
        if emitted_metrics:
            manifest = self._resolved_scorer_manifest(emitted_metrics)
            if manifest:
                body["scorers"] = manifest
        self._request_with_retry(
            "POST",
            f"/api/v1/public/evaluation-runs/{self.run_id}/complete",
            body,
            deadline=deadline,
        )
        # Join the backend's UI-relative run path with our host to form a clickable
        # link; None when the backend did not return one (older/self-hosted).
        # Prefer the backend's absolute run_url; fall back to host_url + run_path for a
        # control plane that predates run_url (keeps the same-origin behavior).
        url = self.run_url or (f"{self.host_url}{self.run_path}" if self.run_path else None)
        return UploadState(status="uploaded", dashboard_url=url)

    def publish_dataset(self, dataset_name: str, item_count: int) -> PublishResult:
        # Datasets are server/UI-owned; the SDK cannot create them. Stay local-only.
        return PublishResult(status="local_only", dataset_name=dataset_name, item_count=item_count)

    # --- mapping helpers ---
    def _scores_payload(self, item_result: EvalItemResult) -> list[dict]:
        payload: list[dict] = []
        for s in item_result.scores:
            # Declared version when present; sentinel where the backend requires a string.
            entry: dict[str, Any] = {
                "scorer_name": s.name,
                "scorer_version": s.version or _UNVERSIONED_SCORER,
            }
            v = s.value
            if _is_non_finite(v):
                # NaN/Infinity is not a JSON number. Emitted raw, Python writes a bare NaN token
                # that the backend's JSON.parse rejects (400ing the whole run) while JavaScript
                # writes null (a silently fabricated empty score that poisons the aggregate mean).
                # Both SDKs report it as what it is: the scorer failed to produce a value.
                entry["error"] = _non_finite_error(s.name, v)
                payload.append(entry)
                continue
            if isinstance(v, bool):
                entry["bool_value"] = v
            elif isinstance(v, (int, float)):
                entry["numeric_value"] = float(v)
            else:
                entry["string_value"] = str(v)
            if s.comment is not None:
                entry["explanation"] = s.comment
            passed = self._score_passed(s, single_emission=len(item_result.scores) == 1)
            if passed is not None:
                entry["passed"] = passed
            payload.append(entry)
        # A failing scorer is a score with an error and null value (never 0). Use the scorer's
        # DECLARED version (from the manifest) so an errored versioned scorer isn't misattributed
        # to 'unversioned'.
        for name, msg in item_result.scorer_errors.items():
            payload.append(
                {
                    "scorer_name": name,
                    "scorer_version": self._declared_version(name),
                    "error": msg,
                }
            )
        return payload

    def _declared_version(self, name: str) -> str:
        """Declared manifest version for a scorer name, or the sentinel when none was declared."""
        for spec in self.scorer_specs or []:
            if spec.get("name") == name:
                return spec.get("version") or _UNVERSIONED_SCORER
        return _UNVERSIONED_SCORER

    def _score_policy(
        self, name: str | None, *, single_emission: bool
    ) -> tuple[float | None, str] | None:
        """(threshold, direction) for ONE emitted metric, or None when it can't be resolved
        without guessing. A single scorer that emitted a SINGLE metric owns it even when the
        function name differs from the emitted Score name (name-agnostic). The moment that
        scorer emits a metric MAP, its one declared threshold cannot own every metric, so the
        emitted name must match the declaration -- otherwise a `{threshold: 0.9}` scorer would
        stamp `passed` on an unrelated `latency_ms: 120`. With multiple scorers the same
        name-match rule applies. An unmatched metric returns None so the platform is told
        'unknown', never a fabricated pass/fail."""
        specs = self.scorer_specs or []
        owner = (
            specs[0]
            if len(specs) == 1 and single_emission
            else next((s for s in specs if s.get("name") == name), None)
        )
        if owner is None:
            return None
        # RAW declared threshold (may be None): a numeric metric with no declared threshold is
        # scored but gets no fabricated pass/fail. Direction still defaults for a declared metric.
        threshold = owner.get("threshold")
        direction = owner.get("direction")
        return (threshold, str(direction) if direction is not None else "higher_is_better")

    def _score_passed(self, score: Score, *, single_emission: bool = True) -> bool | None:
        """SDK-computed pass/fail for one emitted metric, derived at serialization time and never
        stored on the Score. Boolean: true = pass. Numeric: compared against the OWNING scorer's
        threshold+direction (the same policy that decides the case status, so a single scorer's
        main score and its per-score `passed` always agree). Categorical values, a 'none'-direction
        metric, or a numeric metric whose policy can't be resolved have no pass/fail -> None (the
        SDK does not guess; the platform stores null)."""
        v = score.value
        if isinstance(v, bool):
            return v
        n = _numeric_score(v)
        if n is None:
            return None
        policy = self._score_policy(score.name, single_emission=single_emission)
        if policy is None:
            return None
        threshold, direction = policy
        if threshold is None or direction == "none":
            return (
                None  # no declared threshold (or no ordering) -> scored, but no fabricated verdict
            )
        if direction == "lower_is_better":
            return n <= threshold
        return n >= threshold  # higher_is_better (the default)


def _recovered_key(name: str, dataset_id: str | None) -> str | None:
    """The dataset's authoring key, when it can be PROVEN from what the platform returned.

    Only used for datasets that predate the ``key`` contract (or were authored in the UI), whose
    responses carry no key: it is then recoverable exactly when the display name still hashes to
    the dataset id (the default ``key = name`` case). A dataset published under an explicit key,
    or renamed since, is not recoverable this way -- and guessing would hand every subsequently
    added case a divergent id, so the caller falls back to the dataset id (unambiguous and
    stable) instead of a plausible lie.
    """
    if dataset_id and stable_dataset_id(name) == dataset_id:
        return name
    return None


def _dataset_from_version(
    snapshot: dict, name: str, key: str | None = None, description: str | None = None
) -> Dataset:
    """Build a local Dataset pinned to the exact version described by ``snapshot``.

    ``key`` is the key the platform echoed for the dataset. It is the authoritative one -- taken
    verbatim, never re-derived -- so a case added to the pulled dataset gets the same id as one
    authored locally, even under a display name that is not the key. Only when the platform
    echoes no key does the name-hash heuristic run.
    """
    dataset_id = snapshot.get("dataset_id")
    key = key or snapshot.get("key") or _recovered_key(name, dataset_id) or dataset_id
    ds = Dataset(name=name, description=description or snapshot.get("description"), key=key)
    ds.dataset_id = dataset_id  # type: ignore[assignment]
    ds.dataset_version_id = snapshot.get("dataset_version_id")
    for item in snapshot.get("items", []):
        # Native JSON at the HTTP boundary: the backend already JSON-decodes
        # input/expected before returning them, so the SDK takes the values as-is.
        # Re-decoding here would double-decode a genuine JSON-looking string.
        ds.upsert(
            EvalCase(
                id=item["test_case_id"],
                input=item["input"],
                expected=item.get("expected"),
                metadata=item.get("metadata"),
                source_trace_id=item.get("source_trace_id"),
                source_span_id=item.get("source_span_id"),
            )
        )
    return ds


def pull_dataset(
    dataset_id: str,
    *,
    version_id: str | None = None,
    api_key: str | None = None,
    host_url: str | None = None,
) -> Dataset:
    """Fetch a platform dataset into a local :class:`Dataset`.

    Pull data, not runs: reproduce a run by pulling its ``dataset_version_id`` (see
    :func:`pull_dataset_version`) -- there is no ``pull_run``.

    Without ``version_id`` the dataset's CURRENT version is pulled. With ``version_id``
    that EXACT immutable version is pulled and validated to belong to ``dataset_id`` --
    the current version is never silently substituted, so a run can reproduce the precise
    version it recorded. The returned Dataset carries ``dataset_id`` / ``dataset_version_id``.
    """
    key, host = _resolve_credentials(api_key, host_url)
    if not key:
        raise ValueError(
            "pull_dataset needs an API key (initialize traceroot or pass api_key=...)."
        )
    host = host.rstrip("/")

    meta = _http_get_json(f"{host}/api/v1/public/datasets/{quote(dataset_id, safe='')}", key)
    name = meta.get("name", dataset_id)
    if version_id is None:
        # A dataset with no published version yet has no current version to substitute; without
        # this guard a None version_id reaches pull_dataset_version and fails obscurely (a bad URL
        # / TypeError) instead of saying what is actually wrong.
        version_id = meta.get("current_dataset_version_id")
    if version_id is None:
        raise ValueError(
            f"dataset {dataset_id!r} has no published version to pull; publish one first "
            "(evaluate() or Dataset.push())."
        )
    return pull_dataset_version(
        version_id,
        dataset_id=dataset_id,
        name=name,
        # The dataset response echoes the authoring key + description (null for datasets that
        # predate the contract or were authored in the UI); the version endpoint carries neither,
        # so thread them through -- otherwise a pull -> edit -> push blanks the server description.
        key=meta.get("key"),
        description=meta.get("description"),
        api_key=key,
        host_url=host,
    )


def pull_dataset_version(
    version_id: str,
    *,
    dataset_id: str | None = None,
    name: str | None = None,
    key: str | None = None,
    description: str | None = None,
    api_key: str | None = None,
    host_url: str | None = None,
) -> Dataset:
    """Fetch one EXACT immutable dataset version by its id.

    Pull data, not runs: this is how you reproduce a run -- pass the run's
    ``dataset_version_id`` to get the exact cases it scored, then supply your own task +
    scorers. There is no ``pull_run`` (a run is task + scorers + data; only the data is
    on the platform).

    When ``dataset_id`` is supplied, the returned version is validated to belong to it
    (a mismatch raises ``ValueError`` rather than silently returning the wrong data).
    A missing version surfaces the backend's 404 as a clear error.

    ``key`` is the dataset's authoring key as echoed by the platform (``pull_dataset`` passes it
    through); pass it when pulling a bare version id whose dataset key you already know, so cases
    added to the result get ids that converge with local authoring.
    """
    token, host = _resolve_credentials(api_key, host_url)
    if not token:
        raise ValueError(
            "pull_dataset_version needs an API key (initialize traceroot or pass api_key=...)."
        )
    host = host.rstrip("/")

    try:
        snapshot = _http_get_json(
            f"{host}/api/v1/public/dataset-versions/{quote(version_id, safe='')}", token
        )
    except RuntimeError as exc:
        if " HTTP 404:" in str(exc):
            raise ValueError(f"dataset version {version_id!r} not found") from exc
        raise

    returned_dataset_id = snapshot.get("dataset_id")
    if dataset_id is not None and returned_dataset_id not in (None, dataset_id):
        raise ValueError(
            f"dataset version {version_id!r} belongs to dataset {returned_dataset_id!r}, "
            f"not {dataset_id!r}"
        )
    ds = _dataset_from_version(
        snapshot, name or returned_dataset_id or dataset_id or version_id, key, description
    )
    # Pin ids even if the snapshot omitted them.
    ds.dataset_version_id = ds.dataset_version_id or version_id
    ds.dataset_id = ds.dataset_id or dataset_id  # type: ignore[assignment]
    # A freshly pulled dataset IS its pinned version; remember that, so a later mutation is
    # detectable and ``evaluate()`` republishes instead of reporting the version it left behind.
    remember_pinned_content(ds)
    return ds
