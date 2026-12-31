"""Transport seam for offline evaluation.

A narrow internal protocol for platform persistence. Evaluation is cloud-only: every
run reports to the platform through a ``PlatformTransport``. This module defines the
seam plus a recording ``FakeTransport`` for deterministic tests (a stand-in cloud
transport that records calls instead of making HTTP requests).
"""

from __future__ import annotations

import dataclasses
import inspect
from collections.abc import Callable
from typing import Any, Protocol, runtime_checkable

from traceroot.eval.results import EvalItemResult, UploadState
from traceroot.eval.types import EvalCase, Score


def _takes_parameter(fn: Callable[..., Any], name: str) -> bool:
    """Whether ``fn`` declares a parameter called ``name``. A transport method, or an override of
    one, written before an optional parameter existed doesn't, and would fail on the argument."""
    try:
        return name in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


class EvalCompletionError(RuntimeError):
    """The evaluation ran, but the run could not be finalized on the platform.

    Raised ONLY when the run itself succeeded. A completion failure never replaces the error a
    run already failed with -- that one propagates, with the completion failure attached to it as
    a note -- so the real cause is never buried under a 400 from ``/complete``. The underlying
    transport exception is kept on ``completion_error`` rather than chained, so the user sees one
    error instead of a double traceback.
    """

    def __init__(self, message: str, completion_error: BaseException) -> None:
        super().__init__(message)
        self.completion_error = completion_error


@dataclasses.dataclass
class RunHandle:
    """Opaque handle for one evaluation run, returned by ``create_run``."""

    name: str
    dataset_name: str
    metadata: dict[str, Any] | None = None


@dataclasses.dataclass
class PublishResult:
    """Result of ``Dataset.publish``."""

    status: str
    dataset_name: str
    item_count: int


@runtime_checkable
class EvalTransport(Protocol):
    """Persistence seam. Implementations must never fabricate remote URLs."""

    def create_run(
        self,
        name: str,
        dataset_name: str,
        metadata: dict[str, Any] | None,
        client_run_id: str | None = None,
    ) -> RunHandle: ...

    def register_item(self, run: RunHandle, case: EvalCase) -> None: ...

    def record_item_result(self, run: RunHandle, item_result: EvalItemResult) -> None: ...

    def record_scores(self, run: RunHandle, case_id: str, scores: list[Score]) -> None: ...

    def finish_run(
        self,
        run: RunHandle,
        status: str | None = None,
        emitted_metrics: dict[str, list[str]] | None = None,
    ) -> UploadState: ...


class FakeTransport:
    """Records every call in order for deterministic tests -- a stand-in cloud transport
    (spans export as on a reported run; no real HTTP)."""

    def __init__(self) -> None:
        self.calls: list[tuple] = []

    def create_run(
        self,
        name: str,
        dataset_name: str,
        metadata: dict[str, Any] | None,
        client_run_id: str | None = None,
    ) -> RunHandle:
        self.calls.append(("create_run", name, dataset_name, client_run_id))
        self.last_run_metadata = metadata
        return RunHandle(name=name, dataset_name=dataset_name, metadata=metadata)

    def register_item(self, run: RunHandle, case: EvalCase) -> None:
        self.calls.append(("register_item", case.id))

    def record_item_result(self, run: RunHandle, item_result: EvalItemResult) -> None:
        self.calls.append(("record_item_result", item_result.case_id))

    def record_scores(self, run: RunHandle, case_id: str, scores: list[Score]) -> None:
        self.calls.append(("record_scores", case_id))

    def finish_run(
        self,
        run: RunHandle,
        status: str | None = None,
        emitted_metrics: dict[str, list[str]] | None = None,
    ) -> UploadState:
        self.calls.append(("finish_run", status))
        self.last_emitted_metrics = emitted_metrics
        return UploadState(status="local_only", dashboard_url=None)

    def publish_dataset(self, dataset_name: str, item_count: int) -> PublishResult:
        self.calls.append(("publish_dataset", dataset_name))
        return PublishResult(status="uploaded", dataset_name=dataset_name, item_count=item_count)
