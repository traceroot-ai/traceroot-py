"""LLM usage in the runner: a cancelled run's total, the events and artifacts that carry
usage, and the runner end to end in a child process, local and capture-off."""

import json
import os
import subprocess
import sys
import threading
import time
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.eval.usage_helpers import (
    COMPLETION,
    PROMPT,
    _assert_coverage_invariant,
    _bucket,
    _call,
    _covered,
)
from traceroot.eval import Dataset, EvalRunResult, Evaluation, usage
from traceroot.eval.results import EvalItemResult, RunDatasetRef, UploadState
from traceroot.eval.runner import (
    Emitter,
    _CancelledError,
    _case_metadata,
    _run_one,
    write_artifacts,
)


# =============================================================================
# Events and artifacts
# =============================================================================
def _result(item_usage, run_usage):
    item = EvalItemResult(
        case_id="a",
        input=1,
        output=1,
        expected=1,
        scores=[],
        scorer_errors={},
        error=None,
        trace_id=None,
        duration_ms=1.0,
        usage=item_usage,
    )
    return EvalRunResult(
        name="u",
        item_results=[item],
        score_summary={},
        upload_state=UploadState(),
        local_run_id="run_1",
        dataset=RunDatasetRef(dataset_id="ds", revision="r", dataset_version_id=None, case_count=1),
        usage=run_usage,
    )


class TestCancelledRun:
    def test_run_usage_follows_the_local_setting_the_engine_ran_with(self, tmp_path, monkeypatch):
        # A reported runner run of an Evaluation declared local=True runs the engine locally. Here
        # capture is visible only to an exporting run, so the engine records each case's usage as
        # not captured, and the cancelled run's total must say the same rather than 0 calls.
        monkeypatch.setattr(usage, "capture_active", lambda local: not local)
        calls = {"n": 0}

        async def task(x):
            calls["n"] += 1
            if calls["n"] == 2:  # Ctrl+C arrives after the first case finished
                raise KeyboardInterrupt()
            return x

        ds = Dataset("u")
        for i in range(3):
            ds.add(input=i, id=f"c{i}", expected=i)
        evaluation = Evaluation(
            name="u", dataset=ds, task=task, scorers=[lambda ctx: 1.0], local=True
        )
        events = []
        with pytest.raises(_CancelledError):
            _run_one(
                evaluation,
                {"reporting": True, "out_dir": str(tmp_path), "max_concurrency": 1},
                Emitter(lambda line: events.append(json.loads(line))),
            )

        done = next(e for e in events if e["type"] == "evaluation_completed")
        assert done["status"] == "incomplete"
        assert [e["usage"] for e in events if e["type"] == "case_completed"] == [None]
        assert done["usage"] is None
        assert json.loads(Path(done["artifact"]["run"]).read_text())["usage"] is None


class TestArtifacts:
    def test_case_line_case_metadata_and_run_doc_carry_usage(self, tmp_path):
        case_usage = {"task": usage.bucket_of([_call(**{PROMPT: 2})]), "scorers": _bucket()}
        result = _result(case_usage, usage.sum_usage([case_usage]))
        run_path, cases_path = tmp_path / "run.json", tmp_path / "run.cases.jsonl"
        write_artifacts(
            result,
            run_path,
            cases_path,
            status="completed",
            run_mode="full",
            is_final=True,
            sample_count=None,
            sample_seed=None,
            candidate_version=None,
        )
        run_doc = json.loads(run_path.read_text())
        line = json.loads(cases_path.read_text().splitlines()[0])
        assert line["usage"] == case_usage
        assert run_doc["cases"][0]["usage"] == case_usage
        assert run_doc["usage"] == usage.sum_usage([case_usage])
        assert _case_metadata(result.item_results[0], _policy())["usage"] == case_usage

    def test_capture_off_writes_null_usage(self, tmp_path):
        run_path, cases_path = tmp_path / "run.json", tmp_path / "run.cases.jsonl"
        write_artifacts(
            _result(None, None),
            run_path,
            cases_path,
            status="completed",
            run_mode="full",
            is_final=True,
            sample_count=None,
            sample_seed=None,
            candidate_version=None,
        )
        assert json.loads(run_path.read_text())["usage"] is None
        assert json.loads(cases_path.read_text())["usage"] is None

    def test_an_artifact_written_before_usage_existed_reads_as_none(self):
        old = {
            "kind": "eval_run",
            "evaluation_name": "u",
            "local_run_id": "run_1",
            "cases": [{"case_id": "a", "scores": [], "scorer_errors": []}],
            "scores": {},
            "upload": {},
        }
        loaded = EvalRunResult.from_dict(old)
        assert loaded.usage is None
        assert loaded.item_results[0].usage is None
        saved_shape = _result(None, None).to_dict()
        del saved_shape["usage"]
        for item in saved_shape["item_results"]:
            del item["usage"]
        assert EvalRunResult.from_dict(saved_shape).item_results[0].usage is None

    def test_saved_result_round_trips_usage(self):
        case_usage = {"task": _bucket(llm_calls=1), "scorers": _bucket()}
        result = _result(case_usage, usage.sum_usage([case_usage]))
        loaded = EvalRunResult.from_dict(json.loads(json.dumps(result.to_dict())))
        assert loaded.usage == result.usage
        assert loaded.item_results[0].usage == case_usage


def _policy():
    from traceroot.eval.runner import ScorePolicy

    return ScorePolicy(None)


# =============================================================================
# The runner end to end, in a child process (instrumentation and the global tracer provider are
# process-wide), against in-process fake servers on 127.0.0.1
# =============================================================================
class _Server:
    """A loopback HTTP server that records every request and its header names, and answers with
    ``respond``."""

    def __init__(self, respond):
        self.requests = []
        self.header_names = []
        server = self

        class Handler(BaseHTTPRequestHandler):
            def _handle(self):
                body = self.rfile.read(int(self.headers.get("content-length") or 0))
                server.requests.append((self.command, self.path))
                server.header_names.append({name.lower() for name in self.headers})
                status, payload = respond(self.path, body)
                data = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            # http.server dispatches on these names.
            do_GET = do_POST = do_PUT = do_PATCH = do_DELETE = do_CONNECT = _handle  # noqa: N815

            def log_message(self, *args):
                pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


JUDGE_MODEL = "claude-judge-test"
JUDGE_USAGE = (40, 1, 0, 0)


def _messages_api(path, body):
    """A fake Anthropic Messages API. A task's prompt "usage I O R W" picks the usage the reply
    reports (input, output, cache read, cache write); the judge model always reports JUDGE_USAGE."""
    request = json.loads(body)
    if request["model"] == JUDGE_MODEL:
        text, counts = "1", JUDGE_USAGE
    else:
        text = "ok"
        counts = tuple(int(n) for n in request["messages"][-1]["content"].split()[1:])
    time.sleep(0.05)  # keep concurrent cases' calls overlapping
    inp, out, cache_read, cache_write = counts
    return 200, {
        "id": "msg_test",
        "type": "message",
        "role": "assistant",
        "model": request["model"],
        "content": [{"type": "text", "text": text}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {
            "input_tokens": inp,
            "output_tokens": out,
            "cache_read_input_tokens": cache_read,
            "cache_creation_input_tokens": cache_write,
        },
    }


EVAL_MODULE = """
import os
import signal
import time

import anthropic

import traceroot
from traceroot import Dataset, Evaluation
from traceroot.eval import llm_judge

{app}

traceroot.initialize(
    api_key="tr-test-key",
    host_url={traceroot_url!r},
    git_repo="test/repo",
    git_ref="test",
    integrations=[traceroot.Integration.ANTHROPIC],
    {extra}
)


def task(x):
    app_call(x)
    client = anthropic.Anthropic(api_key="test-key", base_url={llm_url!r})
    for prompt in x["calls"]:
        client.messages.create(
            model="claude-task-test",
            max_tokens=16,
            messages=[{{"role": "user", "content": prompt}}],
        )
    if x.get("fail"):
        raise RuntimeError("task failed after its calls")
    if x.get("stuck"):
        os.kill(os.getpid(), signal.SIGINT)  # Ctrl+C, while this worker thread can't be stopped
        time.sleep(60)
    return "done"


judge = llm_judge(
    name="judge",
    model={judge_model!r},
    messages=[{{"role": "user", "content": "Score {{{{output}}}} from 0 to 1."}}],
)

ds = Dataset("usage")
ds.add(input={{"calls": ["usage 11 7 0 0"]}}, id="a")
ds.add(input={{"calls": ["usage 5 3 2 1", "usage 13 2 0 0"]}}, id="b")
ds.add(input={{"calls": ["usage 17 4 0 0"], "fail": True}}, id="c")
if {interrupted}:
    ds.add(input={{"calls": ["usage 19 6 0 0"], "stuck": True}}, id="stuck")

usage_eval = Evaluation(name="usage", dataset=ds, task=task, scorers=[judge])
"""


# An app's own OpenTelemetry pipeline: tracer, logger and meter providers whose exporters write what
# they receive to RECEIVED. Each _APPS entry defines ``app(x)``, run at the start of each task with the
# case's input.
_APP_PIPELINE = """
import json as _json

from opentelemetry import context as _context
from opentelemetry._logs import LogRecord, get_logger, set_logger_provider
from opentelemetry.metrics import get_meter, set_meter_provider
from opentelemetry.sdk._logs import LoggerProvider
from opentelemetry.sdk._logs.export import (
    LogRecordExporter,
    LogRecordExportResult,
    SimpleLogRecordProcessor,
)
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor, SpanExporter, SpanExportResult

_readers = []


def _received(kind, row):
    with open(RECEIVED, "a") as f:
        f.write(_json.dumps({"kind": kind, **row}) + "\\n")


class _Spans(SpanExporter):
    def export(self, spans):
        for span in spans:
            _received("span", {"name": span.name, "attributes": dict(span.attributes)})
        return SpanExportResult.SUCCESS


class _Logs(LogRecordExporter):
    def export(self, batch):
        for log in batch:
            _received("log", {"body": getattr(log, "log_record", log).body})
        return LogRecordExportResult.SUCCESS

    def shutdown(self):
        pass

    def force_flush(self, timeout_millis=30000):
        return True


def make_tracers():
    tracers = TracerProvider()
    tracers.add_span_processor(SimpleSpanProcessor(_Spans()))
    return tracers


def make_loggers():
    loggers = LoggerProvider()
    loggers.add_log_record_processor(SimpleLogRecordProcessor(_Logs()))
    return loggers


def make_meters():
    reader = InMemoryMetricReader()
    _readers.append(reader)
    return MeterProvider(metric_readers=[reader])


def suppressed():
    return _context.get_value(_context._SUPPRESS_INSTRUMENTATION_KEY)


def app_call(x):
    app(_json.dumps(x))
    for reader in _readers:
        data = reader.get_metrics_data()
        for resource in data.resource_metrics if data else ():
            for scope in resource.scope_metrics:
                for metric in scope.metrics:
                    _received("measured", {"name": metric.name})
"""

_APPS = {
    # The app writes its own spans, logs and measurements, none of which tracing suppression stops.
    "hand_written": """
tracers, loggers, meters = make_tracers(), make_loggers(), make_meters()


def app(text):
    with tracers.get_tracer("app").start_as_current_span("app", attributes={"input.value": text}):
        loggers.get_logger("app").emit(LogRecord(body=text))
        meters.get_meter("app").create_counter("calls").add(1)
""",
    # An instrumentor that reads the flag and starts its spans on a tracer named after no module of
    # its own, as Laminar's do.
    "tracer_named_outside_its_package": """
tracer = make_tracers().get_tracer("fakelmnr.tracer")


def app(text):
    if suppressed():
        return
    with tracer.start_as_current_span("anthropic.chat", attributes={"input.value": text}):
        pass
""",
    # An instrumentor that reads the flag and records each call as a log event and a measurement,
    # as Traceloop's OpenAI instrumentor does: with the providers it was given, or the global ones.
    "events_and_metrics_passed_in": """
logger = get_logger("fake_events", logger_provider=make_loggers())
calls = get_meter("fake_events", meter_provider=make_meters()).create_histogram("duration")


def app(text):
    if suppressed():
        return
    logger.emit(LogRecord(event_name="gen_ai.user.message", body={"content": text}))
    calls.record(1)
""",
    "events_and_metrics_global": """
set_logger_provider(make_loggers())
set_meter_provider(make_meters())
logger = get_logger("fake_events")
calls = get_meter("fake_events").create_histogram("duration")


def app(text):
    if suppressed():
        return
    logger.emit(LogRecord(event_name="gen_ai.user.message", body={"content": text}))
    calls.record(1)
""",
    # Providers made as the app loads, with nowhere to export until the task gives them somewhere.
    "given_an_exporter_in_the_task": """
import threading

tracers, loggers, meters = TracerProvider(), LoggerProvider(), MeterProvider()
TracerProvider()  # made and dropped, as some libraries do: its exit hook keeps it alive


setting_up = threading.Lock()


def app(text):
    with setting_up:  # cases run concurrently
        if not _readers:
            tracers.add_span_processor(SimpleSpanProcessor(_Spans()))
            loggers.add_log_record_processor(SimpleLogRecordProcessor(_Logs()))
            _readers.append(InMemoryMetricReader())
            meters.add_metric_reader(_readers[0])
    with tracers.get_tracer("app").start_as_current_span("app", attributes={"input.value": text}):
        loggers.get_logger("app").emit(LogRecord(body=text))
        meters.get_meter("app").create_counter("calls").add(1)
""",
    # A tracing library set up on first use, inside the task, that adds its exporter to the global
    # provider when that is an SDK one. In a local run that is the capture provider.
    "exporter_added_to_the_global_provider": """
import threading

from opentelemetry import trace as _trace

added, setting_up = [], threading.Lock()


def app(text):
    with setting_up:  # cases run concurrently
        if not added:
            current = _trace.get_tracer_provider()
            if isinstance(current, TracerProvider):
                current.add_span_processor(SimpleSpanProcessor(_Spans()))
                _received("added to the global provider", {})
            else:
                _trace.set_tracer_provider(make_tracers())
            added.append(current)
""",
    # An app that sets up its pipeline on first use, inside the task, with both kinds of code.
    "made_in_the_task": """
pipeline = []


def app(text):
    if not pipeline:
        pipeline.append((make_tracers(), make_loggers(), make_meters()))
    tracers, loggers, meters = pipeline[0]
    with tracers.get_tracer("app").start_as_current_span("app", attributes={"input.value": text}):
        loggers.get_logger("app").emit(LogRecord(body=text))
        meters.get_meter("app").create_counter("calls").add(1)
    if not suppressed():
        with tracers.get_tracer("fakelmnr.tracer").start_as_current_span("anthropic.chat"):
            pass
""",
}


def _run_runner(tmp_path, extra="", interrupted=False, app=None):
    """Run the runner on EVAL_MODULE. ``interrupted`` adds a last case, run once the others have
    completed, that gets a Ctrl+C after its call. ``app`` is the code of an app with an
    OpenTelemetry pipeline of its own (see _APPS), set up before ``traceroot.initialize()`` and
    called at the start of each task."""
    received = tmp_path / "app-received.ndjson"
    llm = _Server(_messages_api)
    sink = _Server(lambda path, body: (200, {}))  # traceroot, and any host but loopback
    try:
        evals = tmp_path / "evals"
        evals.mkdir()
        (evals / "usage_eval.py").write_text(
            EVAL_MODULE.format(
                traceroot_url=sink.url,
                llm_url=llm.url,
                judge_model=JUDGE_MODEL,
                extra=extra,
                interrupted=interrupted,
                app=_APP_PIPELINE.replace("RECEIVED", repr(str(received))) + _APPS[app]
                if app
                else "def app_call(x):\n    pass",
            )
        )
        events_path = tmp_path / "events.ndjson"
        options = {"out_dir": str(tmp_path / "runs")}
        if interrupted:
            options["max_concurrency"] = 1
        env = {
            k: v
            for k, v in os.environ.items()
            if not k.startswith(("TRACEROOT_", "ANTHROPIC_", "OPENAI_", "OTEL_", "OPENINFERENCE_"))
            and k.lower() not in ("http_proxy", "https_proxy", "all_proxy", "no_proxy")
        }
        env.update(
            {
                "TRACEROOT_EVAL_EVENT_FILE": str(events_path),
                "TRACEROOT_EVAL_OPTIONS": json.dumps(options),
                "TRACEROOT_API_KEY": "tr-test-key",
                "TRACEROOT_HOST_URL": sink.url,
                # The judge's default client reads these.
                "ANTHROPIC_API_KEY": "test-key",
                "ANTHROPIC_BASE_URL": llm.url,
                # Anything bound for a host other than loopback is sent to the sink instead.
                "HTTP_PROXY": sink.url,
                "HTTPS_PROXY": sink.url,
                "ALL_PROXY": sink.url,
                "NO_PROXY": "127.0.0.1,localhost",
            }
        )
        proc = subprocess.run(
            [sys.executable, "-m", "traceroot.eval.runner", str(evals)],
            env=env,
            capture_output=True,
            text=True,
            timeout=40 if interrupted else 120,
        )
        assert proc.returncode == (130 if interrupted else 0), proc.stdout + proc.stderr
        events = [json.loads(line) for line in events_path.read_text().splitlines()]
        assert not [e for e in events if e["type"] == "fatal"], events
        done = next(e for e in events if e["type"] == "evaluation_completed")
        run_doc = json.loads(Path(done["artifact"]["run"]).read_text())
        lines = [json.loads(x) for x in Path(done["artifact"]["cases"]).read_text().splitlines()]
        return SimpleNamespace(
            events=events,
            done=done,
            run_doc=run_doc,
            lines={line["case_id"]: line for line in lines},
            llm_requests=list(llm.requests),
            llm_headers=list(llm.header_names),
            sink_requests=list(sink.requests),
            app_received=[json.loads(x) for x in received.read_text().splitlines()]
            if received.exists()
            else [],
        )
    finally:
        llm.close()
        sink.close()


def _anthropic_bucket(*calls):
    """The bucket for replies reporting (input, output, cache read, cache write). The Anthropic
    integration reports cache reads and writes as part of the prompt count, as the API bills them,
    and leaves a zero cache count off."""
    rows = []
    for inp, out, cache_read, cache_write in calls:
        prompt = inp + cache_read + cache_write
        attrs = {PROMPT: prompt, COMPLETION: out, "llm.token_count.total": prompt + out}
        if cache_read:
            attrs["llm.token_count.prompt_details.cache_read"] = cache_read
        if cache_write:
            attrs["llm.token_count.prompt_details.cache_write"] = cache_write
        rows.append(usage.read_call(attrs))
    return usage.bucket_of(rows)


@pytest.mark.skipif(sys.platform == "win32", reason="loopback server + child process")
class TestRunnerEndToEnd:
    def test_local_run_records_each_cases_usage_and_sends_nothing(self, tmp_path):
        out = _run_runner(tmp_path)

        expected = {
            "a": {
                "task": _anthropic_bucket((11, 7, 0, 0)),
                "scorers": _anthropic_bucket(JUDGE_USAGE),
            },
            "b": {
                "task": _anthropic_bucket((5, 3, 2, 1), (13, 2, 0, 0)),
                "scorers": _anthropic_bucket(JUDGE_USAGE),
            },
            # The task raised after its call: the call still counts; no scorer ran.
            "c": {"task": _anthropic_bucket((17, 4, 0, 0)), "scorers": usage.empty_bucket()},
        }
        assert expected["b"]["task"] == _bucket(
            llm_calls=2,
            **_covered(2, input_tokens=21, output_tokens=5, total_tokens=26),
            **_covered(1, cache_read_tokens=2, cache_write_tokens=1),
        )
        for case_id, case_usage in expected.items():
            assert out.lines[case_id]["usage"] == case_usage, case_id
        run_cases = {c["case_id"]: c for c in out.run_doc["cases"]}
        completed = {e["case_id"]: e for e in out.events if e["type"] == "case_completed"}
        for case_id, case_usage in expected.items():
            assert run_cases[case_id]["usage"] == case_usage
            assert completed[case_id]["usage"] == case_usage
        run_usage = usage.sum_usage(expected.values())
        assert run_usage["task"]["llm_calls"] == 4
        assert run_usage["scorers"]["input_tokens"] == 80
        assert out.run_doc["usage"] == run_usage
        assert out.done["usage"] == run_usage
        for written in [out.run_doc["usage"], *(line["usage"] for line in out.lines.values())]:
            _assert_coverage_invariant(written["task"])
            _assert_coverage_invariant(written["scorers"])

        # 4 task calls + 2 judge calls reached the model server; nothing reached traceroot or any
        # other host.
        assert len(out.llm_requests) == 6
        assert out.sink_requests == []

    def test_an_interrupted_local_run_saves_the_usage_of_the_cases_that_completed(self, tmp_path):
        # The interrupted case's call reached the server, but the run is saved without that case, so
        # no figure includes it. The runner exits although the case's thread is still blocked.
        out = _run_runner(tmp_path, interrupted=True)

        assert out.run_doc["status"] == out.done["status"] == "incomplete"
        expected = {
            "a": _anthropic_bucket((11, 7, 0, 0)),
            "b": _anthropic_bucket((5, 3, 2, 1), (13, 2, 0, 0)),
            "c": _anthropic_bucket((17, 4, 0, 0)),
        }
        assert {i: line["usage"]["task"] for i, line in out.lines.items()} == expected
        assert out.run_doc["usage"] == out.done["usage"]
        assert out.run_doc["usage"]["task"] == _anthropic_bucket(
            (11, 7, 0, 0), (5, 3, 2, 1), (13, 2, 0, 0), (17, 4, 0, 0)
        )
        assert out.run_doc["usage"]["scorers"] == _anthropic_bucket(JUDGE_USAGE, JUDGE_USAGE)
        assert len(out.llm_requests) == 7
        assert out.sink_requests == []

    @pytest.mark.parametrize(
        ("app", "received"),
        [
            (
                "hand_written",
                {"span": 3, "span with the input": 3, "log": 3, "measured": 3},
            ),
            ("tracer_named_outside_its_package", {}),
            ("events_and_metrics_passed_in", {}),
            ("events_and_metrics_global", {}),
        ],
    )
    def test_a_local_run_beside_an_apps_own_pipeline_stays_suppressed_and_reports_null(
        self, tmp_path, app, received
    ):
        # Lifting suppression for the integrations would lift it for the app's instrumentors too, and
        # nothing can stop all they send its pipeline. So the run is left as without usage capture:
        # the app's pipeline receives what it would then, usage is "not captured", and no capture
        # provider is made the global one, whose spans would send the model a trace context.
        out = _run_runner(tmp_path, app=app)

        counts = Counter(row["kind"] for row in out.app_received)
        counts["span with the input"] = sum(
            "usage" in row["attributes"].get("input.value", "")
            for row in out.app_received
            if row["kind"] == "span"
        )
        assert +counts == received
        assert out.run_doc["usage"] is None
        assert out.done["usage"] is None
        assert all(line["usage"] is None for line in out.lines.values())
        assert len(out.llm_requests) == 6
        assert not any("traceparent" in headers for headers in out.llm_headers)
        assert out.sink_requests == []

    @pytest.mark.parametrize(
        "app, received",
        [
            ("made_in_the_task", []),
            ("given_an_exporter_in_the_task", []),
            ("exporter_added_to_the_global_provider", [{"kind": "added to the global provider"}]),
        ],
    )
    def test_a_local_run_sends_a_pipeline_the_task_sets_up_nothing(self, tmp_path, app, received):
        # No other provider that can export exists as the run starts, so it captures usage. The app
        # then sets up its pipeline in the task: new providers, an exporter for one it had, or an
        # exporter on the global provider, the capture one. Only the usage collector gets anything.
        out = _run_runner(tmp_path, app=app)

        assert out.app_received == received
        assert {i: line["usage"]["task"]["llm_calls"] for i, line in out.lines.items()} == {
            "a": 1,
            "b": 2,
            "c": 1,
        }
        assert out.run_doc["usage"]["scorers"] == _anthropic_bucket(JUDGE_USAGE, JUDGE_USAGE)
        assert len(out.llm_requests) == 6
        assert out.sink_requests == []

    def test_an_interrupted_run_whose_task_set_up_a_pipeline_saves_the_usage_it_captured(
        self, tmp_path
    ):
        # By the time of the Ctrl+C the process has a provider other than the capture one, but the
        # cases that completed were captured, and the run's usage sums them.
        out = _run_runner(tmp_path, interrupted=True, app="made_in_the_task")

        assert out.app_received == []
        assert out.run_doc["status"] == "incomplete"
        assert {i: line["usage"]["task"]["llm_calls"] for i, line in out.lines.items()} == {
            "a": 1,
            "b": 2,
            "c": 1,
        }
        assert out.run_doc["usage"] == usage.sum_usage(line["usage"] for line in out.lines.values())
        assert out.sink_requests == []

    def test_local_run_with_an_exporting_client_keeps_suppression_and_reports_null(self, tmp_path):
        # The module forces a reporting client on. The local run keeps tracing suppressed for it,
        # so its integration builds no span: usage is "not captured", and nothing is exported.
        out = _run_runner(tmp_path, extra="enabled=True,")

        assert out.run_doc["usage"] is None
        assert out.done["usage"] is None
        assert all(line["usage"] is None for line in out.lines.values())
        assert len(out.llm_requests) == 6
        assert out.sink_requests == []
