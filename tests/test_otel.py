"""Integration tests for OpenTelemetry span creation.

Tests the full trace structure using InMemorySpanExporter.
Verifies span names, types, nesting, input/output capture, and error handling.

Note: These tests verify span attributes are set correctly. The actual
HTTP transport to traceroot is handled by TracerootJSONExporter.
"""

from enum import Enum

import pytest
from opentelemetry import trace

import traceroot
from tests.utils import reset_traceroot
from traceroot import observe
from traceroot.span_attributes import SpanAttributes


def get_spans_by_name(exporter):
    """Return dict of spans keyed by name."""
    return {span.name: span for span in exporter.get_finished_spans()}


def get_span_attribute(span, key):
    """Get attribute value from span, or None if not set."""
    return span.attributes.get(key) if span.attributes else None


def test_basic_span_creation(memory_exporter):
    """Test basic span is created with correct name."""

    @observe(name="my-operation")
    def my_operation():
        return "result"

    result = my_operation()

    assert result == "result"

    spans = memory_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].name == "my-operation"


def test_span_type_attribute(memory_exporter):
    """Test span type is set correctly."""

    @observe(name="llm-call", type="llm")
    def llm_call():
        return "response"

    llm_call()

    spans = memory_exporter.get_finished_spans()
    span = spans[0]

    assert get_span_attribute(span, SpanAttributes.SPAN_TYPE) == "llm"


def test_nested_span_hierarchy(memory_exporter):
    """Test nested spans have correct parent-child relationships."""

    @observe(name="grandchild")
    def grandchild():
        return "deep"

    @observe(name="child")
    def child():
        return grandchild()

    @observe(name="parent")
    def parent():
        return child()

    result = parent()

    assert result == "deep"

    spans = memory_exporter.get_finished_spans()
    assert len(spans) == 3

    spans_by_name = get_spans_by_name(memory_exporter)

    parent_span = spans_by_name["parent"]
    child_span = spans_by_name["child"]
    grandchild_span = spans_by_name["grandchild"]

    # Parent should have no parent
    assert parent_span.parent is None

    # Child should have parent as parent
    assert child_span.parent.span_id == parent_span.context.span_id

    # Grandchild should have child as parent
    assert grandchild_span.parent.span_id == child_span.context.span_id


def test_sibling_spans(memory_exporter):
    """Test multiple children at same level."""

    @observe(name="child-a")
    def child_a():
        return "a"

    @observe(name="child-b")
    def child_b():
        return "b"

    @observe(name="parent")
    def parent():
        return child_a() + child_b()

    parent()

    spans_by_name = get_spans_by_name(memory_exporter)

    parent_span = spans_by_name["parent"]

    # Both children should have same parent
    assert spans_by_name["child-a"].parent.span_id == parent_span.context.span_id
    assert spans_by_name["child-b"].parent.span_id == parent_span.context.span_id


def test_input_capture(memory_exporter):
    """Test function arguments are captured in span attributes."""

    @observe(name="process")
    def process(text, count=1):
        return f"{text}-{count}"

    process("hello", count=5)

    spans = memory_exporter.get_finished_spans()
    span = spans[0]

    # Input should be captured in traceroot.input attribute
    input_value = get_span_attribute(span, SpanAttributes.SPAN_INPUT)
    assert input_value is not None
    assert "hello" in input_value
    assert "5" in input_value


def test_output_capture(memory_exporter):
    """Test return values are captured in span attributes."""

    @observe(name="compute")
    def compute():
        return {"answer": 42}

    compute()

    spans = memory_exporter.get_finished_spans()
    span = spans[0]

    # Output should be captured in traceroot.output attribute
    output_value = get_span_attribute(span, SpanAttributes.SPAN_OUTPUT)
    assert output_value is not None
    assert "42" in output_value


def test_output_not_wrapped_in_result_key(memory_exporter):
    """Test output is serialized directly without extra 'result' wrapper.

    This verifies the fix for the issue where output was being wrapped in
    {"result": ...} which added unnecessary nesting in the UI.
    """
    import json

    @observe(name="return-dict")
    def return_dict():
        return {"status": "success", "count": 10}

    return_dict()

    spans = memory_exporter.get_finished_spans()
    span = spans[0]

    output_value = get_span_attribute(span, SpanAttributes.SPAN_OUTPUT)
    assert output_value is not None

    # Parse the JSON output
    parsed = json.loads(output_value)

    # Output should be the dict directly, NOT wrapped in {"result": {...}}
    assert "result" not in parsed, "Output should not have a 'result' wrapper"
    assert parsed == {"status": "success", "count": 10}


def test_output_string_not_wrapped(memory_exporter):
    """Test string output is not wrapped in result key."""

    @observe(name="return-string")
    def return_string():
        return "hello world"

    return_string()

    spans = memory_exporter.get_finished_spans()
    span = spans[0]

    output_value = get_span_attribute(span, SpanAttributes.SPAN_OUTPUT)
    assert output_value is not None

    # String should be serialized directly
    assert output_value == '"hello world"' or output_value == "hello world"


def test_output_list_not_wrapped(memory_exporter):
    """Test list output is not wrapped in result key."""
    import json

    @observe(name="return-list")
    def return_list():
        return [1, 2, 3]

    return_list()

    spans = memory_exporter.get_finished_spans()
    span = spans[0]

    output_value = get_span_attribute(span, SpanAttributes.SPAN_OUTPUT)
    assert output_value is not None

    # Parse and verify it's a list directly, not wrapped
    parsed = json.loads(output_value)
    assert isinstance(parsed, list)
    assert parsed == [1, 2, 3]


def test_capture_disabled(memory_exporter):
    """Test capture_input=False and capture_output=False."""

    @observe(name="sensitive", capture_input=False, capture_output=False)
    def sensitive(password):
        return {"token": "secret"}

    result = sensitive("my-password")

    assert result == {"token": "secret"}  # Function still works

    spans = memory_exporter.get_finished_spans()
    span = spans[0]

    # Input and output should not be captured
    assert get_span_attribute(span, SpanAttributes.SPAN_INPUT) is None
    assert get_span_attribute(span, SpanAttributes.SPAN_OUTPUT) is None


def test_error_sets_span_status(memory_exporter):
    """Test exceptions set span status to ERROR."""
    from opentelemetry.trace import StatusCode

    @observe(name="failing")
    def failing(x):
        raise ValueError(f"Bad value: {x}")

    with pytest.raises(ValueError, match="Bad value: 42"):
        failing(42)

    spans = memory_exporter.get_finished_spans()
    span = spans[0]

    assert span.name == "failing"
    assert span.status.status_code == StatusCode.ERROR


def test_metadata_and_tags(memory_exporter):
    """Test metadata and tags are captured in attributes."""
    import json

    @observe(
        name="tagged-op",
        metadata={"version": "1.0", "env": "test"},
        tags=["production", "critical"],
    )
    def tagged_op():
        return "done"

    tagged_op()

    spans = memory_exporter.get_finished_spans()
    span = spans[0]

    # Check tags are set
    tags = get_span_attribute(span, SpanAttributes.SPAN_TAGS)
    assert tags is not None
    assert "production" in tags
    assert "critical" in tags

    # Check metadata is set and contains expected data
    metadata_raw = get_span_attribute(span, SpanAttributes.SPAN_METADATA)
    assert metadata_raw is not None
    metadata = json.loads(metadata_raw)
    assert metadata["version"] == "1.0"
    assert metadata["env"] == "test"


def test_update_current_span_metadata(memory_exporter):
    """Test update_current_span sets metadata on the active span."""
    import json

    @observe(name="span-with-metadata")
    def func_with_metadata():
        traceroot.update_current_span(metadata={"custom_key": "custom_value", "score": 0.95})
        return "done"

    func_with_metadata()

    spans = memory_exporter.get_finished_spans()
    assert len(spans) == 1

    span = spans[0]
    metadata_raw = get_span_attribute(span, SpanAttributes.SPAN_METADATA)
    assert metadata_raw is not None
    metadata = json.loads(metadata_raw)
    assert metadata["custom_key"] == "custom_value"
    assert metadata["score"] == 0.95


def test_update_current_span_cost(memory_exporter):
    """Test update_current_span sets the caller-reported total cost on the active span."""

    @observe(name="span-with-cost", type="llm")
    def func_with_cost():
        traceroot.update_current_span(cost=0.0123)
        return "done"

    func_with_cost()

    spans = memory_exporter.get_finished_spans()
    assert len(spans) == 1

    span = spans[0]
    assert get_span_attribute(span, "llm.cost.total") == 0.0123


def test_update_current_trace_metadata(memory_exporter):
    """update_current_trace sets trace-level metadata."""
    import json

    @observe(name="trace-with-metadata")
    def func_with_trace_metadata():
        traceroot.update_current_trace(metadata={"trace_level": "info"})
        return "done"

    func_with_trace_metadata()

    spans = memory_exporter.get_finished_spans()
    assert len(spans) == 1

    span = spans[0]
    metadata_raw = get_span_attribute(span, SpanAttributes.TRACE_METADATA)
    assert metadata_raw is not None
    metadata = json.loads(metadata_raw)
    assert metadata["trace_level"] == "info"


class _NonJsonValue(Enum):
    VALUE = object()


def test_span_attribute_serialization_guard_skips_unreadable_list(memory_exporter, caplog):
    class UnreadableList(list):
        def __iter__(self):
            raise RuntimeError(f"Could not read {self[0]}")

    tracer = trace.get_tracer(__name__)
    with tracer.start_as_current_span("work"), caplog.at_level("WARNING", logger="traceroot.utils"):
        traceroot.update_current_span(
            input="request",
            output=UnreadableList(["private telemetry"]),
            model="test-model",
        )

    (span,) = memory_exporter.get_finished_spans()
    assert get_span_attribute(span, SpanAttributes.SPAN_INPUT) == "request"
    assert get_span_attribute(span, SpanAttributes.SPAN_OUTPUT) is None
    assert get_span_attribute(span, SpanAttributes.LLM_MODEL) == "test-model"
    warnings = [record.message for record in caplog.records if record.name == "traceroot.utils"]
    assert warnings == [
        f"Failed to serialize span attribute {SpanAttributes.SPAN_OUTPUT} (RuntimeError)"
    ]
    assert "private telemetry" not in caplog.text


def test_span_attribute_serialization_guard_skips_unencodable_trace_metadata(memory_exporter):
    tracer = trace.get_tracer(__name__)
    with tracer.start_as_current_span("work"):
        traceroot.update_current_trace(
            metadata={"nested": {"value": _NonJsonValue.VALUE}},
            tags=["production"],
        )

    (span,) = memory_exporter.get_finished_spans()
    assert get_span_attribute(span, SpanAttributes.TRACE_METADATA) is None
    assert get_span_attribute(span, SpanAttributes.TRACE_TAGS) == ("production",)


def test_span_attribute_serialization_guard_allows_observed_function_to_run(memory_exporter):
    @observe(metadata={"value": _NonJsonValue.VALUE})
    def handle():
        return "ran"

    assert handle() == "ran"
    (span,) = memory_exporter.get_finished_spans()
    assert get_span_attribute(span, SpanAttributes.SPAN_METADATA) is None
    assert get_span_attribute(span, SpanAttributes.SPAN_OUTPUT) == "ran"


def test_span_attribute_serialization_guard_preserves_application_error(memory_exporter):
    error = TypeError("application error")

    @observe(metadata={"value": _NonJsonValue.VALUE})
    def handle():
        raise error

    with pytest.raises(TypeError) as exc_info:
        handle()

    assert exc_info.value is error


def test_function_name_as_default(memory_exporter):
    """Test span uses function name when name not specified."""

    @observe()  # No name specified
    def my_special_function():
        return "result"

    my_special_function()

    spans = memory_exporter.get_finished_spans()
    span = spans[0]

    assert span.name == "my_special_function"


@pytest.mark.asyncio
async def test_async_span_hierarchy(memory_exporter):
    """Test async functions produce correct span hierarchy."""

    @observe(name="async-child")
    async def async_child():
        return "child-result"

    @observe(name="async-parent")
    async def async_parent():
        return await async_child()

    result = await async_parent()

    assert result == "child-result"

    spans = memory_exporter.get_finished_spans()
    assert len(spans) == 2

    spans_by_name = get_spans_by_name(memory_exporter)
    assert (
        spans_by_name["async-child"].parent.span_id == spans_by_name["async-parent"].context.span_id
    )


def test_all_spans_share_trace_id(memory_exporter):
    """Test all nested spans share the same trace ID."""

    @observe(name="level-2")
    def level_2():
        return "done"

    @observe(name="level-1")
    def level_1():
        return level_2()

    @observe(name="root")
    def root():
        return level_1()

    root()

    spans = memory_exporter.get_finished_spans()
    trace_ids = {span.context.trace_id for span in spans}

    # All spans should have the same trace ID
    assert len(trace_ids) == 1


def test_using_attributes_sets_context(memory_exporter):
    """Test using_attributes sets session_id and user_id on spans."""
    from traceroot import using_attributes

    @observe(name="with-context")
    def func_with_context():
        return "done"

    with using_attributes(session_id="sess-123", user_id="user-456"):
        func_with_context()

    spans = memory_exporter.get_finished_spans()
    assert len(spans) == 1

    span = spans[0]
    assert span.attributes.get("session.id") == "sess-123"
    assert span.attributes.get("user.id") == "user-456"


def test_using_attributes_propagates_to_children(memory_exporter):
    """Test using_attributes inside a function propagates to child spans."""
    from traceroot import using_attributes

    @observe(name="child")
    def child_func():
        return "child"

    @observe(name="parent")
    def parent_func():
        with using_attributes(session_id="sess-456"):
            return child_func()

    parent_func()

    spans = {s.name: s for s in memory_exporter.get_finished_spans()}

    # Child inherits session_id (created inside using_attributes block)
    assert spans["child"].attributes.get("session.id") == "sess-456"

    # Parent does not have session_id (created before using_attributes)
    assert spans["parent"].attributes.get("session.id") is None


def test_auto_initialization_without_explicit_initialize(memory_exporter):
    """Test @observe works without explicit traceroot.initialize() call.

    This verifies lazy initialization - the decorator triggers get_client()
    which auto-initializes the TracerootClient from environment variables.
    """
    reset_traceroot()

    # Don't call traceroot.initialize() - just use @observe directly
    @observe(name="auto-init-test")
    def my_function():
        return "it works"

    result = my_function()

    assert result == "it works"

    # Verify client was auto-initialized
    assert traceroot.get_client() is not None

    spans = memory_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].name == "auto-init-test"


@pytest.mark.parametrize("as_object", [False, True])
def test_manual_llm_finish_reason(memory_exporter, as_object):
    import json
    from types import SimpleNamespace

    @observe(type="llm")
    def generate():
        choices = [{"finish_reason": "tool_calls"}, {"finish_reason": "length"}]
        response = (
            SimpleNamespace(choices=[SimpleNamespace(**c) for c in choices])
            if as_object
            else {"choices": choices}
        )
        traceroot.update_current_span(output=response, usage={"output_tokens": 9})
        traceroot.update_current_span(output={"choices": [{"finish_reason": "stop"}]})
        return "answer"

    assert generate() == "answer"
    (span,) = memory_exporter.get_finished_spans()
    assert span.attributes["llm.finish_reason"] == "tool_calls"
    assert json.loads(span.attributes[SpanAttributes.LLM_USAGE]) == {"output_tokens": 9}
    assert span.attributes[SpanAttributes.SPAN_OUTPUT] == "answer"


@pytest.mark.parametrize("explicit_first", [False, True])
async def test_explicit_finish_reason_wins(memory_exporter, explicit_first):
    from opentelemetry import trace

    @observe(type="llm")
    async def generate():
        span = trace.get_current_span()
        if explicit_first:
            span.set_attribute("llm.finish_reason", "length")
        traceroot.update_current_span(output={"choices": [{"finish_reason": "stop"}]})
        if not explicit_first:
            span.set_attribute("llm.finish_reason", "length")

    await generate()
    (span,) = memory_exporter.get_finished_spans()
    assert span.attributes["llm.finish_reason"] == "length"


def test_finish_reason_ignores_unusable_output_and_non_llm_spans(memory_exporter):
    class Unavailable:
        @property
        def choices(self):
            raise ValueError("unavailable")

    @observe(type="llm")
    def generate():
        for output in (None, "plain text", {}, Unavailable()):
            traceroot.update_current_span(output=output)
        for choices in (
            [],
            None,
            {},
            [None],
            [{}],
            [{"finish_reason": 5}],
            [{"finish_reason": " "}],
        ):
            traceroot.update_current_span(output={"choices": choices})

    @observe(type="tool")
    def tool():
        traceroot.update_current_span(output={"choices": [{"finish_reason": "stop"}]})
        return {"choices": [{"finish_reason": "stop"}]}

    generate()
    tool()
    spans = memory_exporter.get_finished_spans()
    assert len(spans) == 2
    assert all("llm.finish_reason" not in span.attributes for span in spans)


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize("as_object", [False, True])
async def test_return_captured_llm_finish_reason(memory_exporter, is_async, as_object):
    import json
    from types import SimpleNamespace

    from opentelemetry import trace

    def make_response(reason: str):
        choices = [{"finish_reason": reason}]
        return (
            SimpleNamespace(choices=[SimpleNamespace(**c) for c in choices])
            if as_object
            else {"choices": choices}
        )

    if is_async:

        @observe(type="llm")
        async def call_llm(explicit: str | None = None):
            if explicit is not None:
                trace.get_current_span().set_attribute("llm.finish_reason", explicit)
            traceroot.update_current_span(usage={"output_tokens": 5})
            return make_response("stop")

        await call_llm()
        await call_llm(explicit="length")
    else:

        @observe(type="llm")
        def call_llm(explicit: str | None = None):
            if explicit is not None:
                trace.get_current_span().set_attribute("llm.finish_reason", explicit)
            traceroot.update_current_span(usage={"output_tokens": 5})
            return make_response("stop")

        call_llm()
        call_llm(explicit="length")

    first, second = memory_exporter.get_finished_spans()
    assert first.attributes["llm.finish_reason"] == "stop"
    assert json.loads(first.attributes[SpanAttributes.SPAN_OUTPUT]) == {
        "choices": [{"finish_reason": "stop"}]
    }
    assert json.loads(first.attributes[SpanAttributes.LLM_USAGE]) == {"output_tokens": 5}
    assert second.attributes["llm.finish_reason"] == "length"
