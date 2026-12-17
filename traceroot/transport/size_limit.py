"""Keep each export request under traceroot's ingest size limit.

The ingest route rejects a request over 16 MiB, or over 32 MiB once decompressed, with a 413, and
OTLP exporters do not retry a 413: the whole batch is lost, with every unrelated trace in it. The
batch processor caps a batch by span count only, and one LLM span with a long conversation can be
hundreds of KB, so a normal batch can cross the limit. Batches are split by size before export.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator, Mapping, Sequence
from typing import Any

from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult

logger = logging.getLogger(__name__)

# Serialized size, before compression. 1 MiB under the 16 MiB compressed limit, because gzip can
# make incompressible data slightly larger (about 0.03%), and far under the 32 MiB decompressed one.
MAX_REQUEST_BYTES = 15 * 1024 * 1024

# Generous per-item allowances for protobuf framing, ids, timestamps and enum fields, so the
# estimate stays above the encoded size; measured against encode_spans in the tests.
_SPAN_OVERHEAD = 256
_ITEM_OVERHEAD = 64
_ATTRIBUTE_OVERHEAD = 16
_SCALAR_SIZE = 16


def _text_size(text: str) -> int:
    return len(text) if text.isascii() else len(text.encode("utf-8", "surrogatepass"))


def _value_size(value: Any) -> int:
    if isinstance(value, str):
        return _text_size(value)
    if isinstance(value, bytes):
        return len(value)
    if isinstance(value, (list, tuple)):
        return sum(_ATTRIBUTE_OVERHEAD + _value_size(item) for item in value)
    return _SCALAR_SIZE


def _attributes_size(attributes: Mapping[str, Any] | None) -> int:
    if not attributes:
        return 0
    return sum(
        _ATTRIBUTE_OVERHEAD + _text_size(key) + _value_size(value)
        for key, value in attributes.items()
    )


def _trace_state_size(context: Any) -> int:
    trace_state = getattr(context, "trace_state", None)
    return _text_size(trace_state.to_header()) if trace_state else 0


def estimated_size(span: ReadableSpan) -> int:
    """An upper bound on the span's serialized size, without encoding it.

    Includes its resource and instrumentation scope, which a request carries once per group: a few
    hundred bytes counted per span, so the sum of a batch's estimates bounds its request too.
    """
    size = _SPAN_OVERHEAD + _text_size(span.name or "") + _attributes_size(span.attributes)
    size += _trace_state_size(span.context)
    if span.resource is not None:
        size += _ITEM_OVERHEAD + _attributes_size(span.resource.attributes)
    scope = span.instrumentation_scope
    if scope is not None:
        size += _ITEM_OVERHEAD + _text_size(scope.name or "") + _text_size(scope.version or "")
        size += _text_size(scope.schema_url or "") + _attributes_size(scope.attributes)
    for event in span.events:
        size += _ITEM_OVERHEAD + _text_size(event.name or "") + _attributes_size(event.attributes)
    for link in span.links:
        size += _ITEM_OVERHEAD + _attributes_size(link.attributes) + _trace_state_size(link.context)
    description = span.status.description if span.status else None
    if description:
        size += _text_size(description)
    return size


def _chunks(spans: Sequence[ReadableSpan], max_bytes: int) -> Iterator[Sequence[ReadableSpan]]:
    chunk: list[ReadableSpan] = []
    chunk_size = 0
    for span in spans:
        size = estimated_size(span)
        if size > max_bytes:
            logger.warning(
                "traceroot: span %r is about %.1f MiB, over the %.0f MiB request limit, and "
                "may be rejected; it is sent on its own so the rest of its batch still arrives.",
                span.name,
                size / 1024 / 1024,
                max_bytes / 1024 / 1024,
            )
        if chunk and chunk_size + size > max_bytes:
            yield chunk
            chunk, chunk_size = [], 0
        chunk.append(span)
        chunk_size += size
    if chunk:
        yield chunk


class SizeLimitedExporter(SpanExporter):
    """Sends a batch in requests that each stay under ``max_bytes``."""

    def __init__(self, exporter: SpanExporter, max_bytes: int | None = None):
        self._exporter = exporter
        self._max_bytes = MAX_REQUEST_BYTES if max_bytes is None else max_bytes

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        if sum(estimated_size(span) for span in spans) <= self._max_bytes:
            return self._exporter.export(spans)
        result = SpanExportResult.SUCCESS
        # Every part is sent, even after one fails: each holds other traces.
        for chunk in _chunks(spans, self._max_bytes):
            if self._exporter.export(chunk) is not SpanExportResult.SUCCESS:
                result = SpanExportResult.FAILURE
        return result

    def shutdown(self) -> None:
        self._exporter.shutdown()

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return self._exporter.force_flush(timeout_millis)
