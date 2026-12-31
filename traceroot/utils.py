"""Shared utilities for the traceroot SDK."""

import enum
import json
import math
import re
from collections.abc import Sequence
from dataclasses import asdict, is_dataclass
from datetime import date, datetime
from typing import Any
from uuid import UUID

from opentelemetry import trace

try:
    from pydantic import BaseModel as PydanticBaseModel
except ImportError:
    PydanticBaseModel = None  # type: ignore[assignment,misc]


def serialize_value(value: Any) -> Any:
    """Serialize a value to JSON-compatible types.

    Recursively converts complex objects (custom classes, dataclasses,
    pydantic models, etc.) into dicts/lists/primitives suitable for
    JSON serialization and span attribute storage.
    """
    return _serialize(value, _seen=set(), _budget=None)


class _SerializationBudgetError(Exception):
    """Raised internally to abort a bounded walk once its byte budget is spent."""


def _approx_cost(value: Any) -> int:
    """A cheap, conservative byte-cost estimate, used only to bound a budgeted walk.

    Doesn't need to match the final JSON size -- only to be cheap to compute and
    roughly proportional, so a walk charged against this stops within a bounded
    number of steps regardless of how large or deep the real input is.
    """
    if isinstance(value, str):
        return len(value) + 2  # quotes
    if isinstance(value, bytes):
        return len(value) + 2
    if isinstance(value, (int, float, bool)) or value is None:
        return 8
    return 16  # containers/objects: their own contents add their own cost as visited


def serialize_value_bounded(value: Any, limit: int) -> Any:
    """Like ``serialize_value``, but aborts the walk once a byte budget is spent.

    Without this, a huge or deeply nested value forces a full recursive walk -- and
    for a dict/object, a full ``vars()``/``asdict()`` copy at every level -- before a
    caller's later size clamp ever runs. That's unbounded CPU and memory for an input
    with no size limit of its own (anything a traced function returns or is called
    with). The budget is a generous multiple of ``limit`` since the raw values charged
    here are smaller than their eventual JSON text (quotes, braces, commas).
    """
    budget = [limit * 2]
    try:
        return _serialize(value, _seen=set(), _budget=budget)
    except _SerializationBudgetError:
        return {"truncated": True, "reason": "value too large to serialize"}


def _serialize(value: Any, _seen: set[int], _budget: list[int] | None) -> Any:
    """Internal recursive serializer with circular reference tracking."""
    if _budget is not None:
        _budget[0] -= _approx_cost(value)
        if _budget[0] < 0:
            raise _SerializationBudgetError()

    if value is None:
        return None

    # Primitives (most common, checked first)
    if isinstance(value, str):
        return value
    if isinstance(value, bool):  # bool before int (bool is subclass of int)
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return _serialize_float(value)

    # Collections
    if isinstance(value, dict):
        return _serialize_dict(value, _seen, _budget)
    if isinstance(value, (list, tuple)):
        return _serialize_sequence(value, _seen, _budget)
    if isinstance(value, (set, frozenset)):
        # set/frozenset iteration order is not stable across processes (hash randomization),
        # which would make a content-addressed dataset revision change spuriously for the same
        # data. Emit the serialized elements in a deterministic order (by canonical JSON form).
        items = [_serialize(v, _seen, _budget) for v in value]
        return sorted(items, key=_canonical_json)

    # Standard library types
    if isinstance(value, datetime):  # datetime before date (datetime is subclass)
        return value.isoformat()
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, UUID):
        return str(value)
    if isinstance(value, bytes):
        return _serialize_bytes(value)
    if isinstance(value, enum.Enum):
        return value.value
    if isinstance(value, (Exception, KeyboardInterrupt)):
        return f"{type(value).__name__}: {value}"

    # Structured objects (dataclass, pydantic, etc.)
    return _serialize_object(value, _seen, _budget)


def _serialize_dict(value: dict, _seen: set[int], _budget: list[int] | None) -> Any:
    """Serialize a dict, including one whose key or value is not itself a dict key.

    A tuple key becomes a list, and a list cannot be a dict key, so the old
    comprehension raised ``TypeError`` into the caller. A dict that contains
    itself recursed until Python stopped it. String, int, float, bool and None
    keys stay as they are, so a payload that already serialized is unchanged.
    """
    obj_id = id(value)
    if obj_id in _seen:
        return "<circular ref: dict>"
    _seen.add(obj_id)
    try:
        serialized: dict[Any, Any] = {}
        for key, item in value.items():
            serialized_key = _serialize(key, _seen, _budget)
            if not _kept_dict_key(serialized_key):
                serialized_key = _canonical_json(serialized_key)
            serialized[serialized_key] = _serialize(item, _seen, _budget)
        return serialized
    finally:
        _seen.discard(obj_id)


def _kept_dict_key(key: Any) -> bool:
    """True when ``json.dumps`` already accepts this key and the old output used it."""
    return key is None or isinstance(key, (str, int, float, bool))


def _serialize_sequence(value: list | tuple, _seen: set[int], _budget: list[int] | None) -> Any:
    """Serialize a list or tuple, including one that contains itself.

    The dict path records its id. This path did not, so a list that holds
    itself, or a tuple that holds that list, recursed until Python stopped it.
    A list reached again through a dict was then blamed on the dict.
    """
    obj_id = id(value)
    if obj_id in _seen:
        kind = "list" if isinstance(value, list) else "tuple"
        return f"<circular ref: {kind}>"
    _seen.add(obj_id)
    try:
        return [_serialize(item, _seen, _budget) for item in value]
    finally:
        _seen.discard(obj_id)


def _canonical_json(value: Any) -> str:
    """Stable JSON for a dict key or a set element.

    ``sort_keys`` compares keys with ``<``. A mapping that has both an int key
    and a str key raises TypeError, and that used to escape to the caller.
    Stringify those keys and sort again. A list of strings still takes the
    first path, so a tuple key keeps its old spelling.
    """
    try:
        return json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)
    except TypeError:
        return json.dumps(_string_keys(value), sort_keys=True, ensure_ascii=False, default=str)


def _string_keys(value: Any) -> Any:
    """Copy ``value`` so every dict key is a str ``sort_keys`` can compare.

    An int key ``1`` and a str key ``"1"`` stay distinct. The type name is
    part of the int key's spelling.
    """
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for key, item in value.items():
            if isinstance(key, str):
                text = key
            else:
                dumped = json.dumps(key, ensure_ascii=False, default=str)
                text = f"{type(key).__name__}:{dumped}"
            out[text] = _string_keys(item)
        return out
    if isinstance(value, list):
        return [_string_keys(item) for item in value]
    return value


def _serialize_float(value: float) -> Any:
    if math.isnan(value):
        return "NaN"
    if math.isinf(value):
        return "-Infinity" if value < 0 else "Infinity"
    return value


def _serialize_bytes(value: bytes) -> str:
    try:
        return value.decode("utf-8")
    except UnicodeDecodeError:
        return "<non-utf8 bytes>"


def _serialize_object(value: Any, _seen: set[int], _budget: list[int] | None) -> Any:
    """Serialize structured/custom objects by introspecting their attributes.

    Handles dataclasses, pydantic models, Sequence subclasses,
    and arbitrary objects with __slots__ or __dict__.
    """
    # Dataclasses (check before __dict__ since dataclasses also have __dict__)
    if is_dataclass(value) and not isinstance(value, type):
        try:
            return _serialize(asdict(value), _seen, _budget)
        except _SerializationBudgetError:
            raise
        except Exception:
            pass

    # Pydantic models
    if PydanticBaseModel is not None and isinstance(value, PydanticBaseModel):
        try:
            dump = value.model_dump() if hasattr(value, "model_dump") else value.dict()
            return _serialize(dump, _seen, _budget)
        except _SerializationBudgetError:
            raise
        except Exception:
            pass

    # Sequence-like (after str/bytes are already handled above)
    if isinstance(value, Sequence):
        return [_serialize(v, _seen, _budget) for v in value]

    # Objects with __slots__
    if hasattr(value, "__slots__"):
        attrs = {slot: getattr(value, slot, None) for slot in value.__slots__}
        return _serialize(attrs, _seen, _budget)

    # Objects with __dict__ (most custom classes)
    if hasattr(value, "__dict__"):
        return _serialize_dict_object(value, _seen, _budget)

    # Last resort — stringify, but NEVER embed object identity. The default object repr includes
    # the memory address (`<Foo object at 0x...>`), which would make content hashes / dataset
    # revisions non-deterministic across processes and deep copies. Strip that to a stable type tag.
    try:
        text = str(value)
    except Exception:
        text = ""
    if not text or _DEFAULT_REPR_RE.search(text):
        return f"<{type(value).__module__}.{type(value).__qualname__}>"
    return text


_DEFAULT_REPR_RE = re.compile(r" object at 0x[0-9A-Fa-f]+|at 0x[0-9A-Fa-f]+")


def _serialize_dict_object(value: Any, _seen: set[int], _budget: list[int] | None) -> Any:
    """Serialize an object by introspecting __dict__, with circular ref guard.

    If the instance __dict__ is empty (e.g. attrs set on the class via
    ``type("Cls", (), {"attr": val})()``), falls back to public attributes
    from ``dir()``.
    """
    obj_id = id(value)
    if obj_id in _seen:
        return f"<circular ref: {type(value).__name__}>"

    _seen.add(obj_id)

    attrs = vars(value)
    if not attrs:
        # Class-level attributes (e.g. created via type())
        attrs = {k: getattr(value, k) for k in dir(value) if not k.startswith("_")}

    try:
        result = {k: _serialize(v, _seen, _budget) for k, v in attrs.items()}
    finally:
        _seen.discard(obj_id)
    return result


# A captured function argument or return value is arbitrary user data with no inherent
# size limit. Without a ceiling here, a large or deeply nested value makes every call
# pay for a full recursive serialization plus an oversized OTLP payload that the
# backend's own ingest cap then silently drops, losing the span's data entirely.
# 32 KiB keeps a single attribute well under typical collector/backend per-field limits
# while still showing enough of the value to be useful.
MAX_SPAN_ATTRIBUTE_BYTES = 32 * 1024


def _clamp_span_attribute_text(text: str, limit: int) -> str:
    """``text`` cut to ``limit`` bytes, with a marker if anything was cut.

    Slices UTF-8 bytes (not characters), so a multi-byte (non-ASCII) value can't push
    the result past the budget, then decodes back at a safe boundary. The marker's own
    bytes come out of the same budget, so a truncated result never exceeds ``limit``.
    """
    encoded = text.encode()
    if len(encoded) <= limit:
        return text
    marker = f"... <truncated, {len(encoded)} bytes total>".encode()
    if len(marker) >= limit:
        return marker[:limit].decode("utf-8", errors="ignore")
    preview = encoded[: limit - len(marker)].decode("utf-8", errors="ignore")
    return preview + marker.decode("utf-8", errors="ignore")


def _clamp_span_attribute_list(values: list[str], limit: int) -> list[str] | str:
    """A list of strings capped to ``limit`` total bytes, each item also capped.

    Capping each item alone leaves the list itself unbounded -- a million one-byte
    strings is still a multi-megabyte native OTel attribute. Once the running total
    would exceed the budget, fall back to a single clamped JSON blob instead of a
    native string list, so the attribute keeps one enforced size ceiling either way.
    """
    clamped = [_clamp_span_attribute_text(v, limit) for v in values]
    total = sum(len(v.encode()) for v in clamped)
    if total <= limit:
        return clamped
    text = json.dumps(serialize_value_bounded(values, limit))
    return _clamp_span_attribute_text(text, limit)


def set_span_attribute(span: trace.Span, key: str, value: Any) -> None:
    """Set a span attribute, serializing complex types to JSON.

    Does nothing if value is None or span is not recording. Clamps the final text to
    ``MAX_SPAN_ATTRIBUTE_BYTES`` so one oversized value can't blow out the attribute or
    the exported payload, and bounds the serialization walk itself so a huge or deeply
    nested value can't spend unbounded CPU/memory before that clamp ever runs.
    """
    if value is None:
        return
    if not span.is_recording():
        return

    if isinstance(value, (str, int, float, bool)):
        if isinstance(value, str):
            value = _clamp_span_attribute_text(value, MAX_SPAN_ATTRIBUTE_BYTES)
        span.set_attribute(key, value)
    elif isinstance(value, list) and all(isinstance(v, str) for v in value):
        # OTel supports list of strings natively
        span.set_attribute(key, _clamp_span_attribute_list(value, MAX_SPAN_ATTRIBUTE_BYTES))
    else:
        # Serialize complex types to JSON string
        text = json.dumps(serialize_value_bounded(value, MAX_SPAN_ATTRIBUTE_BYTES))
        span.set_attribute(key, _clamp_span_attribute_text(text, MAX_SPAN_ATTRIBUTE_BYTES))
