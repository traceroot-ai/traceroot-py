"""Shared utilities for the traceroot SDK."""

import enum
import json
import math
import re
import sys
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


# A DataFrame or Series is recorded as a preview, so a large one does not make a huge span.
_PANDAS_MAX_ROWS = 10
_PANDAS_MAX_COLUMNS = 50


def serialize_value(value: Any) -> Any:
    """Serialize a value to JSON-compatible types.

    Recursively converts complex objects (custom classes, dataclasses,
    pydantic models, etc.) into dicts/lists/primitives suitable for
    JSON serialization and span attribute storage.
    """
    return _serialize(value, _seen=set())


def _serialize(value: Any, _seen: set[int]) -> Any:
    """Internal recursive serializer with circular reference tracking."""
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
        return _serialize_dict(value, _seen)
    if isinstance(value, (list, tuple)):
        return _serialize_sequence(value, _seen)
    if isinstance(value, (set, frozenset)):
        # set/frozenset iteration order is not stable across processes (hash randomization),
        # which would make a content-addressed dataset revision change spuriously for the same
        # data. Emit the serialized elements in a deterministic order (by canonical JSON form).
        items = [_serialize(v, _seen) for v in value]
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

    if _is_pandas_data(value):
        return _serialize_pandas(value, _seen)

    # Structured objects (dataclass, pydantic, etc.)
    return _serialize_object(value, _seen)


def _serialize_dict(value: dict, _seen: set[int]) -> Any:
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
            serialized_key = _serialize(key, _seen)
            if not _kept_dict_key(serialized_key):
                serialized_key = _canonical_json(serialized_key)
            serialized[serialized_key] = _serialize(item, _seen)
        return serialized
    finally:
        _seen.discard(obj_id)


def _kept_dict_key(key: Any) -> bool:
    """True when ``json.dumps`` already accepts this key and the old output used it."""
    return key is None or isinstance(key, (str, int, float, bool))


def _serialize_sequence(value: list | tuple, _seen: set[int]) -> Any:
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
        return [_serialize(item, _seen) for item in value]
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


def _is_pandas_data(value: Any) -> bool:
    """True for a DataFrame or Series. Never imports pandas, which is not a dependency."""
    pandas = sys.modules.get("pandas")
    # The attributes are missing while another thread is still importing pandas.
    types = (getattr(pandas, "DataFrame", None), getattr(pandas, "Series", None))
    return any(isinstance(t, type) and isinstance(value, t) for t in types)


def _serialize_pandas(value: Any, _seen: set[int]) -> Any:
    """Serialize the shape and the first rows of a DataFrame or Series.

    ``shape`` is the full size, so a reader can tell when the preview is cut.
    ``index`` is left out when it is only the default row numbers.
    """
    type_name = type(value).__name__
    obj_id = id(value)
    if obj_id in _seen:
        return f"<circular ref: {type_name}>"
    _seen.add(obj_id)
    try:
        result: dict[str, Any] = {"type": type_name, "shape": list(value.shape)}
        head = value.iloc[:_PANDAS_MAX_ROWS]
        if value.ndim == 1:
            result["name"] = _serialize(value.name, _seen)
            result["values"] = _serialize_pandas_cells(head, _seen)
        else:
            head = head.iloc[:, :_PANDAS_MAX_COLUMNS]
            result["columns"] = _serialize_pandas_cells(head.columns, _seen)
            # Read column by column: a row-wise read turns ints into floats in a mixed
            # frame. Read by position: column names can repeat.
            columns = [
                _serialize_pandas_cells(head.iloc[:, i], _seen) for i in range(head.shape[1])
            ]
            result["rows"] = [[column[i] for column in columns] for i in range(head.shape[0])]
        index = value.index
        is_default = isinstance(index, sys.modules["pandas"].RangeIndex) and (
            index.start == 0 and index.step == 1
        )
        if not is_default:
            result["index"] = _serialize_pandas_cells(head.index, _seen)
        return result
    except Exception:
        # A subclass or an extension type can raise. Tracing must not break the caller.
        return f"<{type(value).__module__}.{type(value).__qualname__}>"
    finally:
        _seen.discard(obj_id)


def _serialize_pandas_cells(cells: Any, _seen: set[int]) -> list[Any]:
    """Serialize the values of a column, a Series or an index."""
    return [_serialize_pandas_cell(cell, _seen) for cell in cells.tolist()]


def _serialize_pandas_cell(cell: Any, _seen: set[int]) -> Any:
    pandas = sys.modules["pandas"]
    if cell is pandas.NA or cell is pandas.NaT:
        return None
    if isinstance(cell, (pandas.Timedelta, pandas.Period, pandas.Interval)):
        return str(cell)
    # An object or sparse column hands back NumPy scalars. Read them as Python numbers.
    if isinstance(cell, sys.modules["numpy"].generic):
        cell = cell.item()
    try:
        return _serialize(cell, _seen)
    except Exception:
        # One value that cannot be read must not lose the rest of the preview.
        return f"<{type(cell).__module__}.{type(cell).__qualname__}>"


def _serialize_object(value: Any, _seen: set[int]) -> Any:
    """Serialize structured/custom objects by introspecting their attributes.

    Handles dataclasses, pydantic models, Sequence subclasses,
    and arbitrary objects with __slots__ or __dict__.
    """
    # Dataclasses (check before __dict__ since dataclasses also have __dict__)
    if is_dataclass(value) and not isinstance(value, type):
        try:
            return _serialize(asdict(value), _seen)
        except Exception:
            pass

    # Pydantic models
    if PydanticBaseModel is not None and isinstance(value, PydanticBaseModel):
        try:
            dump = value.model_dump() if hasattr(value, "model_dump") else value.dict()
            return _serialize(dump, _seen)
        except Exception:
            pass

    # Sequence-like (after str/bytes are already handled above)
    if isinstance(value, Sequence):
        return [_serialize(v, _seen) for v in value]

    # Objects with __slots__
    if hasattr(value, "__slots__"):
        attrs = {slot: getattr(value, slot, None) for slot in value.__slots__}
        return _serialize(attrs, _seen)

    # Objects with __dict__ (most custom classes)
    if hasattr(value, "__dict__"):
        return _serialize_dict_object(value, _seen)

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


def _serialize_dict_object(value: Any, _seen: set[int]) -> Any:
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

    result = {k: _serialize(v, _seen) for k, v in attrs.items()}
    _seen.discard(obj_id)
    return result


def set_span_attribute(span: trace.Span, key: str, value: Any) -> None:
    """Set a span attribute, serializing complex types to JSON.

    Does nothing if value is None or span is not recording.
    """
    if value is None:
        return
    if not span.is_recording():
        return

    if isinstance(value, (str, int, float, bool)):
        span.set_attribute(key, value)
    elif isinstance(value, list) and all(isinstance(v, str) for v in value):
        # OTel supports list of strings natively
        span.set_attribute(key, value)
    else:
        # Serialize complex types to JSON string
        span.set_attribute(key, json.dumps(serialize_value(value)))
