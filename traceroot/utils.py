"""Shared utilities for the traceroot SDK."""

import enum
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, is_dataclass
from datetime import date, datetime
from typing import Any
from uuid import UUID

from opentelemetry import trace

try:
    from pydantic import BaseModel as PydanticBaseModel
except ImportError:
    PydanticBaseModel = None  # type: ignore[assignment,misc]


# Attribute / dict-key names whose values are credentials. Matched case-insensitively against
# the normalized name (dashes -> underscores), e.g. api_key, OPENAI_API_KEY, x-api-key,
# webhook_secret, access_token, Authorization, client_secret, password.
_SECRET_KEY_RE = re.compile(
    r"(^|_)(api_?key|secret|password|passwd|authorization|auth_header|cookie|private_?key|"
    r"credentials?)($|_)|(^|_)token$",
    re.IGNORECASE,
)
_REDACTED = "[REDACTED]"

# SDK / transport clients: walking them dumps kilobytes of internals per span and, once their
# attributes serialize, their credentials. Record them by type instead. Only client-like classes
# (by class name anywhere in the MRO) are hidden, so plain objects from these packages, such as
# httpx.Response or requests.Response, are still serialized with their status and body.
_OPAQUE_CLIENT_PACKAGES = (
    "openai",
    "anthropic",
    "httpx",
    "requests",
    "aiohttp",
    "urllib3",
    "mistralai",
    "groq",
    "google.genai",
    "botocore",
    "boto3",
)
_CLIENT_CLASS_SUFFIXES = ("Client", "Session", "PoolManager", "ConnectionPool", "SDK")


def _is_secret_key(key: Any) -> bool:
    if not isinstance(key, str):
        return False
    # camelCase -> snake_case first, so accessToken / clientSecret match like access_token
    normalized = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", key).replace("-", "_")
    return bool(_SECRET_KEY_RE.search(normalized))


def _from_client_package(cls: type) -> bool:
    module = getattr(cls, "__module__", None) or ""
    return any(module == pkg or module.startswith(pkg + ".") for pkg in _OPAQUE_CLIENT_PACKAGES)


def _is_opaque_client(value: Any) -> bool:
    # Checked across the MRO so an app's own subclass (class MyLLM(OpenAI)) is hidden too.
    # e.g. openai.OpenAI -> SyncAPIClient, httpx.AsyncClient, requests.Session, boto3 BaseClient
    return any(
        _from_client_package(base) and base.__name__.endswith(_CLIENT_CLASS_SUFFIXES)
        for base in type(value).__mro__
    )


def _declared_slots(value: Any) -> tuple[str, ...]:
    """A type's ``__slots__`` as a tuple of names, or () when it is missing or malformed.

    ``__slots__`` may be a single string, any iterable, or even ``None`` (``typing._GenericAlias``
    reachable from an OpenAI client does this), which used to raise TypeError and drop the whole
    span input.
    """
    slots = getattr(value, "__slots__", ())
    if isinstance(slots, str):
        return (slots,)
    try:
        return tuple(
            s for s in slots if isinstance(s, str) and s not in ("__dict__", "__weakref__")
        )
    except TypeError:
        return ()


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
            if _is_secret_key(serialized_key) and item is not None:
                serialized[serialized_key] = _REDACTED
                continue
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

    # SDK / HTTP clients: record the type, never their internals or credentials
    if _is_opaque_client(value):
        return f"<{type(value).__module__}.{type(value).__qualname__}>"

    # Mapping-like objects that are not dicts (httpx.Headers, requests' CaseInsensitiveDict, ...):
    # serialize their items so credential keys such as Authorization go through redaction,
    # instead of walking internals where the raw values sit in plain tuples.
    if isinstance(value, Mapping):
        obj_id = id(value)
        if obj_id in _seen:
            return f"<circular ref: {type(value).__name__}>"
        _seen.add(obj_id)
        try:
            return _serialize(dict(value.items()), _seen)
        except Exception:
            pass
        finally:
            _seen.discard(obj_id)

    # Sequence-like (after str/bytes are already handled above)
    if isinstance(value, Sequence):
        return [_serialize(v, _seen) for v in value]

    # Objects with __slots__
    slots = _declared_slots(value)
    if slots:
        attrs = {slot: getattr(value, slot, None) for slot in slots}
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

    result = {
        k: _REDACTED if _is_secret_key(k) and v is not None else _serialize(v, _seen)
        for k, v in attrs.items()
    }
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
