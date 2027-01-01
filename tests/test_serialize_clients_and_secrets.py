"""@observe input capture with SDK clients and credential-bearing objects."""

import json
import typing

import anthropic
import httpx

from traceroot import observe
from traceroot.span_attributes import SpanAttributes
from traceroot.utils import serialize_value


def _input(exporter, name):
    span = {s.name: s for s in exporter.get_finished_spans()}[name]
    return span.attributes.get(SpanAttributes.SPAN_INPUT)


def test_sdk_client_argument_keeps_the_rest_of_the_input(memory_exporter):
    client = anthropic.Anthropic(api_key="sk-ant-test-key-123")

    @observe(name="ask", type="llm")
    def ask(client, prompt):
        return "ok"

    ask(client, "What is traceroot?")
    captured = _input(memory_exporter, "ask")
    assert captured is not None, "input was dropped because the client failed to serialize"
    data = json.loads(captured)
    assert data["prompt"] == "What is traceroot?"
    assert data["client"] == "<anthropic.Anthropic>"
    assert "sk-ant-test-key-123" not in captured


def test_none_slots_does_not_crash():
    # typing.Generic[T] (reachable from an SDK client's stream class) reports __slots__ = None
    T = typing.TypeVar("T")

    class Odd:
        pass

    Odd.__slots__ = None

    assert isinstance(serialize_value({"t": typing.Generic[T], "o": Odd()}), dict)


def test_credential_fields_are_redacted_in_objects_and_dicts():
    class Settings:
        def __init__(self):
            self.model = "gpt-5"
            self.api_key = "sk-live-abc"
            self.webhook_secret = "whsec_abc"
            self.max_tokens = 100

    out = serialize_value(
        {
            "settings": Settings(),
            "headers": {"Authorization": "Bearer xyz", "X-API-Key": "k1", "accept": "json"},
            "access_token": "t0k",
            "accessToken": "camel1",
            "clientSecret": "camel2",
            "token_count": 42,
            "password": None,
        }
    )
    text = json.dumps(out)
    for secret in ("sk-live-abc", "whsec_abc", "Bearer xyz", "k1", "t0k", "camel1", "camel2"):
        assert secret not in text
    assert out["settings"]["model"] == "gpt-5"
    assert out["settings"]["max_tokens"] == 100
    assert out["headers"]["accept"] == "json"
    assert out["token_count"] == 42  # 'token_count' is a count, not a credential
    assert out["password"] is None


def test_http_response_objects_are_still_serialized():
    # Only client-like classes are hidden; a response keeps its data
    out = serialize_value({"resp": httpx.Response(404, text="not found")})
    assert isinstance(out["resp"], dict)
    assert out["resp"]["status_code"] == 404
    assert serialize_value(httpx.Client()) == "<httpx.Client>"


def test_response_headers_are_redacted():
    # A response carries its request; header values must not reach the trace
    request = httpx.Request(
        "POST",
        "https://api.example.com/v1",
        headers={"Authorization": "Bearer hdr-secret", "X-Api-Key": "hdr-key", "Accept": "json"},
    )
    out = serialize_value({"resp": httpx.Response(401, text="nope", request=request)})
    text = json.dumps(out)
    assert "hdr-secret" not in text
    assert "hdr-key" not in text
    assert out["resp"]["status_code"] == 401


def test_subclass_of_sdk_client_is_hidden():
    class MyLLM(anthropic.Anthropic):
        pass

    out = serialize_value({"llm": MyLLM(api_key="sk-ant-subclass-key"), "q": "hi"})
    assert out["q"] == "hi"
    assert out["llm"].endswith("MyLLM>")
    assert "sk-ant-subclass-key" not in json.dumps(out)


def test_self_referential_mapping_does_not_recurse_forever():
    from collections.abc import Mapping

    class Loop(Mapping):
        def __getitem__(self, key):
            return self

        def __iter__(self):
            return iter(["me"])

        def __len__(self):
            return 1

    out = serialize_value({"loop": Loop()})
    assert out["loop"]["me"] == "<circular ref: Loop>"
