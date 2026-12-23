"""Regression tests: one model call counted by both a framework integration and its provider's.

LangChain's ChatOpenAI and ChatGroq, the OpenAI Agents SDK, Agno, Pydantic AI and LlamaIndex record
each model call as an LLM span with token counts. With the provider's integration also enabled (OPENAI or GROQ), the client records
the same call again inside it, and traceroot would price both.

Each scenario runs in a fresh process, because tracer providers and instrumentation are process-wide.
"""

import asyncio
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

LANGCHAIN_SCOPE = "openinference.instrumentation.langchain"
AGENTS_SCOPE = "openinference.instrumentation.openai_agents"
OPENAI_SCOPE = "openinference.instrumentation.openai"
GROQ_SCOPE = "openinference.instrumentation.groq"
NATIVE_ANTHROPIC_SCOPE = "com.anthropic.sdk.python"
AGNO_SCOPE = "openinference.instrumentation.agno"
PYDANTIC_AI_SCOPE = "pydantic-ai"
LLAMA_INDEX_SCOPE = "openinference.instrumentation.llama_index"
INPUT_TOKENS = 598
OUTPUT_TOKENS = 53

needs = {
    module: pytest.mark.skipif(
        importlib.util.find_spec(module) is None, reason=f"{module} not installed"
    )
    for module in (
        "langchain_openai",
        "langchain_groq",
        "langchain_google_genai",
        "langchain_aws",
        "agents",
        "agno",
        "pydantic_ai",
        "llama_index",
    )
}


def run_scenario(name):
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(
            (
                "OPENAI_",
                "GROQ_",
                "ANTHROPIC_",
                "GOOGLE_",
                "GEMINI_",
                "AWS_",
                "TRACEROOT_",
                "OTEL_",
                "OPENINFERENCE_",
                "LANGSMITH_",
                "LANGCHAIN_",
            )
        )
    }
    result = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), name],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return json.loads(result.stdout.splitlines()[-1])


CHAT_OPENAI_SCENARIOS = [
    "invoke",
    "ainvoke",
    "stream",
    "astream",
    "invoke_streaming",
    "batch",
    "responses_api",
]


@needs["langchain_openai"]
@pytest.mark.parametrize("scenario", CHAT_OPENAI_SCENARIOS)
def test_chat_openai_call_counts_once(scenario):
    data = run_scenario(f"openai_{scenario}")
    assert data["requests"] == 2
    assert data["usage_scopes"] == [LANGCHAIN_SCOPE, LANGCHAIN_SCOPE]
    assert data["input_tokens"] == 2 * INPUT_TOKENS
    assert data["output_tokens"] == 2 * OUTPUT_TOKENS
    assert data["provider_spans"] == 0
    # The surviving span keeps LangChain's I/O and user/session context.
    assert data["content_spans"] == 2
    assert data["context_spans"] == 2


@needs["langchain_groq"]
@pytest.mark.parametrize("scenario", ["invoke", "ainvoke", "stream", "astream"])
def test_chat_groq_call_counts_once(scenario):
    data = run_scenario(f"groq_{scenario}")
    assert data["requests"] == 2
    assert data["usage_scopes"] == [LANGCHAIN_SCOPE, LANGCHAIN_SCOPE]
    assert data["input_tokens"] == 2 * INPUT_TOKENS
    assert data["output_tokens"] == 2 * OUTPUT_TOKENS
    assert data["provider_spans"] == 0


@needs["langchain_google_genai"]
@pytest.mark.parametrize("scenario", ["invoke", "ainvoke", "stream", "astream"])
def test_chat_google_genai_call_counts_once(scenario):
    data = run_scenario(f"gemini_{scenario}")
    assert data["requests"] == 2
    assert data["usage_scopes"] == [LANGCHAIN_SCOPE, LANGCHAIN_SCOPE]
    assert data["input_tokens"] == 2 * INPUT_TOKENS
    assert data["output_tokens"] == 2 * OUTPUT_TOKENS


@needs["langchain_aws"]
@pytest.mark.parametrize(
    "scenario",
    [
        "converse_invoke",
        "converse_ainvoke",
        "converse_stream",
        "converse_astream",
        "invoke_model_invoke",
        "invoke_model_ainvoke",
    ],
)
def test_chat_bedrock_call_counts_once(scenario):
    data = run_scenario(f"bedrock_{scenario}")
    assert data["requests"] == 2
    assert data["usage_scopes"] == [LANGCHAIN_SCOPE, LANGCHAIN_SCOPE]
    assert data["input_tokens"] == 2 * INPUT_TOKENS
    assert data["output_tokens"] == 2 * OUTPUT_TOKENS


@needs["langchain_openai"]
@needs["langchain_google_genai"]
def test_gemini_text_llm_between_chat_chunks_is_kept():
    # GoogleGenerativeAI calls an inner ChatGoogleGenerativeAI with its own run, not a chat run of
    # this context, so the ChatOpenAI stream still open there does not claim its Gemini span.
    data = run_scenario("openai_gemini_llm_between_chunks")
    assert data["requests"] == 2
    assert data["genai_spans"] == 1


@needs["langchain_google_genai"]
@pytest.mark.parametrize("call", ["invoke", "ainvoke", "stream", "astream", "batch"])
def test_gemini_text_llm_call_keeps_its_gemini_span(call):
    # GoogleGenerativeAI (a text LLM) is left unmarked: its stream chunks carry no usage, so the
    # GenerateContent span is the only record of a streamed call's tokens. A call is never lost;
    # a non-streamed one is still counted on both spans (listed as a known limit).
    data = run_scenario(f"gemini_text_llm_{call}")
    requests = 2 if call == "batch" else 1
    assert data["requests"] == requests
    assert data["genai_spans"] == requests
    assert data["input_tokens"] >= requests * INPUT_TOKENS
    assert data["output_tokens"] >= requests * OUTPUT_TOKENS


@needs["langchain_aws"]
@pytest.mark.parametrize(("streaming", "marked"), [(False, True), (True, False)])
def test_chat_bedrock_stream_is_not_claimed(streaming, marked):
    # ChatBedrock's streams carry usage only for some providers (no closing metrics chunk for Cohere
    # or Titan), so a streamed call's Bedrock request is not marked as recorded by LangChain.
    data = run_scenario(f"bedrock_invoke_model_marks_{int(streaming)}")
    assert data["marked_requests"] == [marked]


@needs["langchain_aws"]
def test_bedrock_call_in_a_token_callback_is_kept():
    # A token callback's own Bedrock call is not the model's.
    data = run_scenario("bedrock_token_callback_call")
    assert data["requests"] == 2
    assert data["bedrock_spans"] == 1
    assert data["input_tokens"] == 2 * INPUT_TOKENS


@needs["langchain_openai"]
def test_raw_call_between_stream_chunks_is_kept():
    # The caller's own request, made while it reads a ChatOpenAI stream, is a separate call.
    data = run_scenario("openai_raw_call_between_chunks")
    assert data["requests"] == 2
    assert sorted(data["usage_scopes"]) == sorted([LANGCHAIN_SCOPE, OPENAI_SCOPE])


@needs["langchain_openai"]
def test_other_client_call_in_a_chat_openai_call_is_kept():
    # ChatOpenAI's marks name only OpenAI's client: an Anthropic call its request hook makes is its own.
    data = run_scenario("openai_request_hook_calls_anthropic")
    assert data["requests"] == 1
    assert data["usage_scopes"] == [LANGCHAIN_SCOPE]
    assert data["native_anthropic_spans"] == 1


@needs["langchain_openai"]
def test_raw_call_in_a_langchain_tool_is_kept():
    data = run_scenario("openai_raw_call_in_tool")
    assert data["requests"] == 1
    assert data["usage_scopes"] == [OPENAI_SCOPE]


@needs["langchain_openai"]
def test_provider_span_kept_when_the_langchain_span_is_not_recording():
    data = run_scenario("openai_langchain_not_recording")
    assert data["requests"] == 1
    assert data["usage_scopes"] == [OPENAI_SCOPE]


@needs["langchain_openai"]
def test_chat_openai_imported_before_initialize_is_covered():
    data = run_scenario("openai_import_before_initialize")
    assert data["requests"] == 1
    assert data["usage_scopes"] == [LANGCHAIN_SCOPE]
    assert data["provider_spans"] == 0


@needs["langchain_openai"]
def test_langchain_alone_is_unchanged():
    data = run_scenario("openai_langchain_only")
    assert data["requests"] == 1
    assert data["usage_scopes"] == [LANGCHAIN_SCOPE]


@needs["langchain_openai"]
def test_host_exporters_still_see_the_provider_span():
    data = run_scenario("openai_host_provider")
    assert data["usage_scopes"] == [LANGCHAIN_SCOPE]
    assert data["host_provider_spans"] == 1


@needs["agents"]
@pytest.mark.parametrize("scenario", ["chat_completions", "responses", "streamed"])
def test_agents_model_call_counts_once(scenario):
    data = run_scenario(f"agents_{scenario}")
    assert data["requests"] == 1
    assert data["usage_scopes"] == [AGENTS_SCOPE]
    assert data["input_tokens"] == INPUT_TOKENS
    assert data["output_tokens"] == OUTPUT_TOKENS
    assert data["provider_spans"] == 0


@needs["agents"]
def test_raw_call_in_an_agents_tool_is_kept():
    # A tool's own OpenAI request runs outside the agent's model span: a separate call.
    data = run_scenario("agents_raw_call_in_tool")
    assert data["requests"] == 3
    assert sorted(data["usage_scopes"]) == sorted([AGENTS_SCOPE, AGENTS_SCOPE, OPENAI_SCOPE])


@needs["agno"]
@pytest.mark.parametrize("scenario", ["run", "arun", "stream"])
def test_agno_model_call_counts_once(scenario):
    data = run_scenario(f"agno_{scenario}")
    assert data["requests"] == 1
    assert data["usage_scopes"] == [AGNO_SCOPE]
    assert data["input_tokens"] == INPUT_TOKENS
    assert data["output_tokens"] == OUTPUT_TOKENS
    assert data["provider_spans"] == 0


@needs["agno"]
def test_raw_call_in_an_agno_tool_is_kept():
    # Agno runs a tool between its model calls, outside their spans: the tool's request is its own.
    data = run_scenario("agno_raw_call_in_tool")
    assert data["requests"] == 3
    assert sorted(data["usage_scopes"]) == sorted([AGNO_SCOPE, AGNO_SCOPE, OPENAI_SCOPE])


@needs["pydantic_ai"]
@pytest.mark.parametrize("scenario", ["run", "stream"])
def test_pydantic_ai_model_call_counts_once(scenario):
    data = run_scenario(f"pydantic_ai_{scenario}")
    assert data["requests"] == 1
    assert data["usage_scopes"] == [PYDANTIC_AI_SCOPE]
    assert data["input_tokens"] == INPUT_TOKENS
    assert data["output_tokens"] == OUTPUT_TOKENS
    assert data["provider_spans"] == 0
    # The user and session the dropped client span carried are on the surviving span.
    assert data["trace_context_spans"] == 1


@needs["pydantic_ai"]
def test_raw_call_in_a_pydantic_ai_request_hook_is_kept():
    # A request hook runs inside the chat span before the request is made: its call is its own.
    data = run_scenario("pydantic_ai_raw_call_in_hook")
    assert data["requests"] == 2
    assert sorted(data["usage_scopes"]) == sorted([PYDANTIC_AI_SCOPE, OPENAI_SCOPE])


@needs["pydantic_ai"]
def test_raw_call_in_a_pydantic_ai_tool_is_kept():
    data = run_scenario("pydantic_ai_raw_call_in_tool")
    assert data["requests"] == 3
    assert sorted(data["usage_scopes"]) == sorted(
        [PYDANTIC_AI_SCOPE, PYDANTIC_AI_SCOPE, OPENAI_SCOPE]
    )


@needs["llama_index"]
@pytest.mark.parametrize("scenario", ["chat", "achat", "complete", "stream_chat"])
def test_llama_index_model_call_counts_once(scenario):
    data = run_scenario(f"llama_index_{scenario}")
    assert data["requests"] == 1
    assert data["usage_scopes"] == [LLAMA_INDEX_SCOPE]
    assert data["input_tokens"] == INPUT_TOKENS
    assert data["output_tokens"] == OUTPUT_TOKENS
    assert data["provider_spans"] == 0


@needs["llama_index"]
def test_custom_llm_calling_the_client_itself_is_kept():
    # A custom LLM's span has no token counts, so its client span is the only record of them.
    data = run_scenario("llama_index_custom_llm")
    assert data["requests"] == 1
    assert data["usage_scopes"] == [OPENAI_SCOPE]


@needs["llama_index"]
def test_raw_call_in_a_llama_index_tool_is_kept():
    # A FunctionTool span is not a model call, so the request made inside it is counted.
    data = run_scenario("llama_index_raw_call_in_tool")
    assert data["requests"] == 1
    assert data["usage_scopes"] == [OPENAI_SCOPE]


# --- Runs in the fresh process --------------------------------------------------------------------

MODEL = "gpt-4o-mini"
USAGE = {
    "prompt_tokens": INPUT_TOKENS,
    "completion_tokens": OUTPUT_TOKENS,
    "total_tokens": INPUT_TOKENS + OUTPUT_TOKENS,
}
COMPLETION = {
    "id": "chatcmpl-offline",
    "object": "chat.completion",
    "created": 0,
    "model": MODEL,
    "choices": [
        {
            "index": 0,
            "finish_reason": "stop",
            "message": {"role": "assistant", "content": "offline mock"},
        }
    ],
    "usage": USAGE,
}
RESPONSE = {
    "id": "resp_offline",
    "object": "response",
    "created_at": 0,
    "status": "completed",
    "model": MODEL,
    "output": [
        {
            "type": "message",
            "id": "msg_offline",
            "status": "completed",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "offline mock", "annotations": []}],
        }
    ],
    "usage": {
        "input_tokens": INPUT_TOKENS,
        "output_tokens": OUTPUT_TOKENS,
        "total_tokens": INPUT_TOKENS + OUTPUT_TOKENS,
        "input_tokens_details": {"cached_tokens": 0},
        "output_tokens_details": {"reasoning_tokens": 0},
    },
    "parallel_tool_calls": True,
    "tool_choice": "auto",
    "tools": [],
}
RAW_CALL = {"model": MODEL, "messages": [{"role": "user", "content": "offline mock request"}]}


CONVERSE = {
    "output": {"message": {"role": "assistant", "content": [{"text": "offline mock"}]}},
    "stopReason": "end_turn",
    "usage": {
        "inputTokens": INPUT_TOKENS,
        "outputTokens": OUTPUT_TOKENS,
        "totalTokens": INPUT_TOKENS + OUTPUT_TOKENS,
    },
    "metrics": {"latencyMs": 1},
}
# Claude's Messages API body, as Bedrock's InvokeModel returns it.
BEDROCK_CLAUDE = {
    "id": "msg_offline",
    "type": "message",
    "role": "assistant",
    "model": "claude-3-haiku-20240307",
    "content": [{"type": "text", "text": "offline mock"}],
    "stop_reason": "end_turn",
    "stop_sequence": None,
    "usage": {"input_tokens": INPUT_TOKENS, "output_tokens": OUTPUT_TOKENS},
}


def bedrock_event_stream(events=None):
    """A Bedrock stream reply in AWS's event stream framing (prelude, headers, payload, CRCs).

    The default is ConverseStream's; InvokeModelWithResponseStream sends ``chunk`` events.
    """
    import binascii
    import struct

    def header(name, value):
        name, value = name.encode(), value.encode()
        return bytes([len(name)]) + name + bytes([7]) + struct.pack(">H", len(value)) + value

    def message(event, payload):
        headers = (
            header(":event-type", event)
            + header(":content-type", "application/json")
            + header(":message-type", "event")
        )
        body = json.dumps(payload).encode()
        prelude = struct.pack(">II", 16 + len(headers) + len(body), len(headers))
        prelude += struct.pack(">I", binascii.crc32(prelude))
        out = prelude + headers + body
        return out + struct.pack(">I", binascii.crc32(out))

    return b"".join(
        message(event, payload)
        for event, payload in events
        or (
            ("messageStart", {"role": "assistant"}),
            ("contentBlockDelta", {"contentBlockIndex": 0, "delta": {"text": "offline mock"}}),
            ("contentBlockStop", {"contentBlockIndex": 0}),
            ("messageStop", {"stopReason": "end_turn"}),
            ("metadata", {"usage": CONVERSE["usage"], "metrics": {"latencyMs": 1}}),
        )
    )


def invoke_model_stream():
    """InvokeModelWithResponseStream's reply for a Claude model: each chunk wraps one event."""
    import base64

    events = (
        {"type": "message_start", "message": {**BEDROCK_CLAUDE, "content": []}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "hi"}},
        {
            "type": "message_stop",
            # Bedrock adds the call's metrics to the last chunk.
            "amazon-bedrock-invocationMetrics": {
                "inputTokenCount": INPUT_TOKENS,
                "outputTokenCount": OUTPUT_TOKENS,
                "invocationLatency": 1,
                "firstByteLatency": 1,
            },
        },
    )
    return bedrock_event_stream(
        ("chunk", {"bytes": base64.b64encode(json.dumps(event).encode()).decode()})
        for event in events
    )


GEMINI = {
    "candidates": [
        {"content": {"role": "model", "parts": [{"text": "offline mock"}]}, "finishReason": "STOP"}
    ],
    "usageMetadata": {
        "promptTokenCount": INPUT_TOKENS,
        "candidatesTokenCount": OUTPUT_TOKENS,
        "totalTokenCount": INPUT_TOKENS + OUTPUT_TOKENS,
    },
    "modelVersion": "gemini-2.0-flash",
}


def _sse(body):
    chunk = {
        "id": "chatcmpl-offline",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": MODEL,
    }
    events = [
        {**chunk, "choices": [{"index": 0, "delta": {"role": "assistant", "content": "offline"}}]},
        {
            **chunk,
            "choices": [{"index": 0, "delta": {"content": " mock"}, "finish_reason": "stop"}],
            # Groq reports a stream's usage here, on its last chunk.
            "x_groq": {"usage": USAGE},
        },
    ]
    if (body.get("stream_options") or {}).get("include_usage"):
        events.append({**chunk, "choices": [], "usage": USAGE})
    return "".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n"


class Offline:
    """OpenAI and Groq clients on a mocked transport."""

    def __init__(self):
        self.requests = []
        # Answers for an agent run, in order; a completion once they run out.
        self.agent_replies = []
        self.marked = []

    def respond(self, request, *, is_async=False):
        import httpx

        self.requests.append(request)
        body = json.loads(request.content)
        if request.url.path.endswith("/responses"):
            return httpx.Response(200, json=RESPONSE)
        if self.agent_replies:
            return httpx.Response(200, json=self.agent_replies.pop(0))
        if body.get("stream"):
            # An unread body, as from the network: a stream's usage is recorded while it is read.
            data = _sse(body).encode()

            async def chunks():
                yield data

            content = chunks() if is_async else iter([data])
            return httpx.Response(
                200, content=content, headers={"content-type": "text/event-stream"}
            )
        return httpx.Response(200, json=COMPLETION)

    def _http(self, is_async):
        import httpx

        if is_async:
            return httpx.AsyncClient(
                transport=httpx.MockTransport(lambda r: self.respond(r, is_async=True))
            )
        return httpx.Client(transport=httpx.MockTransport(self.respond))

    def openai(self, *, is_async=False):
        import openai

        cls = openai.AsyncOpenAI if is_async else openai.OpenAI
        return cls(api_key="offline-placeholder", max_retries=0, http_client=self._http(is_async))

    def chat_openai(self, **options):
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=MODEL,
            api_key="offline-placeholder",
            max_retries=0,
            http_client=self._http(False),
            http_async_client=self._http(True),
            # Report a stream's usage, as ChatOpenAI does by default against OpenAI's own API.
            stream_usage=True,
            **options,
        )

    def chat_google_genai(self):
        """ChatGoogleGenerativeAI against a Gemini API on localhost: it builds its own client."""
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model="gemini-2.0-flash",
            google_api_key="offline-placeholder",
            base_url=self.gemini_url(),
        )

    def gemini_url(self):
        import threading
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        offline = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers["content-length"]))
                offline.requests.append(self.path)
                if ":streamGenerateContent" in self.path:
                    body, kind = f"data: {json.dumps(GEMINI)}\r\n\r\n", "text/event-stream"
                else:
                    body, kind = json.dumps(GEMINI), "application/json"
                data = body.encode()
                self.send_response(200)
                self.send_header("content-type", kind)
                self.send_header("content-length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        return f"http://127.0.0.1:{server.server_port}"

    def chat_bedrock(self, api, **options):
        """ChatBedrockConverse or ChatBedrock on a boto3 client pointed at a local Bedrock."""
        import threading
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        import boto3

        # ChatBedrockConverse also builds a Bedrock control-plane client, from the environment.
        os.environ.update(
            AWS_ACCESS_KEY_ID="offline-placeholder",
            AWS_SECRET_ACCESS_KEY="offline-placeholder",
            AWS_DEFAULT_REGION="us-east-1",
        )
        offline = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers["content-length"]))
                offline.requests.append(self.path)
                if self.path.endswith("/converse-stream"):
                    data, kind = bedrock_event_stream(), "application/vnd.amazon.eventstream"
                elif self.path.endswith("/invoke-with-response-stream"):
                    data, kind = invoke_model_stream(), "application/vnd.amazon.eventstream"
                elif self.path.endswith("/converse"):
                    data, kind = json.dumps(CONVERSE).encode(), "application/json"
                else:
                    data, kind = json.dumps(BEDROCK_CLAUDE).encode(), "application/json"
                self.send_response(200)
                self.send_header("content-type", kind)
                self.send_header("content-length", str(len(data)))
                # Bedrock reports InvokeModel's usage in headers, where ChatBedrock reads it.
                self.send_header("x-amzn-bedrock-input-token-count", str(INPUT_TOKENS))
                self.send_header("x-amzn-bedrock-output-token-count", str(OUTPUT_TOKENS))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        client = boto3.client(
            "bedrock-runtime", endpoint_url=f"http://127.0.0.1:{server.server_port}"
        )
        model = "anthropic.claude-3-haiku-20240307-v1:0"
        if api == "converse":
            from langchain_aws import ChatBedrockConverse

            return ChatBedrockConverse(model=model, client=client, **options)
        from langchain_aws import ChatBedrock

        return ChatBedrock(model_id=model, client=client, **options)

    def chat_groq(self):
        from langchain_groq import ChatGroq

        return ChatGroq(
            model="llama-3.1-8b-instant",
            api_key="offline-placeholder",
            max_retries=0,
            http_client=self._http(False),
            http_async_client=self._http(True),
        )


def summarize(offline, exporter, **extra):
    spans = exporter.get_finished_spans()
    usage = [s for s in spans if "llm.token_count.prompt" in s.attributes]
    return {
        "requests": len(offline.requests),
        "usage_scopes": [s.instrumentation_scope.name for s in usage],
        "input_tokens": sum(s.attributes["llm.token_count.prompt"] for s in usage),
        "output_tokens": sum(s.attributes.get("llm.token_count.completion", 0) for s in usage),
        "provider_spans": sum(
            s.instrumentation_scope.name in (OPENAI_SCOPE, GROQ_SCOPE) for s in spans
        ),
        "marked_requests": offline.marked,
        "bedrock_spans": sum(
            s.instrumentation_scope.name == "openinference.instrumentation.bedrock" for s in spans
        ),
        "genai_spans": sum(
            s.instrumentation_scope.name == "openinference.instrumentation.google_genai"
            for s in spans
        ),
        "native_anthropic_spans": sum(
            s.instrumentation_scope.name == NATIVE_ANTHROPIC_SCOPE for s in spans
        ),
        "content_spans": sum(
            "input.value" in s.attributes and "output.value" in s.attributes for s in usage
        ),
        "trace_context_spans": sum(
            s.attributes.get("traceroot.trace.user_id") == "offline-user"
            and s.attributes.get("traceroot.trace.session_id") == "offline-session"
            for s in usage
        ),
        "context_spans": sum(
            s.attributes.get("user.id") == "offline-user"
            and s.attributes.get("session.id") == "offline-session"
            for s in usage
        ),
        **extra,
    }


def twice(call):
    """Two calls with identical usage, flushed in between to catch batch-dependent deduplication."""
    import traceroot

    call()
    traceroot.flush()
    call()


async def _gather(*calls):
    await asyncio.gather(*calls)


def run_two_calls(scenario, chat):
    def drain():
        return list(chat.stream("hi"))

    async def adrain():
        return [chunk async for chunk in chat.astream("hi")]

    if scenario == "ainvoke":
        asyncio.run(_gather(chat.ainvoke("hi"), chat.ainvoke("hi")))
    elif scenario == "astream":
        asyncio.run(_gather(adrain(), adrain()))
    elif scenario == "stream":
        twice(drain)
    elif scenario == "batch":
        chat.batch(["hi", "hi"])
    else:
        twice(lambda: chat.invoke("hi"))


def run_langchain(scenario, offline):
    if scenario.startswith("groq_"):
        run_two_calls(scenario.removeprefix("groq_"), offline.chat_groq())
        return
    if scenario.startswith("gemini_text_llm_"):
        from langchain_google_genai import GoogleGenerativeAI

        llm = GoogleGenerativeAI(
            model="gemini-2.0-flash",
            google_api_key="offline-placeholder",
            base_url=offline.gemini_url(),
        )
        call = scenario.removeprefix("gemini_text_llm_")
        if call == "invoke":
            llm.invoke("hi")
        elif call == "ainvoke":
            asyncio.run(llm.ainvoke("hi"))
        elif call == "stream":
            list(llm.stream("hi"))
        elif call == "astream":

            async def drain():
                return [chunk async for chunk in llm.astream("hi")]

            asyncio.run(drain())
        else:
            llm.batch(["hi", "hi"])
        return
    if scenario.startswith("gemini_"):
        run_two_calls(scenario.removeprefix("gemini_"), offline.chat_google_genai())
        return
    if scenario.startswith("bedrock_invoke_model_marks_"):
        from traceroot.transport.span_processor import _recording_span

        chat = offline.chat_bedrock("invoke_model", streaming=scenario.endswith("_1"))
        # Whether the request goes out while the call is marked as recorded by LangChain.
        chat.client.meta.events.register(
            "before-send.bedrock-runtime.*",
            lambda **_: offline.marked.append(_recording_span.get() is not None),
        )
        chat.invoke("hi")
        return
    if scenario == "bedrock_token_callback_call":
        from langchain_core.callbacks import BaseCallbackHandler

        chat = offline.chat_bedrock("converse")

        class Guard(BaseCallbackHandler):
            """Checks the first streamed token with a Bedrock call of its own."""

            calls = 0

            def on_llm_new_token(self, token, **kwargs):
                if token and not Guard.calls:
                    Guard.calls += 1
                    chat.client.converse(
                        modelId="anthropic.claude-3-haiku-20240307-v1:0",
                        messages=[{"role": "user", "content": [{"text": "check"}]}],
                    )

        list(chat.stream("hi", config={"callbacks": [Guard()]}))
        return
    if scenario.startswith("bedrock_"):
        api, _, call = scenario.removeprefix("bedrock_").rpartition("_")
        run_two_calls(call, offline.chat_bedrock(api))
        return
    scenario = scenario.removeprefix("openai_")
    if scenario in CHAT_OPENAI_SCENARIOS:
        options = {
            "invoke_streaming": {"streaming": True},
            "responses_api": {"use_responses_api": True},
        }.get(scenario, {})
        run_two_calls(scenario, offline.chat_openai(**options))
    elif scenario == "gemini_llm_between_chunks":
        from langchain_google_genai import GoogleGenerativeAI

        llm = GoogleGenerativeAI(
            model="gemini-2.0-flash",
            google_api_key="offline-placeholder",
            base_url=offline.gemini_url(),
        )
        for index, _ in enumerate(offline.chat_openai().stream("hi")):
            if index == 0:
                llm.invoke("hi")
    elif scenario == "raw_call_between_chunks":
        client = offline.openai()
        for index, _ in enumerate(offline.chat_openai().stream("hi")):
            if index == 0:
                client.chat.completions.create(**RAW_CALL)
    elif scenario == "raw_call_in_tool":
        from langchain_core.tools import tool

        client = offline.openai()

        @tool
        def lookup(query: str) -> str:
            """Look something up."""
            return client.chat.completions.create(**RAW_CALL).choices[0].message.content

        lookup.invoke({"query": "hi"})
    elif scenario == "request_hook_calls_anthropic":
        import httpx
        from langchain_openai import ChatOpenAI

        def check(request):
            anthropic_client().messages.create(**ANTHROPIC_CALL)

        hooked = httpx.Client(
            transport=httpx.MockTransport(offline.respond), event_hooks={"request": [check]}
        )
        ChatOpenAI(
            model=MODEL, api_key="offline-placeholder", max_retries=0, http_client=hooked
        ).invoke("hi")
    else:
        offline.chat_openai().invoke("hi")


ANTHROPIC_CALL = {
    "model": "claude-sonnet-4-6",
    "max_tokens": 100,
    "messages": [{"role": "user", "content": "offline mock request"}],
}
ANTHROPIC_MESSAGE = {
    "id": "msg_offline",
    "type": "message",
    "role": "assistant",
    "content": [{"type": "text", "text": "offline mock"}],
    "model": "claude-sonnet-4-6",
    "stop_reason": "end_turn",
    "stop_sequence": None,
    "usage": {"input_tokens": INPUT_TOKENS, "output_tokens": OUTPUT_TOKENS},
}


def anthropic_client():
    import anthropic
    import httpx2

    transport = httpx2.MockTransport(lambda _request: httpx2.Response(200, json=ANTHROPIC_MESSAGE))
    return anthropic.Anthropic(
        api_key="offline-placeholder", max_retries=0, http_client=httpx2.Client(transport=transport)
    )


def run_agents(scenario, offline):
    from agents import (
        Agent,
        OpenAIChatCompletionsModel,
        OpenAIResponsesModel,
        Runner,
        function_tool,
        set_tracing_disabled,
    )

    # Only the OpenInference processor, not the Agents SDK's own exporter, which needs a real key.
    set_tracing_disabled(False)
    from agents.tracing import set_trace_processors

    set_trace_processors([])
    from openinference.instrumentation.openai_agents import OpenAIAgentsInstrumentor

    OpenAIAgentsInstrumentor().uninstrument()
    OpenAIAgentsInstrumentor().instrument()

    client = offline.openai(is_async=True)
    if scenario == "agents_responses":
        model = OpenAIResponsesModel(model=MODEL, openai_client=client)
    else:
        model = OpenAIChatCompletionsModel(model=MODEL, openai_client=client)
    tools = []
    if scenario == "agents_raw_call_in_tool":
        raw = offline.openai()

        @function_tool
        def lookup(query: str) -> str:
            """Look something up."""
            return raw.chat.completions.create(**RAW_CALL).choices[0].message.content

        tools = [lookup]
        call = {"id": "call_1", "type": "function"}
        call["function"] = {"name": "lookup", "arguments": json.dumps({"query": "hi"})}
        message = {"role": "assistant", "content": None, "tool_calls": [call]}
        first = {**COMPLETION, "choices": [{"index": 0, "finish_reason": "tool_calls"}]}
        first["choices"][0]["message"] = message
        offline.agent_replies = [first]
    agent = Agent(name="offline", instructions="Answer.", model=model, tools=tools)
    if scenario == "agents_streamed":

        async def drain():
            result = Runner.run_streamed(agent, "hi")
            async for _ in result.stream_events():
                pass

        asyncio.run(drain())
    else:
        Runner.run_sync(agent, "hi")


def _tool_call_reply():
    reply = json.loads(json.dumps(COMPLETION))
    reply["choices"][0]["message"] = {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "call_offline",
                "type": "function",
                "function": {"name": "lookup", "arguments": json.dumps({"query": "hi"})},
            }
        ],
    }
    reply["choices"][0]["finish_reason"] = "tool_calls"
    return reply


def run_agno(scenario, offline):
    from agno.agent import Agent
    from agno.models.openai import OpenAIChat

    model = OpenAIChat(
        id=MODEL, client=offline.openai(), async_client=offline.openai(is_async=True)
    )
    if scenario == "agno_raw_call_in_tool":
        client = offline.openai()

        def lookup(query: str) -> str:
            """Look something up."""
            return client.chat.completions.create(**RAW_CALL).choices[0].message.content

        offline.agent_replies.append(_tool_call_reply())
        Agent(model=model, tools=[lookup]).run("hi")
    elif scenario == "agno_arun":
        asyncio.run(Agent(model=model).arun("hi"))
    elif scenario == "agno_stream":
        list(Agent(model=model).run("hi", stream=True))
    else:
        Agent(model=model).run("hi")


def run_pydantic_ai(scenario, offline):
    from pydantic_ai import Agent
    from pydantic_ai.models.openai import OpenAIChatModel
    from pydantic_ai.providers.openai import OpenAIProvider

    provider = OpenAIProvider(openai_client=offline.openai(is_async=True))
    agent = Agent(OpenAIChatModel(MODEL, provider=provider))
    if scenario == "pydantic_ai_raw_call_in_tool":
        client = offline.openai()

        @agent.tool_plain
        def lookup(query: str) -> str:
            """Look something up."""
            return client.chat.completions.create(**RAW_CALL).choices[0].message.content

        offline.agent_replies.append(_tool_call_reply())
        agent.run_sync("hi")
    elif scenario == "pydantic_ai_raw_call_in_hook":
        from pydantic_ai.capabilities import AbstractCapability

        client = offline.openai()

        class Moderate(AbstractCapability):
            async def before_model_request(self, ctx, request_context):
                client.chat.completions.create(**RAW_CALL)
                return request_context

        Agent(OpenAIChatModel(MODEL, provider=provider), capabilities=[Moderate()]).run_sync("hi")
    elif scenario == "pydantic_ai_stream":

        async def drain():
            async with agent.run_stream("hi") as result:
                return await result.get_output()

        asyncio.run(drain())
    else:
        agent.run_sync("hi")


def run_llama_index(scenario, offline):
    from llama_index.core.llms import ChatMessage
    from llama_index.llms.openai import OpenAI

    llm = OpenAI(
        model=MODEL,
        api_key="offline-placeholder",
        max_retries=0,
        http_client=offline._http(False),
        async_http_client=offline._http(True),
    )
    messages = [ChatMessage(role="user", content="hi")]
    if scenario == "llama_index_raw_call_in_tool":
        from llama_index.core.tools import FunctionTool

        client = offline.openai()

        def lookup(query: str) -> str:
            """Look something up."""
            return client.chat.completions.create(**RAW_CALL).choices[0].message.content

        FunctionTool.from_defaults(fn=lookup).call(query="hi")
    elif scenario == "llama_index_custom_llm":
        from llama_index.core.llms import CompletionResponse, CustomLLM, LLMMetadata
        from llama_index.core.llms.callbacks import llm_completion_callback

        client = offline.openai()

        class OwnClientLLM(CustomLLM):
            @property
            def metadata(self):
                return LLMMetadata()

            @llm_completion_callback()
            def complete(self, prompt, formatted=False, **kwargs):
                reply = client.chat.completions.create(**RAW_CALL)
                return CompletionResponse(text=reply.choices[0].message.content)

            @llm_completion_callback()
            def stream_complete(self, prompt, formatted=False, **kwargs):
                raise NotImplementedError

        OwnClientLLM().complete("hi")
    elif scenario == "llama_index_achat":
        asyncio.run(llm.achat(messages))
    elif scenario == "llama_index_complete":
        llm.complete("hi")
    elif scenario == "llama_index_stream_chat":
        list(llm.stream_chat(messages))
    else:
        llm.chat(messages)


def run_mock(scenario):
    from openinference.instrumentation import using_attributes
    from opentelemetry import trace
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    import traceroot
    from traceroot import Integration

    exporter = InMemorySpanExporter()
    host_exporter = InMemorySpanExporter()
    offline = Offline()
    extra = {}
    if scenario == "openai_host_provider":
        host_provider = TracerProvider()
        host_provider.add_span_processor(SimpleSpanProcessor(host_exporter))
        trace.set_tracer_provider(host_provider)
    if scenario.startswith("agents_"):
        integrations = [Integration.OPENAI_AGENTS, Integration.OPENAI]
    elif scenario.startswith("agno_"):
        integrations = [Integration.AGNO, Integration.OPENAI]
    elif scenario.startswith("pydantic_ai_"):
        integrations = [Integration.PYDANTIC_AI, Integration.OPENAI]
    elif scenario.startswith("llama_index_"):
        integrations = [Integration.LLAMA_INDEX, Integration.OPENAI]
    elif scenario.startswith("groq_"):
        integrations = [Integration.LANGCHAIN, Integration.GROQ]
    elif scenario.startswith("gemini_"):
        integrations = [Integration.LANGCHAIN, Integration.GOOGLE_GENAI]
    elif scenario.startswith("bedrock_"):
        integrations = [Integration.LANGCHAIN, Integration.BEDROCK]
    elif scenario == "openai_langchain_only":
        integrations = [Integration.LANGCHAIN]
    elif scenario == "openai_gemini_llm_between_chunks":
        integrations = [Integration.LANGCHAIN, Integration.OPENAI, Integration.GOOGLE_GENAI]
    else:
        integrations = [Integration.LANGCHAIN, Integration.OPENAI]
    if scenario == "openai_import_before_initialize":
        import langchain_openai  # noqa: F401
    with patch("traceroot.transport.span_processor.OTLPSpanExporter", return_value=exporter):
        traceroot.initialize(
            api_key="offline-placeholder",
            host_url="http://offline.invalid",
            git_repo="offline/mock",
            git_ref="offline",
            integrations=integrations,
        )
        if scenario == "openai_langchain_not_recording":
            from openinference.instrumentation.langchain import LangChainInstrumentor
            from opentelemetry.sdk.trace.sampling import ALWAYS_OFF

            LangChainInstrumentor().uninstrument()
            LangChainInstrumentor().instrument(tracer_provider=TracerProvider(sampler=ALWAYS_OFF))

        with using_attributes(user_id="offline-user", session_id="offline-session"):
            if scenario.startswith("agents_"):
                run_agents(scenario, offline)
            elif scenario.startswith("agno_"):
                run_agno(scenario, offline)
            elif scenario.startswith("pydantic_ai_"):
                run_pydantic_ai(scenario, offline)
            elif scenario.startswith("llama_index_"):
                run_llama_index(scenario, offline)
            else:
                run_langchain(scenario, offline)

        traceroot.flush()
        if scenario == "openai_host_provider":
            extra["host_provider_spans"] = sum(
                s.instrumentation_scope.name == OPENAI_SCOPE
                for s in host_exporter.get_finished_spans()
            )
        print(json.dumps(summarize(offline, exporter, **extra)))
        traceroot.shutdown()


if __name__ == "__main__":
    run_mock(sys.argv[1])
