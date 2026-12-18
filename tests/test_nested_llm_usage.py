"""Regression tests: one model call counted by both a framework integration and its provider's.

LangChain's ChatOpenAI and ChatGroq, the OpenAI Agents SDK, Agno, Pydantic AI and LlamaIndex record
each model call as an LLM span with token counts. With the provider's integration also enabled (OPENAI or GROQ), the client records
the same call again inside it, and traceroot would price both.

Each scenario runs in a fresh process, because tracer providers and instrumentation are process-wide.
"""

import asyncio
import importlib.metadata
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
AGNO_SCOPE = "openinference.instrumentation.agno"
PYDANTIC_AI_SCOPE = "pydantic-ai"
LLAMA_INDEX_SCOPE = "openinference.instrumentation.llama_index"
AGENT_FRAMEWORK_SCOPE = "agent_framework"
DSPY_SCOPE = "openinference.instrumentation.dspy"
INPUT_TOKENS = 598
OUTPUT_TOKENS = 53

needs = {
    module: pytest.mark.skipif(
        importlib.util.find_spec(module) is None, reason=f"{module} not installed"
    )
    for module in (
        "langchain_openai",
        "langchain_groq",
        "agents",
        "agno",
        "pydantic_ai",
        "llama_index",
        "agent_framework_openai",
        "dspy",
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


@needs["langchain_openai"]
def test_raw_call_between_stream_chunks_is_kept():
    # The caller's own request, made while it reads a ChatOpenAI stream, is a separate call.
    data = run_scenario("openai_raw_call_between_chunks")
    assert data["requests"] == 2
    assert sorted(data["usage_scopes"]) == sorted([LANGCHAIN_SCOPE, OPENAI_SCOPE])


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


@needs["agent_framework_openai"]
@pytest.mark.parametrize(
    "scenario", ["responses", "chat_completions", "stream", "embeddings", "old_semconv"]
)
def test_agent_framework_model_call_counts_once(scenario):
    data = run_scenario(f"agent_framework_{scenario}")
    assert data["requests"] == 1
    assert data["usage_scopes"] == [AGENT_FRAMEWORK_SCOPE]
    assert data["input_tokens"] == INPUT_TOKENS
    assert data["output_tokens"] == (0 if scenario == "embeddings" else OUTPUT_TOKENS)
    assert data["provider_spans"] == 0
    # The user and session the dropped client span carried are on the surviving span.
    assert data["trace_context_spans"] == 1


@needs["agent_framework_openai"]
def test_raw_call_in_an_agent_framework_tool_is_kept():
    # Agent Framework runs a tool between its chat spans, under the agent span: its call is its own.
    data = run_scenario("agent_framework_raw_call_in_tool")
    assert data["requests"] == 3
    assert sorted(data["usage_scopes"]) == sorted(
        [AGENT_FRAMEWORK_SCOPE, AGENT_FRAMEWORK_SCOPE, OPENAI_SCOPE]
    )


@needs["agent_framework_openai"]
def test_client_span_kept_under_a_custom_agent_framework_client():
    # A chat client of the user's own reports whatever usage it fills in, maybe none, so the
    # client span it makes stays the record of the call.
    data = run_scenario("agent_framework_custom_client")
    assert data["requests"] == 1
    assert data["usage_scopes"] == [OPENAI_SCOPE]


@needs["dspy"]
@pytest.mark.skipif(
    importlib.util.find_spec("dspy") is not None
    and (
        not hasattr(importlib.import_module("dspy.clients.base_lm").BaseLM, "update_history")
        or tuple(int(n) for n in importlib.metadata.version("dspy").split(".")[:2]) >= (3, 5)
    ),
    reason="DSPy 2.6 has no update_history, and 3.5 keeps only the total in it",
)
def test_dspy_lm_call_records_its_usage():
    # Before, the LM span had no token counts and ingest estimated them from its text.
    data = run_scenario("dspy_alone")
    assert data["requests"] == 1
    assert data["usage_scopes"] == [DSPY_SCOPE]
    assert data["input_tokens"] == INPUT_TOKENS
    assert data["output_tokens"] == OUTPUT_TOKENS


def _dspy_version():
    if importlib.util.find_spec("dspy") is None:
        return (0, 0)
    return tuple(int(n) for n in importlib.metadata.version("dspy").split(".")[:2])


@needs["dspy"]
@pytest.mark.skipif(
    _dspy_version() >= (3, 4), reason="DSPy 3.4 calls providers without the OpenAI client"
)
@pytest.mark.parametrize("scenario", ["call", "acall", "no_history"])
def test_dspy_model_call_counts_once(scenario):
    data = run_scenario(f"dspy_{scenario}")
    assert data["requests"] == 1
    assert data["usage_scopes"] == [DSPY_SCOPE]
    assert data["input_tokens"] == INPUT_TOKENS
    assert data["output_tokens"] == OUTPUT_TOKENS
    assert data["provider_spans"] == 0
    # DSPy's span reads using_attributes itself, so the user and session stay on the trace.
    assert data["context_spans"] == 1


@needs["dspy"]
@pytest.mark.skipif(
    _dspy_version() >= (3, 4), reason="DSPy 3.4 calls providers without the OpenAI client"
)
def test_two_requests_in_one_dspy_lm_call_count_twice():
    data = run_scenario("dspy_two_requests")
    assert data["requests"] == 2
    assert data["usage_scopes"] == [DSPY_SCOPE]
    assert data["input_tokens"] == 2 * INPUT_TOKENS
    assert data["output_tokens"] == 2 * OUTPUT_TOKENS


@needs["dspy"]
@pytest.mark.skipif(
    _dspy_version() >= (3, 4), reason="DSPy 3.4 calls providers without the OpenAI client"
)
def test_client_span_kept_under_a_dspy_span_traceroot_does_not_export():
    # The user's own DSPy instrumentation on another provider, with only Integration.OPENAI on.
    data = run_scenario("dspy_foreign_instrumentation")
    assert data["requests"] == 1
    assert data["usage_scopes"] == [OPENAI_SCOPE]
    assert data["input_tokens"] == INPUT_TOKENS


@needs["dspy"]
@pytest.mark.skipif(
    _dspy_version() >= (3, 5), reason="DSPy 3.5's adapters reject this offline reply"
)
def test_client_span_kept_under_a_custom_dspy_lm():
    # OpenInference opens no LM span for a custom LM, so its client span is the record of the call.
    data = run_scenario("dspy_custom_lm")
    assert data["requests"] == 1
    assert data["usage_scopes"] == [OPENAI_SCOPE]
    assert data["input_tokens"] == INPUT_TOKENS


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
EMBEDDINGS = {
    "object": "list",
    "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2]}],
    "model": "text-embedding-3-small",
    "usage": {"prompt_tokens": INPUT_TOKENS, "total_tokens": INPUT_TOKENS},
}
RAW_CALL = {"model": MODEL, "messages": [{"role": "user", "content": "offline mock request"}]}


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

    def respond(self, request, *, is_async=False):
        import httpx

        self.requests.append(request)
        body = json.loads(request.content)
        if request.url.path.endswith("/responses"):
            return httpx.Response(200, json=RESPONSE)
        if request.url.path.endswith("/embeddings"):
            return httpx.Response(200, json=EMBEDDINGS)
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
    # The backend takes no usage from an invoke_agent span (Agent Framework's repeats its chat
    # spans' tokens), so neither does this count.
    usage = [
        s
        for s in spans
        if "llm.token_count.prompt" in s.attributes
        and s.attributes.get("gen_ai.operation.name") != "invoke_agent"
    ]
    return {
        "requests": len(offline.requests),
        "usage_scopes": [s.instrumentation_scope.name for s in usage],
        "input_tokens": sum(s.attributes["llm.token_count.prompt"] for s in usage),
        "output_tokens": sum(s.attributes.get("llm.token_count.completion", 0) for s in usage),
        "provider_spans": sum(
            s.instrumentation_scope.name in (OPENAI_SCOPE, GROQ_SCOPE) for s in spans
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
    scenario = scenario.removeprefix("openai_")
    if scenario in CHAT_OPENAI_SCENARIOS:
        options = {
            "invoke_streaming": {"streaming": True},
            "responses_api": {"use_responses_api": True},
        }.get(scenario, {})
        run_two_calls(scenario, offline.chat_openai(**options))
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
    else:
        offline.chat_openai().invoke("hi")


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


def run_agent_framework(scenario, offline):
    from agent_framework.openai import (
        OpenAIChatClient,
        OpenAIChatCompletionClient,
        OpenAIEmbeddingClient,
    )

    client = offline.openai(is_async=True)
    if scenario == "agent_framework_embeddings":
        embedder = OpenAIEmbeddingClient(model="text-embedding-3-small", async_client=client)
        asyncio.run(embedder.get_embeddings(["hi"]))
        return
    if scenario == "agent_framework_custom_client":
        from agent_framework import BaseChatClient, ChatResponse, Message
        from agent_framework.observability import ChatTelemetryLayer

        class OwnClient(ChatTelemetryLayer, BaseChatClient):
            OTEL_PROVIDER_NAME = "own"

            async def _inner_get_response(self, *, messages, options, **kwargs):
                reply = await client.chat.completions.create(**RAW_CALL)
                return ChatResponse(
                    messages=[Message("assistant", [reply.choices[0].message.content])]
                )

        asyncio.run(OwnClient().as_agent().run("hi"))
        return
    if scenario == "agent_framework_responses":
        chat = OpenAIChatClient(model=MODEL, async_client=client)
    else:
        chat = OpenAIChatCompletionClient(model=MODEL, async_client=client)
    tools = []
    if scenario == "agent_framework_raw_call_in_tool":
        raw = offline.openai()

        def lookup(query: str) -> str:
            """Look something up."""
            return raw.chat.completions.create(**RAW_CALL).choices[0].message.content

        tools = [lookup]
        offline.agent_replies.append(_tool_call_reply())
    agent = chat.as_agent(tools=tools)

    async def stream():
        return [update async for update in agent.run("hi", stream=True)]

    asyncio.run(stream() if scenario == "agent_framework_stream" else agent.run("hi"))


def _serve(offline, reply):
    """An OpenAI-compatible endpoint on localhost. DSPy deep-copies an LM call's options from 3.4,
    so it cannot be handed an OpenAI client on a mocked transport."""
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            offline.requests.append(self.rfile.read(int(self.headers["content-length"])))
            body = json.dumps(reply).encode()
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{server.server_port}/v1"


def run_dspy(scenario, offline):
    import dspy

    reply = json.loads(json.dumps(COMPLETION))
    reply["choices"][0]["message"]["content"] = "[[ ## answer ## ]]\nParis\n\n[[ ## completed ## ]]"
    lm = dspy.LM(
        f"openai/{MODEL}",
        api_key="offline-placeholder",
        api_base=_serve(offline, reply),
        cache=False,
        num_retries=0,
    )
    predict = dspy.Predict("question -> answer")
    question = "What is the capital of France?"
    if scenario == "dspy_custom_lm":
        offline.agent_replies.append(reply)
        client = offline.openai()

        class OwnLM(dspy.BaseLM):
            def forward(self, prompt=None, messages=None, **kwargs):
                return client.chat.completions.create(model=MODEL, messages=messages)

        lm = OwnLM(MODEL)
    elif scenario == "dspy_two_requests":

        class TwiceLM(dspy.LM):
            def forward(self, *args, **kwargs):
                super().forward(*args, **kwargs)
                return super().forward(*args, **kwargs)

        lm = TwiceLM(
            lm.model,
            api_key="offline-placeholder",
            api_base=lm.kwargs["api_base"],
            cache=False,
            num_retries=0,
        )
    elif scenario == "dspy_foreign_instrumentation":
        from openinference.instrumentation.dspy import DSPyInstrumentor
        from opentelemetry.sdk.trace import TracerProvider

        DSPyInstrumentor().instrument(tracer_provider=TracerProvider())
    # With history off, DSPy records no usage of its own: the client span's is all there is.
    with dspy.context(lm=lm, disable_history=scenario == "dspy_no_history"):
        if scenario == "dspy_acall":
            asyncio.run(predict.acall(question=question))
        else:
            predict(question=question)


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
    elif scenario.startswith("agent_framework_"):
        integrations = [Integration.AGENT_FRAMEWORK, Integration.OPENAI]
    elif scenario == "dspy_alone":
        integrations = [Integration.DSPY]
    elif scenario == "dspy_foreign_instrumentation":
        integrations = [Integration.OPENAI]
    elif scenario.startswith("dspy_"):
        integrations = [Integration.DSPY, Integration.OPENAI]
    elif scenario.startswith("groq_"):
        integrations = [Integration.LANGCHAIN, Integration.GROQ]
    elif scenario == "openai_langchain_only":
        integrations = [Integration.LANGCHAIN]
    else:
        integrations = [Integration.LANGCHAIN, Integration.OPENAI]
    if scenario == "agent_framework_old_semconv":
        # Agent Framework then names the provider in gen_ai.system instead of gen_ai.provider.name.
        os.environ["OTEL_SEMCONV_STABILITY_OPT_IN"] = "http"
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
            elif scenario.startswith("agent_framework_"):
                run_agent_framework(scenario, offline)
            elif scenario.startswith("dspy_"):
                run_dspy(scenario, offline)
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
