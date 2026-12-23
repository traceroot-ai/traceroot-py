"""A minimal local stand-in for an OpenAI-compatible /v1 streaming endpoint
(the shape vLLM and Ollama's /v1 use), for tests/test_openai_stream_spans.py.

stdlib only -- no network access, no real OpenAI account.
"""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MODEL = "qwen3:8b"
TOOL_NAME = "get_weather"
TOOL_ARGS_JSON = json.dumps({"city": "Cairo", "unit": "c"})
TEXT_ANSWER = "It is sunny in Cairo."
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": TOOL_NAME,
            "description": "Get the current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                    "unit": {"type": "string", "enum": ["c", "f"]},
                },
                "required": ["city"],
            },
        },
    }
]


def _chunk(choices: list[dict]) -> bytes:
    payload = {
        "id": "chatcmpl-fake",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": MODEL,
        "choices": choices,
    }
    return f"data: {json.dumps(payload)}\n\n".encode()


def _tool_call_chunks() -> list[bytes]:
    chunks = [
        _chunk(
            [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}]
        ),
        _chunk(
            [
                {
                    "index": 0,
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": TOOL_NAME, "arguments": ""},
                            }
                        ]
                    },
                    "finish_reason": None,
                }
            ]
        ),
    ]
    for i in range(0, len(TOOL_ARGS_JSON), 5):
        piece = TOOL_ARGS_JSON[i : i + 5]
        chunks.append(
            _chunk(
                [
                    {
                        "index": 0,
                        "delta": {"tool_calls": [{"index": 0, "function": {"arguments": piece}}]},
                        "finish_reason": None,
                    }
                ]
            )
        )
    chunks.append(_chunk([{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]))
    return chunks


def _text_chunks() -> list[bytes]:
    words = TEXT_ANSWER.split(" ")
    chunks = [
        _chunk([{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}])
    ]
    for i, word in enumerate(words):
        piece = word if i == len(words) - 1 else word + " "
        chunks.append(_chunk([{"index": 0, "delta": {"content": piece}, "finish_reason": None}]))
    chunks.append(_chunk([{"index": 0, "delta": {}, "finish_reason": "stop"}]))
    return chunks


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format, *args):
        pass

    def handle_one_request(self):
        try:
            super().handle_one_request()
        except (BrokenPipeError, ConnectionResetError):
            # The tests close the stream early on purpose; the client is gone.
            pass

    def do_POST(self):
        if self.path != "/v1/chat/completions":
            self.send_response(404)
            self.end_headers()
            return

        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length)) if length else {}

        if not body.get("stream"):
            self.send_response(400)
            self.end_headers()
            self.wfile.write(b"only stream=true is served by this fake")
            return

        chunks = _tool_call_chunks() if body.get("tools") else _text_chunks()
        chunks.append(b"data: [DONE]\n\n")

        try:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.send_header("Connection", "close")
            self.end_headers()
            for c in chunks:
                self.wfile.write(f"{len(c):x}\r\n".encode() + c + b"\r\n")
            self.wfile.write(b"0\r\n\r\n")
        except (BrokenPipeError, ConnectionResetError):
            pass


class FakeOpenAIServer:
    """Context manager running the fake server on 127.0.0.1 with a random port."""

    def __enter__(self) -> "FakeOpenAIServer":
        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        # Tests close the stream before it finishes on purpose; the handler already
        # swallows the resulting socket errors, but the server's own handle_error
        # would otherwise still print a traceback for them.
        self._httpd.handle_error = lambda *_args: None
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        port = self._httpd.server_address[1]
        self.base_url = f"http://127.0.0.1:{port}/v1"
        return self

    def __exit__(self, *_exc):
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=5)
