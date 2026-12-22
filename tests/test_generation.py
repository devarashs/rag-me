import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest
from google.genai import types

from rag_me.embeddings import create_gemini_client
from rag_me.generation import GeminiGenerator, GenerationError

STOP = types.FinishReason.STOP


def piece(
    text: str | None = None,
    finish_reason: types.FinishReason | None = None,
    block_reason: types.BlockedReason | None = None,
) -> types.GenerateContentResponse:
    """One streamed response piece, built from the SDK's own types."""
    if block_reason:
        # A blocked prompt comes back with no candidates at all.
        feedback = types.GenerateContentResponsePromptFeedback(block_reason=block_reason)
        return types.GenerateContentResponse(prompt_feedback=feedback)
    parts = [] if text is None else [types.Part(text=text)]
    candidate = types.Candidate(content=types.Content(parts=parts), finish_reason=finish_reason)
    return types.GenerateContentResponse(candidates=[candidate])


class FakeModels:
    """Streams `pieces`, given as text or as whole responses, exactly as listed."""

    def __init__(self, pieces: list[types.GenerateContentResponse | str | None]) -> None:
        self._pieces = [
            p if isinstance(p, types.GenerateContentResponse) else piece(p) for p in pieces
        ]
        self.calls: list[dict] = []

    def generate_content_stream(self, *, model, contents, config):
        self.calls.append({"model": model, "contents": contents, "config": config})
        return (p for p in self._pieces)


def test_streams_text_pieces_in_order_skipping_metadata_only_pieces() -> None:
    models = FakeModels(["Arash ", None, "", "knows Go.", piece(finish_reason=STOP)])
    generator = GeminiGenerator(SimpleNamespace(models=models), "gemini-test")

    assert list(generator.stream("rules", "prompt")) == ["Arash ", "knows Go."]


def test_sends_model_prompt_and_system_instruction() -> None:
    models = FakeModels([piece("ok", STOP)])
    generator = GeminiGenerator(SimpleNamespace(models=models), "gemini-test")

    list(generator.stream("the rules", "the prompt"))

    [call] = models.calls
    assert call["model"] == "gemini-test"
    assert call["contents"] == "the prompt"
    assert call["config"].system_instruction == "the rules"
    assert call["config"].automatic_function_calling.disable is True


def test_nothing_is_requested_until_the_stream_is_consumed() -> None:
    models = FakeModels(["ok"])

    GeminiGenerator(SimpleNamespace(models=models), "gemini-test").stream("rules", "prompt")

    assert models.calls == []


def stream_until_error(pieces) -> tuple[list[str], str]:
    generator = GeminiGenerator(SimpleNamespace(models=FakeModels(pieces)), "gemini-test")
    received: list[str] = []
    with pytest.raises(GenerationError) as caught:
        for text in generator.stream("rules", "prompt"):
            received.append(text)
    return received, str(caught.value)


def test_a_normal_finish_is_not_an_error() -> None:
    models = FakeModels(["Arash ", piece("knows Go.", STOP), piece()])

    pieces = GeminiGenerator(SimpleNamespace(models=models), "gemini-test").stream("r", "p")

    assert list(pieces) == ["Arash ", "knows Go."]


@pytest.mark.parametrize(
    ("pieces", "reason"),
    [
        ([], "finish reason None"),
        ([piece(finish_reason=STOP)], "STOP"),
        ([piece(" \n", STOP)], "STOP"),
        ([piece(finish_reason=types.FinishReason.SAFETY)], "SAFETY"),
        ([piece(block_reason=types.BlockedReason.PROHIBITED_CONTENT)], "PROHIBITED_CONTENT"),
    ],
)
def test_an_answer_without_text_is_an_error(pieces, reason: str) -> None:
    _, message = stream_until_error(pieces)

    assert "returned no text" in message
    assert reason in message


def test_text_without_any_finish_reason_is_an_incomplete_answer() -> None:
    received, message = stream_until_error(["Arash ", "knows"])

    assert received == ["Arash ", "knows"]
    assert "incomplete answer" in message


@pytest.mark.parametrize(
    "finish_reason", [types.FinishReason.MAX_TOKENS, types.FinishReason.RECITATION]
)
def test_an_answer_that_stops_early_is_an_error_after_its_text(finish_reason) -> None:
    received, message = stream_until_error(["Arash ", piece("knows", finish_reason)])

    assert received == ["Arash ", "knows"]
    assert "incomplete answer" in message
    assert finish_reason.value in message


def test_closing_the_answer_closes_the_gemini_response() -> None:
    closed: list[bool] = []

    def response_stream():
        try:
            yield piece("Arash ")
            yield piece("knows Go.", STOP)
        finally:
            closed.append(True)

    held_open = response_stream()  # a reference elsewhere must not keep it open
    models = SimpleNamespace(generate_content_stream=lambda **_: held_open)
    answer = GeminiGenerator(SimpleNamespace(models=models), "gemini-test").stream("r", "p")
    next(answer)

    answer.close()

    assert closed == [True]


def test_closing_the_answer_drops_the_connection_to_gemini(monkeypatch) -> None:
    """With the real SDK, against a local server that never stops streaming."""
    disconnected = threading.Event()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            event = {"candidates": [{"content": {"parts": [{"text": "more "}]}}]}
            try:
                while not disconnected.wait(timeout=0.01):
                    self.wfile.write(f"data: {json.dumps(event)}\n\n".encode())
            except OSError:
                disconnected.set()

        def log_message(self, *args) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("GOOGLE_GEMINI_BASE_URL", f"http://127.0.0.1:{server.server_port}")
    try:
        client = create_gemini_client("fake-key", timeout_seconds=5, attempts=1)
        answer = GeminiGenerator(client, "gemini-test").stream("rules", "prompt")
        assert next(answer) == "more "

        answer.close()

        assert disconnected.wait(timeout=5)
    finally:
        disconnected.set()
        server.shutdown()
        server.server_close()
