from types import SimpleNamespace

import pytest
from google.genai import types

from rag_me.generation import GeminiGenerator, GenerationError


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
    def __init__(self, pieces: list[types.GenerateContentResponse | str | None]) -> None:
        self._pieces = [
            p if isinstance(p, types.GenerateContentResponse) else piece(p) for p in pieces
        ]
        self.calls: list[dict] = []

    def generate_content_stream(self, *, model, contents, config):
        self.calls.append({"model": model, "contents": contents, "config": config})
        return iter(self._pieces)


def test_streams_text_pieces_in_order_skipping_metadata_only_pieces() -> None:
    models = FakeModels(["Arash ", None, "", "knows Go."])
    generator = GeminiGenerator(SimpleNamespace(models=models), "gemini-test")

    assert list(generator.stream("rules", "prompt")) == ["Arash ", "knows Go."]


def test_sends_model_prompt_and_system_instruction() -> None:
    models = FakeModels(["ok"])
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


STOP = types.FinishReason.STOP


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


@pytest.mark.parametrize(
    "finish_reason", [types.FinishReason.MAX_TOKENS, types.FinishReason.RECITATION]
)
def test_an_answer_that_stops_early_is_an_error_after_its_text(finish_reason) -> None:
    received, message = stream_until_error(["Arash ", piece("knows", finish_reason)])

    assert received == ["Arash ", "knows"]
    assert "incomplete answer" in message
    assert finish_reason.value in message
