"""Generate answer text with a Gemini model, streamed piece by piece.

Streaming matters for perceived speed: the first words of an answer arrive in
about a second on gemini-3.1-flash-lite, while the full answer takes longer.
"""

from collections.abc import Generator as PythonGenerator
from contextlib import closing
from typing import Protocol

from google import genai
from google.genai import types


class GenerationError(Exception):
    """Raised when the model returns no text, or stops before finishing its answer."""


class Generator(Protocol):
    """What answering needs from a text generation model."""

    model_name: str

    def stream(self, system_instruction: str, prompt: str) -> PythonGenerator[str]:
        """Yield the response text in pieces, in order.

        Closing the returned generator early abandons the answer.

        Raises:
            GenerationError: If there was no text or the answer is incomplete.
                Pieces already yielded may precede it.
        """
        ...


class GeminiGenerator:
    """`Generator` backed by the Gemini API.

    Args:
        client: A configured `google.genai.Client` (see
            `rag_me.embeddings.create_gemini_client`). Injected so tests can fake it.
        model_name: Generation model ID, e.g. `gemini-3.1-flash-lite`.
    """

    def __init__(self, client: genai.Client, model_name: str) -> None:
        self._client = client
        self.model_name = model_name

    def stream(self, system_instruction: str, prompt: str) -> PythonGenerator[str]:
        # Generation settings are left at the model's defaults: Google advises
        # against lowering temperature on Gemini 3 models, and a token cap would
        # also count "thinking" tokens on models that think, truncating answers.
        response_stream = self._client.models.generate_content_stream(
            model=self.model_name,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                # No tools are passed, so the SDK's automatic function calling
                # would do nothing except log a warning on every request.
                automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
            ),
        )
        has_text = False
        finish_reason = None
        block_reason = None
        # closing: if the caller stops early, drop the connection to Gemini now.
        # The SDK's stream is a generator, although it is typed as an iterator.
        with closing(response_stream):
            for response_piece in response_stream:
                if response_piece.candidates:
                    finish_reason = response_piece.candidates[0].finish_reason or finish_reason
                if response_piece.prompt_feedback:
                    block_reason = response_piece.prompt_feedback.block_reason or block_reason
                # Pieces that carry only metadata (usage, finish reason) have no text.
                if response_piece.text:
                    has_text = has_text or bool(response_piece.text.strip())
                    yield response_piece.text

        # A blocked or cut-off response is not an exception in the SDK: the
        # stream just ends, which would look like a finished (or empty) answer.
        # Only STOP means the model finished; a missing reason means the end of
        # the response never arrived.
        if finish_reason != types.FinishReason.STOP or not has_text:
            raise GenerationError(
                f"{self.model_name} returned {'an incomplete answer' if has_text else 'no text'} "
                f"(finish reason {finish_reason}, block reason {block_reason})"
            )
