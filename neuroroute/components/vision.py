"""Vision node: extract from an uploaded image with Gemini (config.VISION).

Focused: Gemini returns only what the user's question needs (capped at
config.VISION_MAX_TOKENS), not a full transcription, so the call stays fast.
"""
from __future__ import annotations

from neuroroute.clients import VISION_UNAVAILABLE, LLMResult, gemini_vision

FOCUSED_PROMPT = (
    "You are the vision step of a question-answering pipeline; a text-only model will write the "
    "final answer from your notes. Extract ONLY the information from this image that is needed to "
    "answer the question below: the exact values, labels or text involved, plus one short line on "
    "what the image is. Do not transcribe anything else. Copy numbers exactly; say if a needed "
    "value is unreadable. At most 3 short lines.\nQuestion: {query}"
)
GENERAL_PROMPT = (
    "You are the vision step of a question-answering pipeline. The user sent this image without a "
    "question. Describe in at most 3 short lines what it is and its key facts (main values, labels "
    "or text). Copy numbers exactly."
)


def describe_image(image_bytes: bytes, query: str) -> LLMResult:
    """Image -> short focused notes for the answer prompt.

    Missing key, empty image or API failure -> ok=False with text 'vision unavailable: ...'.
    """
    if not image_bytes:
        return LLMResult(f"{VISION_UNAVAILABLE}: no image data", 0, 0, 0.0, False, "empty image")
    query = (query or "").strip()
    prompt = FOCUSED_PROMPT.format(query=query) if query else GENERAL_PROMPT
    result = gemini_vision(image_bytes, prompt)
    if not result.ok and not result.text.startswith(VISION_UNAVAILABLE):
        result = LLMResult(f"{VISION_UNAVAILABLE}: {result.error}", result.tokens_in,
                           result.tokens_out, result.ms, False, result.error)
    return result
