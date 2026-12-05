"""Vision node: describe / extract from an uploaded image with Gemini (config.VISION)."""
from __future__ import annotations

from neuroroute.clients import VISION_UNAVAILABLE, LLMResult, gemini_vision

VISION_PROMPT = (
    "You are the vision step of a question-answering pipeline. Describe this image for a text-only "
    "model that cannot see it. Transcribe all visible text, numbers, labels and totals exactly. "
    "Be concise and factual; do not guess unreadable values."
)


def describe_image(image_bytes: bytes, query: str) -> LLMResult:
    """Image -> text for the answer prompt. Missing key or failure -> ok=False, 'vision unavailable'."""
    if not image_bytes:
        return LLMResult(f"{VISION_UNAVAILABLE}: no image data", 0, 0, 0.0, False, "empty image")
    query = (query or "").strip()
    prompt = f"{VISION_PROMPT}\nThe user's question about it: {query}" if query else VISION_PROMPT
    result = gemini_vision(image_bytes, prompt)
    if not result.ok and not result.text.startswith(VISION_UNAVAILABLE):
        result = LLMResult(f"{VISION_UNAVAILABLE}: {result.error}", result.tokens_in,
                           result.tokens_out, result.ms, False, result.error)
    return result
