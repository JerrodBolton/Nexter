"""Validate messages typed by the user before they reach the model."""

from __future__ import annotations

MAX_MESSAGE_LENGTH = 500


class MessageError(ValueError):
    """Raised when a message cannot be classified; the text is shown to the user."""


def clean_message(message: str | None) -> str:
    """Return the message with surrounding whitespace removed, or raise MessageError."""
    text = " ".join((message or "").split())
    if not text:
        raise MessageError("Please type a message first.")
    if len(text) > MAX_MESSAGE_LENGTH:
        raise MessageError(
            f"Please keep messages under {MAX_MESSAGE_LENGTH} characters "
            f"(this one has {len(text)})."
        )
    return text
