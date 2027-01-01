"""PETROAI errors for the Claude integration, each with a user-friendly message."""

from __future__ import annotations


class AssistantError(Exception):
    """Base class. ``user_message`` is safe to show in the UI."""

    user_message = "The AI assistant hit an unexpected problem. Please try again."

    def __init__(self, detail: str = "") -> None:
        super().__init__(detail or self.user_message)
        self.detail = detail


class MissingAPIKeyError(AssistantError):
    user_message = (
        "No Claude API key is configured. Add ANTHROPIC_API_KEY to the .env file in the "
        "project folder, then restart the app."
    )


class InvalidInputError(AssistantError):
    user_message = "Please enter a question."


class ClaudeAuthError(AssistantError):
    user_message = (
        "Claude rejected the API key. Check that ANTHROPIC_API_KEY in .env is correct and "
        "still active in the Anthropic Console."
    )


class ClaudeBillingError(AssistantError):
    user_message = (
        "The Anthropic account has no available credit or has reached its spend limit. "
        "Check Billing in the Anthropic Console."
    )


class ClaudeRateLimitError(AssistantError):
    user_message = "Too many requests right now. Wait a moment and try again."


class ClaudeUnavailableError(AssistantError):
    user_message = "Claude is temporarily busy or unavailable. Please try again shortly."


class ClaudeConnectionError(AssistantError):
    user_message = "Could not reach the Claude API. Check your internet connection."


class ClaudeModelError(AssistantError):
    user_message = "The configured Claude model was not found. Check PETROAI_CLAUDE_MODEL in .env."


class ClaudeRequestError(AssistantError):
    user_message = "Claude could not process this request. Try shortening or rephrasing it."
