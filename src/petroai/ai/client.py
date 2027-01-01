"""Thin wrapper around the Anthropic SDK.

This is the only module in PETROAI that talks to the Claude API. It:
- reads the key and model from settings (never hardcoded),
- converts SDK exceptions into PETROAI errors with user-friendly messages,
- logs model, token counts and latency, but never prompts, replies or the key.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import anthropic

from petroai.ai.errors import (
    AssistantError,
    ClaudeAuthError,
    ClaudeBillingError,
    ClaudeConnectionError,
    ClaudeModelError,
    ClaudeRateLimitError,
    ClaudeRequestError,
    ClaudeUnavailableError,
    MissingAPIKeyError,
)
from petroai.config.settings import Settings

logger = logging.getLogger("petroai.ai.client")

Role = Literal["user", "assistant"]


@dataclass(frozen=True)
class ChatMessage:
    role: Role
    content: str

    def to_api(self) -> dict[str, str]:
        return {"role": self.role, "content": self.content}


@dataclass(frozen=True)
class ChatResult:
    text: str
    model: str
    input_tokens: int
    output_tokens: int


def _exc_types(*names: str) -> tuple[type[BaseException], ...]:
    """Look up SDK exception classes by name, skipping any this SDK version lacks."""
    found = tuple(getattr(anthropic, name) for name in names if hasattr(anthropic, name))
    return found or (type("_NeverRaised", (Exception,), {}),)


_AUTH = _exc_types("AuthenticationError", "PermissionDeniedError")
_BILLING = _exc_types(
    "PaymentRequiredError",
    "EnforcedSpendLimitReachedError",
    "ContractSpendLimitReachedError",
    "LinkedOrganizationSpendLimitReachedError",
)
_RATE = _exc_types("RateLimitError")
_UNAVAILABLE = _exc_types(
    "OverloadedError", "InternalServerError", "ServiceUnavailableError", "GatewayTimeoutError"
)
_NOT_FOUND = _exc_types("NotFoundError")
_BAD_REQUEST = _exc_types("BadRequestError", "UnprocessableEntityError", "RequestTooLargeError")
_CONNECTION = _exc_types("APIConnectionError")  # includes APITimeoutError


def translate_error(exc: Exception) -> AssistantError:
    """Map an Anthropic SDK exception to a PETROAI AssistantError."""
    detail = f"{type(exc).__name__}: {exc}"
    if isinstance(exc, _AUTH):
        return ClaudeAuthError(detail)
    if isinstance(exc, _BILLING):
        return ClaudeBillingError(detail)
    if isinstance(exc, _RATE):
        return ClaudeRateLimitError(detail)
    if isinstance(exc, _UNAVAILABLE):
        return ClaudeUnavailableError(detail)
    if isinstance(exc, _NOT_FOUND):
        return ClaudeModelError(detail)
    if isinstance(exc, _BAD_REQUEST):
        if "credit" in str(exc).lower():
            return ClaudeBillingError(detail)
        return ClaudeRequestError(detail)
    if isinstance(exc, _CONNECTION):
        return ClaudeConnectionError(detail)
    return AssistantError(detail)


class ClaudeClient:
    """Send conversations to Claude and return text, with PETROAI error handling."""

    def __init__(self, settings: Settings, sdk_client: Any | None = None) -> None:
        self._settings = settings
        if sdk_client is not None:
            self._sdk = sdk_client
        else:
            if not settings.has_api_key or settings.anthropic_api_key is None:
                raise MissingAPIKeyError()
            self._sdk = anthropic.Anthropic(
                api_key=settings.anthropic_api_key.get_secret_value(),
                max_retries=3,
                timeout=120.0,
            )

    @property
    def model(self) -> str:
        return self._settings.claude_model

    def _request_args(self, messages: Sequence[ChatMessage], system: str) -> dict[str, Any]:
        return {
            "model": self.model,
            "max_tokens": self._settings.claude_max_tokens,
            "system": system,
            "messages": [m.to_api() for m in messages],
        }

    def complete(self, messages: Sequence[ChatMessage], system: str) -> ChatResult:
        """Return Claude's full reply in one piece."""
        start = time.perf_counter()
        try:
            response = self._sdk.messages.create(**self._request_args(messages, system))
        except anthropic.AnthropicError as exc:
            error = translate_error(exc)
            logger.warning("Claude request failed: %s", error.detail)
            raise error from exc

        text = "".join(
            block.text for block in response.content if getattr(block, "type", "") == "text"
        )
        result = ChatResult(
            text=text,
            model=response.model,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
        )
        self._log_usage(result, start)
        return result

    def create(
        self, messages: list[dict[str, Any]], system: str, tools: list[dict[str, Any]] | None = None
    ) -> Any:
        """Raw Messages API call (used for tool use). Returns the SDK response."""
        start = time.perf_counter()
        args: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self._settings.claude_max_tokens,
            "system": system,
            "messages": messages,
        }
        if tools:
            args["tools"] = tools
        try:
            response = self._sdk.messages.create(**args)
        except anthropic.AnthropicError as exc:
            error = translate_error(exc)
            logger.warning("Claude request failed: %s", error.detail)
            raise error from exc
        self._log_usage(
            ChatResult(
                "", response.model, response.usage.input_tokens, response.usage.output_tokens
            ),
            start,
        )
        return response

    def stream(self, messages: Sequence[ChatMessage], system: str) -> Iterator[str]:
        """Yield Claude's reply as text chunks as they arrive."""
        start = time.perf_counter()
        try:
            with self._sdk.messages.stream(**self._request_args(messages, system)) as stream:
                yield from stream.text_stream
                final = stream.get_final_message()
        except anthropic.AnthropicError as exc:
            error = translate_error(exc)
            logger.warning("Claude stream failed: %s", error.detail)
            raise error from exc

        self._log_usage(
            ChatResult(
                text="",
                model=final.model,
                input_tokens=final.usage.input_tokens,
                output_tokens=final.usage.output_tokens,
            ),
            start,
        )

    @staticmethod
    def _log_usage(result: ChatResult, start: float) -> None:
        logger.info(
            "Claude reply | model=%s | input_tokens=%d | output_tokens=%d | %.1fs",
            result.model,
            result.input_tokens,
            result.output_tokens,
            time.perf_counter() - start,
        )
