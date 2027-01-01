"""Phase 4 tests: Claude client, error handling and assistant service.

The Anthropic SDK is replaced by fakes, so these tests never call the real API
and never need a key.
"""

from __future__ import annotations

import logging
from types import SimpleNamespace
from typing import Any

import anthropic
import httpx2
import pytest

from petroai.ai.client import ChatMessage, ClaudeClient, translate_error
from petroai.ai.errors import (
    ClaudeAuthError,
    ClaudeConnectionError,
    ClaudeModelError,
    ClaudeRateLimitError,
    ClaudeUnavailableError,
    InvalidInputError,
    MissingAPIKeyError,
)
from petroai.ai.prompts_loader import load_prompt
from petroai.config.settings import Settings
from petroai.services.assistant_service import MAX_HISTORY_MESSAGES, AssistantService

REQUEST = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")


def _status_error(cls: type[anthropic.APIStatusError], code: int) -> anthropic.APIStatusError:
    return cls("boom", response=httpx2.Response(code, request=REQUEST), body=None)


def _usage() -> SimpleNamespace:
    return SimpleNamespace(input_tokens=12, output_tokens=34)


class FakeStream:
    def __init__(self, chunks: list[str], error: Exception | None = None) -> None:
        self._chunks = chunks
        self._error = error

    def __enter__(self) -> FakeStream:
        return self

    def __exit__(self, *args: object) -> None:
        return None

    @property
    def text_stream(self) -> Any:
        yield from self._chunks
        if self._error:
            raise self._error

    def get_final_message(self) -> SimpleNamespace:
        return SimpleNamespace(model="fake-model", usage=_usage())


class FakeMessages:
    def __init__(self, chunks: list[str] | None = None, error: Exception | None = None) -> None:
        self.chunks = chunks or ["Darcy's ", "law ", "relates flow to pressure."]
        self.error = error
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> SimpleNamespace:
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        block = SimpleNamespace(type="text", text="".join(self.chunks))
        return SimpleNamespace(content=[block], model="fake-model", usage=_usage())

    def stream(self, **kwargs: Any) -> FakeStream:
        self.calls.append(kwargs)
        return FakeStream(self.chunks, self.error)


def make_client(**kwargs: Any) -> tuple[ClaudeClient, FakeMessages]:
    messages = FakeMessages(**kwargs)
    settings = Settings(_env_file=None, ANTHROPIC_API_KEY="sk-ant-test-key")
    return ClaudeClient(settings, sdk_client=SimpleNamespace(messages=messages)), messages


# --- Client ---------------------------------------------------------------------------


def test_missing_key_raises_clear_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(MissingAPIKeyError):
        ClaudeClient(Settings(_env_file=None))


def test_complete_returns_text_and_usage() -> None:
    client, fake = make_client()
    result = client.complete([ChatMessage("user", "What is Darcy's law?")], system="sys")
    assert result.text == "Darcy's law relates flow to pressure."
    assert (result.input_tokens, result.output_tokens) == (12, 34)
    assert fake.calls[0]["system"] == "sys"
    assert fake.calls[0]["messages"] == [{"role": "user", "content": "What is Darcy's law?"}]


def test_model_and_max_tokens_come_from_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PETROAI_CLAUDE_MODEL", "my-model")
    monkeypatch.setenv("PETROAI_CLAUDE_MAX_TOKENS", "999")
    settings = Settings(_env_file=None, ANTHROPIC_API_KEY="sk-ant-x")
    fake = FakeMessages()
    ClaudeClient(settings, SimpleNamespace(messages=fake)).complete(
        [ChatMessage("user", "hi")], system="s"
    )
    assert fake.calls[0]["model"] == "my-model"
    assert fake.calls[0]["max_tokens"] == 999


def test_stream_yields_chunks() -> None:
    client, _ = make_client(chunks=["a", "b", "c"])
    assert list(client.stream([ChatMessage("user", "q")], system="s")) == ["a", "b", "c"]


def test_stream_error_mid_reply_is_translated() -> None:
    client, _ = make_client(error=_status_error(anthropic.RateLimitError, 429))
    with pytest.raises(ClaudeRateLimitError):
        list(client.stream([ChatMessage("user", "q")], system="s"))


@pytest.mark.parametrize(
    ("exc", "expected"),
    [
        (_status_error(anthropic.AuthenticationError, 401), ClaudeAuthError),
        (_status_error(anthropic.RateLimitError, 429), ClaudeRateLimitError),
        (_status_error(anthropic.InternalServerError, 500), ClaudeUnavailableError),
        (_status_error(anthropic.NotFoundError, 404), ClaudeModelError),
        (anthropic.APIConnectionError(request=REQUEST), ClaudeConnectionError),
    ],
)
def test_sdk_errors_are_translated(exc: Exception, expected: type[Exception]) -> None:
    assert isinstance(translate_error(exc), expected)


def test_logs_never_contain_prompt_or_reply(caplog: pytest.LogCaptureFixture) -> None:
    client, _ = make_client(chunks=["SECRET_REPLY"])
    with caplog.at_level(logging.INFO, logger="petroai"):
        client.complete([ChatMessage("user", "SECRET_QUESTION")], system="s")
    assert "SECRET_QUESTION" not in caplog.text
    assert "SECRET_REPLY" not in caplog.text
    assert "input_tokens=12" in caplog.text


# --- Prompt -----------------------------------------------------------------------------


def test_mentor_prompt_contains_core_rules() -> None:
    prompt = load_prompt()
    for phrase in ("Established principle", "Assumption", "not a confirmed kick", "qualified"):
        assert phrase in prompt


# --- Service ----------------------------------------------------------------------------


@pytest.mark.parametrize("bad", ["", "   ", "x" * 8_001])
def test_invalid_questions_rejected(bad: str) -> None:
    with pytest.raises(InvalidInputError):
        AssistantService.validate_question(bad)


def test_history_is_trimmed_and_starts_with_user() -> None:
    history = []
    for i in range(30):
        history += [ChatMessage("user", f"q{i}"), ChatMessage("assistant", f"a{i}")]
    messages = AssistantService.build_messages(history, "new")
    assert len(messages) <= MAX_HISTORY_MESSAGES + 1
    assert messages[0].role == "user"
    assert messages[-1] == ChatMessage("user", "new")


def test_service_streams_answer_with_system_prompt() -> None:
    client, fake = make_client(chunks=["ok"])
    service = AssistantService(client)
    assert "".join(service.stream_answer([], "  What is skin?  ")) == "ok"
    assert fake.calls[0]["messages"][-1]["content"] == "What is skin?"
    assert "PETROAI" in fake.calls[0]["system"]
