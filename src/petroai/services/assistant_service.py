"""Assistant service: validates questions, manages history, calls Claude."""

from __future__ import annotations

from collections.abc import Iterator, Sequence

from petroai.ai.client import ChatMessage, ClaudeClient
from petroai.ai.errors import InvalidInputError
from petroai.ai.prompts_loader import load_prompt

MAX_QUESTION_CHARS = 8_000
MAX_HISTORY_MESSAGES = 20  # last 10 exchanges are sent as context


class AssistantService:
    """Petroleum engineering mentor chat."""

    def __init__(self, client: ClaudeClient, system_prompt: str | None = None) -> None:
        self._client = client
        self._system = system_prompt or load_prompt()

    @staticmethod
    def validate_question(question: str) -> str:
        cleaned = question.strip()
        if not cleaned:
            raise InvalidInputError("Empty question")
        if len(cleaned) > MAX_QUESTION_CHARS:
            raise InvalidInputError(
                f"Question is {len(cleaned):,} characters; the limit is {MAX_QUESTION_CHARS:,}."
            )
        return cleaned

    @staticmethod
    def build_messages(history: Sequence[ChatMessage], question: str) -> list[ChatMessage]:
        """Recent history plus the new question, always starting with a user turn."""
        recent = list(history)[-MAX_HISTORY_MESSAGES:]
        while recent and recent[0].role != "user":
            recent.pop(0)
        return [*recent, ChatMessage("user", question)]

    def stream_answer(self, history: Sequence[ChatMessage], question: str) -> Iterator[str]:
        """Validate the question and stream the answer."""
        cleaned = self.validate_question(question)
        return self._client.stream(self.build_messages(history, cleaned), self._system)
