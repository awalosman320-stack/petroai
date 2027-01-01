"""Send one short question to Claude to confirm the API key and model work.

Run from the project folder:  python scripts/test_claude.py
This makes one small, paid API call.
"""

from __future__ import annotations

import sys

from petroai.ai.client import ChatMessage, ClaudeClient
from petroai.ai.errors import AssistantError
from petroai.ai.prompts_loader import load_prompt
from petroai.config.logging_config import setup_logging
from petroai.config.settings import get_settings


def main() -> int:
    settings = get_settings()
    setup_logging(settings.log_dir, settings.log_level)
    try:
        client = ClaudeClient(settings)
        result = client.complete(
            [ChatMessage("user", "In one sentence, what does Darcy's law describe?")],
            system=load_prompt(),
        )
    except AssistantError as exc:
        print(f"FAILED: {exc.user_message}")
        print(f"Detail: {exc.detail}")
        return 1

    print(f"Model: {result.model}")
    print(f"Tokens: {result.input_tokens} in / {result.output_tokens} out")
    print(f"Reply: {result.text}")
    print("\nClaude connection OK.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
