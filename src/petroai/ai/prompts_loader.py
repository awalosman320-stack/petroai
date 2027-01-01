"""Load versioned system prompts from the prompts/ folder."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"
MENTOR_PROMPT = "mentor_system_v1"


@lru_cache(maxsize=16)
def load_prompt(name: str = MENTOR_PROMPT) -> str:
    """Return the text of prompts/<name>.md."""
    path = PROMPTS_DIR / f"{name}.md"
    if not path.is_file():
        raise FileNotFoundError(f"Prompt not found: {path.name}")
    return path.read_text(encoding="utf-8").strip()
