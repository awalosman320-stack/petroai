"""Application settings.

All configuration is read from environment variables or a local ``.env`` file.
The Claude API key is stored as a ``SecretStr`` so it is never printed in logs,
error messages or ``repr()`` output.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

# Project root = the folder that contains pyproject.toml
PROJECT_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    """Typed settings for PETROAI."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- Claude API ---------------------------------------------------------
    anthropic_api_key: SecretStr | None = Field(default=None, alias="ANTHROPIC_API_KEY")
    claude_model: str = Field(default="claude-sonnet-5-5", alias="PETROAI_CLAUDE_MODEL")
    claude_max_tokens: int = Field(default=4096, alias="PETROAI_CLAUDE_MAX_TOKENS", gt=0)

    # --- Access (needed when the app is online) ----------------------------
    # When set, everyone must enter this password before using the app.
    app_password: SecretStr | None = Field(default=None, alias="PETROAI_APP_PASSWORD")

    # --- Paths --------------------------------------------------------------
    data_dir: Path = Field(default=PROJECT_ROOT / "data", alias="PETROAI_DATA_DIR")
    models_dir: Path = Field(default=PROJECT_ROOT / "models", alias="PETROAI_MODELS_DIR")
    log_dir: Path = Field(default=PROJECT_ROOT / "logs", alias="PETROAI_LOG_DIR")
    database_url: str = Field(
        default=f"sqlite:///{(PROJECT_ROOT / 'data' / 'petroai.db').as_posix()}",
        alias="PETROAI_DATABASE_URL",
    )

    # --- Logging ------------------------------------------------------------
    log_level: str = Field(default="INFO", alias="PETROAI_LOG_LEVEL")

    @property
    def has_api_key(self) -> bool:
        """True when a non-empty API key is configured."""
        return bool(self.anthropic_api_key and self.anthropic_api_key.get_secret_value().strip())

    @property
    def has_app_password(self) -> bool:
        """True when a non-empty access password is configured."""
        return bool(self.app_password and self.app_password.get_secret_value().strip())

    @property
    def raw_data_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def processed_data_dir(self) -> Path:
        return self.data_dir / "processed"

    def ensure_directories(self) -> None:
        """Create runtime folders if they do not exist."""
        for path in (self.raw_data_dir, self.processed_data_dir, self.models_dir, self.log_dir):
            path.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
