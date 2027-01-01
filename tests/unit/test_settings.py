"""Phase 2 tests: settings load correctly and the API key never leaks."""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

from petroai.config.logging_config import RedactSecretsFilter, setup_logging
from petroai.config.settings import Settings

FAKE_KEY = "sk-ant-test-1234567890abcdef"


def test_settings_load_key_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", FAKE_KEY)
    settings = Settings(_env_file=None)
    assert settings.has_api_key
    assert settings.anthropic_api_key is not None
    assert settings.anthropic_api_key.get_secret_value() == FAKE_KEY


def test_missing_key_is_reported_not_crashing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    settings = Settings(_env_file=None)
    assert settings.has_api_key is False


def test_key_hidden_in_repr_and_str(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", FAKE_KEY)
    settings = Settings(_env_file=None)
    assert FAKE_KEY not in repr(settings)
    assert FAKE_KEY not in str(settings)


def test_model_name_is_configurable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PETROAI_CLAUDE_MODEL", "some-other-model")
    assert Settings(_env_file=None).claude_model == "some-other-model"


def test_ensure_directories_creates_folders(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PETROAI_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("PETROAI_MODELS_DIR", str(tmp_path / "models"))
    monkeypatch.setenv("PETROAI_LOG_DIR", str(tmp_path / "logs"))
    settings = Settings(_env_file=None)
    settings.ensure_directories()
    assert settings.raw_data_dir.is_dir()
    assert settings.processed_data_dir.is_dir()
    assert settings.models_dir.is_dir()
    assert settings.log_dir.is_dir()


def test_log_filter_redacts_api_key() -> None:
    record = logging.LogRecord("petroai", logging.INFO, __file__, 1, "key=%s", (FAKE_KEY,), None)
    RedactSecretsFilter().filter(record)
    assert FAKE_KEY not in record.getMessage()
    assert "REDACTED" in record.getMessage()


def test_log_file_never_contains_key(tmp_path: Path) -> None:
    logger = setup_logging(tmp_path, "INFO")
    logger.info("Connecting with key %s", FAKE_KEY)
    for handler in logger.handlers:
        handler.flush()
    log_text = (tmp_path / "petroai.log").read_text(encoding="utf-8")
    assert FAKE_KEY not in log_text
    assert "REDACTED" in log_text


def test_setup_logging_twice_does_not_duplicate_handlers(tmp_path: Path) -> None:
    first = setup_logging(tmp_path, "INFO")
    count = len(first.handlers)
    second = setup_logging(tmp_path, "INFO")
    assert second is first
    assert len(second.handlers) == count == 2
