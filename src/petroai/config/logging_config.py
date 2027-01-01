"""Logging setup: console + rotating file, with API-key redaction."""

from __future__ import annotations

import logging
import re
from logging.handlers import RotatingFileHandler
from pathlib import Path

# Anthropic keys start with "sk-ant-". Anything that looks like one is masked.
_KEY_PATTERN = re.compile(r"sk-ant-[A-Za-z0-9_\-]+")
_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"


class RedactSecretsFilter(logging.Filter):
    """Mask anything that looks like an API key before it is written."""

    def filter(self, record: logging.LogRecord) -> bool:
        message = record.getMessage()
        if _KEY_PATTERN.search(message):
            record.msg = _KEY_PATTERN.sub("sk-ant-***REDACTED***", message)
            record.args = ()
        return True


def setup_logging(log_dir: Path, level: str = "INFO") -> logging.Logger:
    """Configure the 'petroai' logger. Safe to call more than once."""
    logger = logging.getLogger("petroai")
    logger.setLevel(level.upper())

    log_dir = log_dir.resolve()
    if getattr(logger, "_petroai_log_dir", None) == log_dir:
        return logger

    # First call, or the log folder changed: replace our handlers.
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()

    log_dir.mkdir(parents=True, exist_ok=True)
    formatter = logging.Formatter(_FORMAT)
    redactor = RedactSecretsFilter()

    console = logging.StreamHandler()
    console.setFormatter(formatter)
    console.addFilter(redactor)

    file_handler = RotatingFileHandler(
        log_dir / "petroai.log", maxBytes=2_000_000, backupCount=5, encoding="utf-8"
    )
    file_handler.setFormatter(formatter)
    file_handler.addFilter(redactor)

    logger.addHandler(console)
    logger.addHandler(file_handler)
    logger.propagate = False
    logger._petroai_log_dir = log_dir  # type: ignore[attr-defined]
    return logger
