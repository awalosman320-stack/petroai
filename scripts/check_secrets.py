"""Block API keys and other secrets from being committed.

Used as a pre-commit hook (staged files) and in CI (whole repository):
    python scripts/check_secrets.py            # scan all tracked project files
    python scripts/check_secrets.py FILE ...   # scan the given files
Exit code 1 if anything that looks like a secret is found.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

PATTERNS = {
    "Anthropic API key": re.compile(r"sk-ant-[A-Za-z0-9_\-]{20,}"),
    "Generic API key assignment": re.compile(
        r"(?i)(api[_-]?key|secret|token|password)\s*[:=]\s*['\"][A-Za-z0-9_\-]{24,}['\"]"
    ),
    "Private key block": re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    "GitHub token": re.compile(r"gh[pousr]_[A-Za-z0-9]{36,}"),
}
# Test fixtures use obviously fake keys such as sk-ant-test-... or sk-ant-dummy-...
ALLOWED = re.compile(r"sk-ant-(test|dummy|x\b|\*\*\*)")
SKIP_DIRS = {
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    ".mypy_cache",
    ".ruff_cache",
    ".pytest_cache",
    "data",
    "models",
    "logs",
    "htmlcov",
    "build",
    "dist",
}
SKIP_SUFFIXES = {".png", ".jpg", ".pdf", ".xlsx", ".joblib", ".db", ".zip", ".pyc"}
ROOT = Path(__file__).resolve().parents[1]


def scan_file(path: Path) -> list[str]:
    if path.name == ".env" or path.suffix.lower() in SKIP_SUFFIXES:
        return []
    try:
        text = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return []
    findings = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        for label, pattern in PATTERNS.items():
            match = pattern.search(line)
            if match and not ALLOWED.search(match.group(0)):
                findings.append(f"{path}:{lineno}: possible {label}")
    return findings


def project_files() -> list[Path]:
    return [
        p
        for p in ROOT.rglob("*")
        if p.is_file() and not any(part in SKIP_DIRS for part in p.relative_to(ROOT).parts)
    ]


def main(argv: list[str]) -> int:
    files = [Path(a) for a in argv] if argv else project_files()
    findings = [f for path in files for f in scan_file(path)]
    if (ROOT / ".env").exists() and argv and any(Path(a).name == ".env" for a in argv):
        findings.append(".env is staged for commit - it must never be committed")
    for finding in findings:
        print(finding)
    if findings:
        print("\nSecret check FAILED. Remove the secret (keep it only in .env) and try again.")
        return 1
    print(f"Secret check passed ({len(files)} files).")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
