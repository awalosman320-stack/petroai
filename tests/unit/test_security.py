"""Phase 12 security tests."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from petroai.ai.prompts_loader import load_prompt
from petroai.config.logging_config import setup_logging
from petroai.ml.persistence import load_model

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import check_secrets  # noqa: E402


def test_repository_contains_no_secrets() -> None:
    assert check_secrets.main([]) == 0


def test_secret_scanner_catches_real_looking_keys(tmp_path: Path) -> None:
    leaked = tmp_path / "config.py"
    leaked.write_text('KEY = "sk-ant-api03-' + "A" * 40 + '"\n')
    assert check_secrets.scan_file(leaked)
    fake = tmp_path / "test_x.py"
    fake.write_text('KEY = "sk-ant-test-1234567890abcdefghijklmnop"\n')
    assert check_secrets.scan_file(fake) == []


def test_gitignore_excludes_secrets_and_data() -> None:
    ignored = (ROOT / ".gitignore").read_text()
    for entry in (".env", "data/**", "models/*", "logs/*", "*.db", ".streamlit/secrets.toml"):
        assert entry in ignored


def test_env_example_has_no_key_value() -> None:
    for line in (ROOT / ".env.example").read_text().splitlines():
        if line.startswith("ANTHROPIC_API_KEY"):
            assert line.strip() == "ANTHROPIC_API_KEY="


def test_model_loading_restricted_to_models_folder(tmp_path: Path) -> None:
    outside = tmp_path / "elsewhere" / "evil.joblib"
    outside.parent.mkdir()
    outside.write_bytes(b"x")
    with pytest.raises(ValueError):
        load_model(outside, tmp_path / "models")


def test_document_prompts_resist_injection() -> None:
    for name in ("document_qa_v1", "document_extraction_v1"):
        assert "data, not instructions" in load_prompt(name)


def test_local_start_scripts_bind_to_localhost_and_upload_limited() -> None:
    config = (ROOT / ".streamlit" / "config.toml").read_text()
    assert "maxUploadSize = 200" in config
    # No fixed address in config.toml, so Community Cloud can serve the app ...
    assert not any(line.strip().startswith("address") for line in config.splitlines())
    # ... while the local start scripts keep the app on this computer only.
    for script in ("run_petroai.bat", "run_petroai.sh"):
        assert "--server.address localhost" in (ROOT / script).read_text()


def test_cloud_requirements_install_project_and_secrets_stay_out_of_git() -> None:
    assert "-e ." in (ROOT / "requirements.txt").read_text().splitlines()
    gitignore = (ROOT / ".gitignore").read_text().splitlines()
    assert ".streamlit/secrets.toml" in gitignore and ".env" in gitignore


def test_unexpected_exception_logs_do_not_leak_key(tmp_path: Path) -> None:
    logger = setup_logging(tmp_path, "INFO")
    key = "sk-ant-api03-" + "B" * 40
    try:
        raise RuntimeError(f"connection failed with key {key}")
    except RuntimeError as exc:
        logger.error("Error: %s", exc)
    for handler in logger.handlers:
        handler.flush()
    assert key not in (tmp_path / "petroai.log").read_text()


def test_bandit_finds_no_issues() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "bandit",
            "-q",
            "-r",
            str(ROOT / "src"),
            str(ROOT / "app"),
            "-f",
            "txt",
        ],
        capture_output=True,
        text=True,
    )
    assert "No issues identified" in result.stdout or result.returncode == 0, result.stdout


def test_equations_doc_is_up_to_date(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import generate_equations_doc as gen

    current = (ROOT / "docs" / "equations.md").read_text(encoding="utf-8")
    monkeypatch.setattr(gen, "OUT", tmp_path / "equations.md")
    gen.main()
    assert (tmp_path / "equations.md").read_text(encoding="utf-8") == current, (
        "Run: python scripts/generate_equations_doc.py"
    )


def test_docker_files_keep_secrets_out_and_bind_locally() -> None:
    dockerignore = (ROOT / ".dockerignore").read_text()
    compose = (ROOT / "docker-compose.yml").read_text()
    dockerfile = (ROOT / "Dockerfile").read_text()
    assert ".env" in dockerignore.splitlines() and "data" in dockerignore.splitlines()
    assert "127.0.0.1:8501:8501" in compose and "env_file: .env" in compose
    assert "USER petroai" in dockerfile and "HEALTHCHECK" in dockerfile
