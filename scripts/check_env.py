"""Check that every PETROAI dependency is installed and the API key is configured.

Run from the project folder:  python scripts/check_env.py
"""

from __future__ import annotations

import importlib
import sys

PACKAGES = {
    "streamlit": "streamlit",
    "anthropic": "anthropic",
    "pandas": "pandas",
    "numpy": "numpy",
    "scipy": "scipy",
    "scikit-learn": "sklearn",
    "xgboost": "xgboost",
    "plotly": "plotly",
    "matplotlib": "matplotlib",
    "pymupdf": "pymupdf",
    "openpyxl": "openpyxl",
    "sqlalchemy": "sqlalchemy",
    "pint": "pint",
    "pydantic-settings": "pydantic_settings",
    "joblib": "joblib",
}


def main() -> int:
    print(f"Python {sys.version.split()[0]}")
    if sys.version_info < (3, 11):  # noqa: UP036 - guard for users on old Python
        print("  ERROR: Python 3.11 or newer is required.")
        return 1

    failed = []
    for name, module in PACKAGES.items():
        try:
            mod = importlib.import_module(module)
            version = getattr(mod, "__version__", getattr(mod, "VersionBind", "installed"))
            print(f"  OK   {name:<18} {version}")
        except ImportError as exc:
            print(f"  FAIL {name:<18} {exc}")
            failed.append(name)

    from petroai.config.logging_config import setup_logging
    from petroai.config.settings import get_settings

    settings = get_settings()
    settings.ensure_directories()
    logger = setup_logging(settings.log_dir, settings.log_level)
    logger.info("Environment check run")

    print()
    if settings.has_api_key:
        print("  OK   ANTHROPIC_API_KEY is set (value hidden)")
    else:
        print("  WARN ANTHROPIC_API_KEY is not set. Add it to .env before Phase 4.")
    print(f"  OK   Claude model setting: {settings.claude_model}")
    print(f"  OK   Logs folder: {settings.log_dir}")

    if failed:
        print(f"\nMissing packages: {', '.join(failed)}")
        return 1
    print("\nEnvironment ready.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
