"""Finds the Kaggle credential: environment variables, then .env, then ~/.kaggle.

Values are only handed to the official library through the environment. They are never logged.
"""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import dotenv_values

KAGGLE_DIR = Path.home() / ".kaggle"
TOKEN, LEGACY = "KAGGLE_API_TOKEN", ("KAGGLE_USERNAME", "KAGGLE_KEY")


def _complete(values) -> bool:
    return bool(values.get(TOKEN)) or all(values.get(k) for k in LEGACY)


def load_credentials(env_file: Path | None = None) -> str | None:
    """Exposes the credential to the Kaggle library and returns where it came from (None if there is none)."""
    if _complete(os.environ):
        return "environment"
    path = env_file or Path.cwd() / ".env"
    if path.is_file():
        # only the Kaggle keys: other secrets in the same .env are none of our business
        values = {k: v.strip() for k, v in dotenv_values(path, interpolate=False).items() if k in (TOKEN, *LEGACY) and v and v.strip()}
        if _complete(values):
            os.environ.update(values)
            return ".env"
    if any((KAGGLE_DIR / n).exists() for n in ("access_token", "kaggle.json")):
        return "~/.kaggle"
    return None
