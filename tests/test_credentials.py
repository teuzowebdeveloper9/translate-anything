import os
import subprocess
from pathlib import Path

import pytest

from translate_anything.kaggle import credentials
from translate_anything.kaggle.client import KaggleClient, KaggleError

KEYS = (credentials.TOKEN, *credentials.LEGACY)


@pytest.fixture(autouse=True)
def clean(monkeypatch, tmp_path):
    for k in KEYS:
        monkeypatch.setenv(k, "")  # registers the variable so changes are undone
        monkeypatch.delenv(k)
    monkeypatch.setattr(credentials, "KAGGLE_DIR", tmp_path / "home")
    monkeypatch.chdir(tmp_path)


def test_token_from_env_file_and_nothing_else(tmp_path):
    (tmp_path / ".env").write_text("KAGGLE_API_TOKEN='abc'\nOTHER_SECRET=x\n")
    assert credentials.load_credentials() == ".env"
    assert os.environ["KAGGLE_API_TOKEN"] == "abc" and "OTHER_SECRET" not in os.environ


def test_legacy_pair_must_be_complete(tmp_path):
    (tmp_path / ".env").write_text("KAGGLE_API_TOKEN=\nKAGGLE_USERNAME=me\nKAGGLE_KEY=\n")
    assert credentials.load_credentials() is None and "KAGGLE_USERNAME" not in os.environ
    (tmp_path / ".env").write_text("KAGGLE_API_TOKEN=\nKAGGLE_USERNAME=me\nKAGGLE_KEY=k\n")
    assert credentials.load_credentials() == ".env" and os.environ["KAGGLE_KEY"] == "k"


def test_environment_wins_over_env_file(tmp_path, monkeypatch):
    monkeypatch.setenv("KAGGLE_API_TOKEN", "real")
    (tmp_path / ".env").write_text("KAGGLE_API_TOKEN=file\n")
    assert credentials.load_credentials() == "environment" and os.environ["KAGGLE_API_TOKEN"] == "real"


def test_falls_back_to_kaggle_folder(tmp_path):
    (tmp_path / "home").mkdir()
    (tmp_path / "home" / "access_token").write_text("x")
    assert credentials.load_credentials() == "~/.kaggle"


def test_missing_credential_is_explained():
    with pytest.raises(KaggleError, match=".env.example"):
        KaggleClient()


def test_example_is_an_empty_template_and_env_is_ignored():
    root = Path(__file__).resolve().parent.parent
    assert credentials.load_credentials(root / ".env.example") is None
    assert ".env" in (root / ".gitignore").read_text().split()
    if (root / ".git").exists():
        assert subprocess.run(["git", "check-ignore", "-q", ".env.example"], cwd=root).returncode == 1
