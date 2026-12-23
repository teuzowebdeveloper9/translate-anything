"""Thin client over the official Kaggle API.

The credential is located by credentials.py and used only by the `kaggle` library.
This module never copies or prints it.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
import time
from pathlib import Path

from translate_anything.kaggle.credentials import load_credentials

SECRET_NAMES = {"kaggle.json", "access_token", ".env", "credentials.json"}
SECRET_RE = re.compile(rb"KGAT_[0-9a-f]{16,}|\"key\"\s*:\s*\"[0-9a-f]{32}\"")


class KaggleError(RuntimeError):
    pass


def assert_no_secrets(folder: Path) -> None:
    """Last barrier before any upload."""
    for f in folder.rglob("*"):
        if not f.is_file():
            continue
        if f.name in SECRET_NAMES:
            raise KaggleError(f"Upload blocked: {f.name} looks like a credential")
        if f.stat().st_size < 5_000_000 and SECRET_RE.search(f.read_bytes()):
            raise KaggleError(f"Upload blocked: {f.name} contains something that looks like a key")


class KaggleClient:
    def __init__(self) -> None:
        self.source = load_credentials()
        if not self.source:
            raise KaggleError("No Kaggle credential found. Copy .env.example to .env and fill it in (see kaggle.com/settings)")
        from kaggle.api.kaggle_api_extended import KaggleApi

        self.api = KaggleApi()
        self.api.authenticate()
        self.user = self.api.get_config_value("username")
        if not self.user:
            raise KaggleError("Could not identify the credential's user")
        wanted = os.environ.get("KAGGLE_USERNAME")
        if self.source != "~/.kaggle" and not os.environ.get("KAGGLE_API_TOKEN") and wanted and wanted.lower() != self.user.lower():
            # the library prefers a token saved in ~/.kaggle over a legacy key: do not silently use another account
            raise KaggleError(f"The token in ~/.kaggle overrides the key from {self.source}. Set KAGGLE_API_TOKEN instead, or remove that token")

    # ---------------------------------------------------------------- dataset
    def dataset_exists(self, ref: str) -> bool:
        slug = ref.split("/")[1]
        found = self.api.dataset_list(mine=True, search=slug) or []
        return any(str(d.ref) == ref for d in found)

    def upload_dataset(self, slug: str, title: str, files: dict[str, Path]) -> str:
        """Creates or updates a dataset, ALWAYS private."""
        ref = f"{self.user}/{slug}"
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for name, src in files.items():
                shutil.copy2(src, folder / name)
            assert_no_secrets(folder)
            meta = {"title": title, "id": ref, "licenses": [{"name": "other"}], "isPrivate": True}
            (folder / "dataset-metadata.json").write_text(json.dumps(meta))
            if self.dataset_exists(ref):
                r = self.api.dataset_create_version(str(folder), "update", quiet=True, convert_to_csv=False,
                                                    delete_old_versions=True)
            else:
                r = self.api.dataset_create_new(str(folder), public=False, quiet=True, convert_to_csv=False)
            if getattr(r, "error", None):
                raise KaggleError(f"Dataset: {r.error}")
        deadline = time.time() + 1800
        time.sleep(8)
        while time.time() < deadline:
            try:
                if "ready" in str(self.api.dataset_status(ref)).lower():
                    return ref
            except Exception:  # noqa: BLE001 - 403/404 while Kaggle processes it
                pass
            time.sleep(8)
        raise KaggleError("Dataset was not ready within 30 min")

    # ----------------------------------------------------------------- kernel
    def push_notebook(self, slug: str, source: Path, *, gpu: bool, datasets: list[str] = (),
                      kernels: list[str] = (), timeout_s: int | None = None) -> str:
        ref = f"{self.user}/{slug}"
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            shutil.copy2(source, folder / "notebook.ipynb")
            assert_no_secrets(folder)
            meta = {
                "id": ref, "title": slug, "code_file": "notebook.ipynb", "language": "python",
                "kernel_type": "notebook", "is_private": True, "enable_gpu": gpu, "enable_internet": True,
                "dataset_sources": list(datasets), "kernel_sources": list(kernels),
                "competition_sources": [], "model_sources": [],
            }
            (folder / "kernel-metadata.json").write_text(json.dumps(meta))
            r = self.api.kernels_push(str(folder), timeout=str(timeout_s) if timeout_s else None,
                                      acc="NvidiaTeslaT4" if gpu else None)
        if getattr(r, "error", None):
            raise KaggleError(f"Notebook: {r.error}")
        for field in ("invalid_dataset_sources", "invalid_kernel_sources"):
            if getattr(r, field, None):
                raise KaggleError(f"Notebook: {field} = {getattr(r, field)}")
        return ref

    def status(self, ref: str) -> tuple[str, str]:
        r = self.api.kernels_status(ref)
        state = str(getattr(r, "status", r)).split(".")[-1].lower()
        return state, getattr(r, "failure_message", None) or ""

    def log_lines(self, ref: str) -> list[str]:
        try:
            raw = self.api.kernels_logs(ref) or ""
        except Exception:  # noqa: BLE001 - log not available yet
            return []
        try:
            return "".join(e.get("data", "") for e in json.loads(raw)).splitlines()
        except (ValueError, AttributeError, TypeError):
            return raw.splitlines()

    def wait(self, ref: str, poll_s: int = 10, marker: str = "[ta]") -> None:
        """Follows the run to the end, printing the pipeline's progress lines."""
        seen, last, errors = 0, None, 0
        while True:
            try:
                state, msg = self.status(ref)
                errors = 0
            except Exception as e:  # noqa: BLE001 - a flaky network must not kill the monitor
                errors += 1
                if errors > 15:
                    raise KaggleError(f"Lost contact with Kaggle: {type(e).__name__}") from e
                time.sleep(poll_s)
                continue
            if state != last:
                print(f"[kaggle] {ref}: {state}", flush=True)
                last = state
            lines = list(dict.fromkeys(ln for ln in self.log_lines(ref) if marker in ln))  # papermill duplicates the output
            for ln in lines[seen:]:
                print(ln, flush=True)
            seen = max(seen, len(lines))
            if state == "complete":
                return
            if state in {"error", "cancel_acknowledged", "cancel_requested"}:
                tail = "\n".join(self.log_lines(ref)[-40:])
                raise KaggleError(f"Run ended as '{state}'. {msg}\n{tail}")
            time.sleep(poll_s)

    def download_output(self, ref: str, dest: Path, pattern: str | None = None) -> list[Path]:
        dest.mkdir(parents=True, exist_ok=True)
        token, files = None, []
        while True:
            got, token = self.api.kernels_output(ref, str(dest), file_pattern=pattern, force=True,
                                                 quiet=True, page_token=token, page_size=100)
            files += got
            if not token:
                return [Path(f) for f in files]

    # -------------------------------------------------------------- maintenance
    def quota(self) -> list[tuple[str, str]]:
        q = self.api.quota_view().gpu_quota
        used, total = (t.total_seconds() / 3600 for t in (q.time_used, q.total_time_allowed))
        return [("gpu", f"{total - used:.1f} h left of {total:.0f} h this week")]

    def owned(self, prefix: str, keep_models: bool = True) -> list[tuple[str, str]]:
        """Only the user's own items whose slug starts exactly with the tool's prefix."""
        out = []
        for kind, fetch in (("dataset", lambda p: self.api.dataset_list(mine=True, search=prefix, page=p)),
                            ("notebook", lambda p: self.api.kernels_list(mine=True, search=prefix, page=p, page_size=100))):
            for page in range(1, 20):
                got = [str(i.ref) for i in fetch(page) or [] if i]
                new = [(kind, r) for r in got if r.startswith(f"{self.user}/{prefix}") and (kind, r) not in out]
                out += new
                if not got or not new:
                    break
        return [(k, r) for k, r in out if not (keep_models and "/ta-model-" in r)]

    def delete(self, kind: str, ref: str) -> None:
        owner, slug = ref.split("/")
        if owner != self.user or not slug.startswith("ta-"):
            raise KaggleError(f"refused: {ref} was not created by this tool")
        if kind == "dataset":
            self.api.dataset_delete(owner, slug, no_confirm=True)
        else:
            self.api.kernels_delete(ref, no_confirm=True)
