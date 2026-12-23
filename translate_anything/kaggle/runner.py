"""Executa um trabalho no Kaggle: envia, acompanha, retoma e baixa."""
from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
import time
import zipfile
from importlib.metadata import version
from pathlib import Path

from translate_anything.config import HOME, PACKAGE, TESSERACT, JobConfig
from translate_anything.fonts import HERE as FONTS
from translate_anything.fonts import ensure_fonts
from translate_anything.kaggle.client import KaggleClient, KaggleError
from translate_anything.kaggle.notebooks import model_notebook, translate_notebook

PINNED = ["pymupdf", "ctranslate2", "sentencepiece", "pysbd", "polib", "ruamel.yaml"]
EXAMPLES = {"en": "The weather is nice today.", "pt": "O tempo está bom hoje.", "es": "Hoy hace buen tiempo.",
            "fr": "Il fait beau aujourd'hui.", "de": "Das Wetter ist heute schön."}


def log(*a) -> None:
    print("[local]", *a, flush=True)


def build_bundle(cfg: JobConfig, dest: Path, *, fonts: bool = True) -> Path:
    """Código + fontes + configuração. A extensão .bin impede o Kaggle de descompactar sozinho."""
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(PACKAGE.rglob("*")):
            if f.is_file() and f.suffix in (".py", ".json"):
                z.write(f, f"{PACKAGE.name}/{f.relative_to(PACKAGE)}")
        if fonts:
            for f in sorted(FONTS.glob("*.ttf")):
                z.write(f, f"{PACKAGE.name}/fonts_data/{f.name}")
        z.writestr("job.json", cfg.model_dump_json(indent=1))
    return dest


def ensure_model(k: KaggleClient, cfg: JobConfig) -> str:
    """Converte o modelo uma única vez, num kernel de CPU cuja saída é reaproveitada."""
    slug = f"ta-model-{cfg.source}-{cfg.target}"
    ref = f"{k.user}/{slug}"
    try:
        state, _ = k.status(ref)
    except Exception:  # noqa: BLE001 - ainda não existe
        state = "missing"
    if state in ("queued", "running"):
        k.wait(ref)
    elif state != "complete":
        log(f"convertendo {cfg.pair.hf_model} para CTranslate2 (só na primeira vez)")
        k.push_notebook(slug, model_notebook(cfg.pair.hf_model, cfg.pair.revision, cfg.pair.target_prefix, EXAMPLES[cfg.source]), gpu=False)
        k.wait(ref)
    return ref


def local_model(cfg: JobConfig) -> Path:
    """Modelo convertido em cache local; baixado da saída do kernel de conversão."""
    dest = HOME / "models" / f"{cfg.source}-{cfg.target}"
    if not (dest / "ready").exists():
        k = KaggleClient()
        ref = ensure_model(k, cfg)
        log("baixando o modelo convertido (só na primeira vez)")
        shutil.rmtree(dest, ignore_errors=True)
        k.download_output(ref, dest)
        found = next(dest.rglob("model.bin")).parent
        for f in list(found.iterdir()):
            if f.parent != dest:
                f.rename(dest / f.name)
        (dest / "ready").touch()
    return dest


def run_kaggle(files: list[Path], cfg: JobConfig, max_sessions: int = 5) -> tuple[dict, Path]:
    ensure_fonts()
    h = hashlib.sha256(f"{cfg.source}-{cfg.target}".encode())
    for f in files:
        h.update(hashlib.sha256(f.read_bytes()).digest())
    digest = h.hexdigest()[:12]
    job = HOME / "jobs" / digest
    job.mkdir(parents=True, exist_ok=True)
    ckpt, got = job / "checkpoint.sqlite", job / "output"
    k = KaggleClient()
    model_ref = ensure_model(k, cfg)
    files_ref = f"{k.user}/ta-files-{digest}"
    if not k.dataset_exists(files_ref):
        log(f"enviando {len(files)} arquivo(s) para um dataset privado")
        k.upload_dataset(f"ta-files-{digest}", f"ta-files-{digest}", {jf.stored: f for jf, f in zip(cfg.files, files)})
    for session in range(1, max_sessions + 1):
        with tempfile.TemporaryDirectory() as tmp:
            up = {"app.bin": build_bundle(cfg, Path(tmp) / "app.bin")}
            if ckpt.exists():
                up["checkpoint.sqlite"] = ckpt
            log(f"sessão {session}: enviando código e checkpoint")
            job_ref = k.upload_dataset(f"ta-job-{digest}", f"ta-job-{digest}", up)
        nb = translate_notebook({p: version(p) for p in PINNED}, TESSERACT[cfg.source])
        t = time.time()
        ref = k.push_notebook(f"ta-run-{digest}", nb, gpu=True, datasets=[files_ref, job_ref], kernels=[model_ref], timeout_s=cfg.time_budget_s + 3600)
        time.sleep(10)
        k.wait(ref)
        log(f"kernel levou {time.time() - t:.0f}s; baixando resultado")
        shutil.rmtree(got, ignore_errors=True)
        k.download_output(ref, got)
        if (got / "checkpoint.sqlite").exists():
            shutil.copy2(got / "checkpoint.sqlite", ckpt)
        report = json.loads((got / "report.json").read_text())
        if report["status"] == "complete":
            return report, got
        log("trabalho incompleto; retomando do checkpoint em nova sessão")
    raise KaggleError("número máximo de sessões atingido; rode de novo para continuar")


def run_local(files: list[Path], cfg: JobConfig) -> tuple[dict, Path]:
    from translate_anything.pipeline import run

    ensure_fonts()
    model = local_model(cfg)
    work, inputs = HOME / "local" / f"{cfg.source}-{cfg.target}", Path(tempfile.mkdtemp(prefix="ta-"))
    try:
        for jf, f in zip(cfg.files, files):
            shutil.copy2(f, inputs / jf.stored)
        return run(cfg, inputs, model, work, device="cpu"), work
    finally:
        shutil.rmtree(inputs, ignore_errors=True)
