"""Orquestrador local: envia o PDF ao Kaggle, acompanha a GPU e baixa o resultado."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
import zipfile
from importlib.metadata import version
from pathlib import Path

from config import ROOT, JobConfig
from core.kaggle_client import KaggleClient, KaggleError
from fonts.fetch import ensure_fonts
from notebooks.build import model_notebook, translate_notebook

CODE = ["config.py", "glossary.json", "core", "schemas", "fonts"]
PINNED = ["pymupdf", "ctranslate2", "sentencepiece", "pysbd"]


def parse_pages(spec: str | None) -> list[int] | None:
    if not spec:
        return None
    pages: set[int] = set()
    for part in spec.split(","):
        a, _, b = part.strip().partition("-")
        pages.update(range(int(a), int(b or a) + 1))
    return sorted(pages)


def build_bundle(cfg: JobConfig, dest: Path) -> Path:
    """Código + fontes. Extensão .bin impede o Kaggle de descompactar sozinho."""
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as z:
        for item in CODE:
            p = ROOT / item
            for f in [p] if p.is_file() else sorted(p.rglob("*")):
                if f.is_file() and "__pycache__" not in f.parts and f.name != ".gitkeep":
                    z.write(f, f.relative_to(ROOT))
        z.writestr("job.json", cfg.model_dump_json(indent=1))
    return dest


def ensure_model(k: KaggleClient, cfg: JobConfig) -> str:
    """Converte o modelo uma única vez, num kernel de CPU cuja saída é reaproveitada."""
    slug = f"pdftr-model-{cfg.source}-{cfg.target}"
    ref = f"{k.user}/{slug}"
    try:
        state, _ = k.status(ref)
    except Exception:  # noqa: BLE001 - ainda não existe
        state = "missing"
    if state in ("queued", "running"):
        k.wait(ref)
    elif state != "complete":
        print("[local] convertendo o modelo para CTranslate2 (só na primeira vez)")
        k.push_notebook(slug, model_notebook(cfg.pair.hf_model, cfg.pair.revision), gpu=False)
        k.wait(ref)
    return ref


def main() -> int:
    ap = argparse.ArgumentParser(description="Traduz um PDF preservando o layout, usando a GPU do Kaggle.")
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--output", type=Path)
    ap.add_argument("--source", default="en")
    ap.add_argument("--target", default="pt")
    ap.add_argument("--pages", help="ex.: 1-10,42,300 (padrão: tudo)")
    ap.add_argument("--compute-type", default="float16", choices=["float16", "int8_float16", "int8"])
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--beam-size", type=int, default=4)
    ap.add_argument("--benchmark-int8", action="store_true", help="compara FP16 e INT8 na amostra")
    ap.add_argument("--no-image-text", action="store_true", help="não traduz rótulos dentro de figuras")
    ap.add_argument("--max-sessions", type=int, default=5, help="sessões do Kaggle para retomar o trabalho")
    a = ap.parse_args()

    if not a.input.is_file():
        ap.error(f"arquivo não encontrado: {a.input}")
    with a.input.open("rb") as f:
        if f.read(5) != b"%PDF-":
            ap.error("o arquivo de entrada não é um PDF")
    cfg = JobConfig(source=a.source, target=a.target, pages=parse_pages(a.pages), compute_type=a.compute_type,
                    batch_size=a.batch_size, beam_size=a.beam_size, benchmark_int8=a.benchmark_int8,
                    translate_images=not a.no_image_text)
    cfg.pair  # valida o par de idiomas
    output = a.output or ROOT / "output" / f"{a.input.stem}_{a.target}.pdf"
    output.parent.mkdir(parents=True, exist_ok=True)

    ensure_fonts()
    digest = hashlib.sha256(a.input.read_bytes()).hexdigest()[:10]
    job = ROOT / "storage" / digest
    job.mkdir(parents=True, exist_ok=True)
    ckpt = job / "checkpoint.sqlite"
    k = KaggleClient()
    model_ref = ensure_model(k, cfg)

    print("[local] enviando PDF (dataset privado)")
    book_marker = job / "book.uploaded"
    book_ref = f"{k.user}/pdftr-book-{digest}"
    if not (book_marker.exists() and k._dataset_exists(book_ref)):
        k.upload_dataset(f"pdftr-book-{digest}", f"pdftr-book-{digest}", {"book.pdf": a.input})
        book_marker.touch()

    for session in range(1, a.max_sessions + 1):
        files = {"app.bin": build_bundle(cfg, job / "app.bin")}
        if ckpt.exists():
            files["checkpoint.sqlite"] = ckpt
        print(f"[local] sessão {session}: enviando código e checkpoint")
        job_ref = k.upload_dataset(f"pdftr-job-{digest}", f"pdftr-job-{digest}", files)
        nb = translate_notebook({p: version(p) for p in PINNED})
        t = time.time()
        ref = k.push_notebook(f"pdftr-run-{digest}", nb, gpu=True, datasets=[book_ref, job_ref], kernels=[model_ref],
                              timeout_s=cfg.time_budget_s + 3600)
        time.sleep(10)
        k.wait(ref)
        print(f"[local] kernel levou {time.time() - t:.0f}s; baixando resultado")
        got = job / "output"
        shutil.rmtree(got, ignore_errors=True)
        k.download_output(ref, got)
        if (got / "checkpoint.sqlite").exists():
            shutil.copy2(got / "checkpoint.sqlite", ckpt)
        if json.loads((got / "status.json").read_text())["status"] == "complete":
            shutil.copy2(got / "translated.pdf", output)
            report = output.with_name(output.stem + "_relatorio.md")
            shutil.copy2(got / "report.md", report)
            shutil.copy2(got / "report.json", report.with_suffix(".json"))
            print(f"[local] pronto: {output}\n[local] relatório: {report}")
            return 0
        print("[local] trabalho incompleto; retomando do checkpoint em nova sessão")
    print("[local] número máximo de sessões atingido; rode de novo para continuar", file=sys.stderr)
    return 2


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KaggleError as e:
        sys.exit(f"[erro] {e}")
    except KeyboardInterrupt:
        sys.exit("[local] interrompido; o kernel segue no Kaggle e o cache será reaproveitado")
