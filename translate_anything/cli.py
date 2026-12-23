"""Command-line interface."""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

from rich.console import Console
from rich.table import Table

from translate_anything import __version__
from translate_anything.config import HOME, LANGUAGE_PAIRS, LOCALE, JobConfig, JobFile
from translate_anything.formats import HINTS, REGISTRY, handler_class, open_handler, supported

con = Console(highlight=False)


def parse_pages(spec: str | None) -> list[int] | None:
    if not spec:
        return None
    pages: set[int] = set()
    try:
        for part in spec.split(","):
            a, _, b = part.strip().partition("-")
            pages.update(range(int(a), int(b or a) + 1))
    except ValueError:
        raise SystemExit(f"[error] invalid page range: {spec!r} (e.g. 1-10,42)") from None
    return sorted(pages)


def collect(inputs: list[Path]) -> list[tuple[Path, Path]]:
    """(file, relative path) of each input; folders are walked recursively."""
    out: list[tuple[Path, Path]] = []
    for p in inputs:
        if p.is_dir():
            out += [(f, f.relative_to(p)) for f in sorted(p.rglob("*"))
                    if f.is_file() and supported(f) and not any(q.startswith((".", "~$")) for q in f.relative_to(p).parts)]
        elif not p.is_file():
            raise SystemExit(f"[error] file not found: {p}")
        elif not supported(p):
            hint = HINTS.get(p.suffix.lower())
            raise SystemExit(f"[error] unsupported format: {p.suffix or p.name}" + (f". Convert it to {hint} and try again" if hint else ". See: translate-anything formats"))
        else:
            out.append((p, Path(p.name)))
    if not out:
        raise SystemExit("[error] no translatable file found")
    return out


def destination(rel: Path, src: Path, target: str, output: Path | None, single: bool) -> Path:
    if output and single and output.suffix:
        return output
    name = f"{rel.stem}.{target}{rel.suffix}"
    return (output / rel.parent / name) if output else src.with_name(name)


def cmd_translate(a) -> int:
    from translate_anything.pipeline import render_report

    found = collect(a.inputs)
    pages = parse_pages(a.pages)
    cfg = JobConfig(source=a.source, target=a.target, compute_type=a.compute_type, batch_size=a.batch_size, beam_size=a.beam_size,
                    translate_images=not a.no_image_text, benchmark_int8=a.benchmark,
                    files=[JobFile(stored=f"f{i}.bin", ext=f.suffix.lower(), pages=pages if f.suffix.lower() == ".pdf" else None) for i, (f, _) in enumerate(found)])
    try:
        cfg.pair
    except ValueError as e:
        raise SystemExit(f"[error] {e}") from None
    targets = [destination(rel, f, a.target, a.output, len(found) == 1 and not a.inputs[0].is_dir()) for f, rel in found]
    clash = [t for t, (f, _) in zip(targets, found) if t.resolve() == f.resolve()]
    if clash:
        raise SystemExit(f"[error] the output would overwrite the original: {clash[0]}")
    if len(set(targets)) != len(targets):
        raise SystemExit("[error] two inputs would produce the same output file; translate them into separate folders")
    existing = [t for t in targets if t.exists()]
    if existing and not a.force:
        raise SystemExit(f"[error] already exists: {existing[0]} (use --force to replace)")
    con.print(f"[bold]{len(found)}[/] file(s) · {cfg.source} → {LOCALE[cfg.target]} · {cfg.pair.hf_model} · {a.backend}")

    if a.backend == "local":
        from translate_anything.kaggle.runner import run_local
        report, folder = run_local([f for f, _ in found], cfg)
    else:
        from translate_anything.kaggle.runner import run_kaggle
        report, folder = run_kaggle([f for f, _ in found], cfg, a.max_sessions)
    failed = 0
    table = Table("file", "format", "segments", "issues", "result")
    for (f, _), jf, t, entry in zip(found, cfg.files, targets, report["files"]):
        ok = entry["status"] == "ok"
        failed += not ok
        t.parent.mkdir(parents=True, exist_ok=True)
        if ok:
            shutil.copy2(folder / f"{jf.stored}.out{jf.ext}", t)
        if not a.no_report:
            t.with_name(t.name + ".report.md").write_text(render_report(f.name, report, entry), encoding="utf-8")
        table.add_row(f.name, entry.get("format", "-"), str(entry.get("segments", "-")), str(len(entry["issues"])), str(t) if ok else f"[red]{entry['error']}[/]")
    con.print(table)
    return 1 if failed else 0


def cmd_inspect(a) -> int:
    """Reads the files locally and shows what would be translated, without uploading anything."""
    table = Table("file", "format", "segments", "words", "note")
    for f, _ in collect(a.inputs):
        try:
            h = open_handler(f, JobConfig(source=a.source, target=a.target, translate_images=False))
            ps = h.extract()
            table.add_row(f.name, h.label, str(len(ps)), str(sum(len(p.text.split()) for p in ps)), "")
            if a.show:
                for p in ps[:a.show]:
                    con.print(f"  [dim]{h.unit} {p.page}[/] {p.text[:160]!r}", markup=True)
        except Exception as e:  # noqa: BLE001
            table.add_row(f.name, "-", "-", "-", f"[red]{e}[/]")
    con.print(table)
    return 0


def cmd_formats(_) -> int:
    groups: dict[str, list[str]] = {}
    for ext in REGISTRY:
        groups.setdefault(handler_class(ext).label, []).append(ext)
    table = Table("format", "extensions")
    for label, exts in groups.items():
        table.add_row(label, " ".join(exts))
    con.print(table)
    return 0


def cmd_languages(_) -> int:
    table = Table("pair", "target", "model", "glossary", "license")
    for (s, t), p in LANGUAGE_PAIRS.items():
        table.add_row(f"{s} → {t}", LOCALE[t], p.hf_model, "yes" if JobConfig(source=s, target=t).glossary_path.exists() else "-", p.license)
    con.print(table)
    return 0


def cmd_doctor(_) -> int:
    """Checks everything that usually goes wrong before wasting time."""
    ok = True

    def line(good: bool | None, text: str) -> None:
        con.print(("[green]ok[/]    " if good else "[yellow]warn[/]  " if good is None else "[red]fail[/]  ") + text)

    from translate_anything.fonts import ensure_fonts
    try:
        ensure_fonts()
        line(True, "fonts")
    except (SystemExit, OSError) as e:
        ok = False
        line(False, f"fonts: {e}")
    try:
        from translate_anything.kaggle.client import KaggleClient
        k = KaggleClient()
        k.api.kernels_list(mine=True, page_size=1)
        line(True, f"Kaggle credential accepted (from {k.source})")
        try:
            gpu = next(q for q in k.quota() if "gpu" in q[0].lower())
            line(True, f"GPU quota: {gpu[1]}")
        except Exception:  # noqa: BLE001
            line(None, "could not read the GPU quota (kaggle.com/settings)")
    except Exception as e:  # noqa: BLE001
        ok = False
        line(False, f"Kaggle: {e}")
    line(True if shutil.which("tesseract") else None, "local tesseract" + ("" if shutil.which("tesseract") else " missing (only needed with --backend local)"))
    con.print(f"[dim]state in {HOME}[/]")
    return 0 if ok else 1


def cmd_clean(a) -> int:
    """Deletes from Kaggle the datasets and notebooks created by this tool (ta- prefix)."""
    from translate_anything.kaggle.client import KaggleClient
    k = KaggleClient()
    items = k.owned("ta-", keep_models=not a.models)
    if not items:
        con.print("nothing to delete")
        return 0
    for kind, ref in items:
        con.print(f"  {kind}: {ref}")
    if not a.yes and input(f"Delete {len(items)} item(s) from your Kaggle account? [y/N] ").strip().lower() not in ("y", "yes"):
        con.print("cancelled")
        return 1
    for kind, ref in items:
        k.delete(kind, ref)
    con.print("deleted")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="translate-anything", description="Translates documents while keeping their formatting, with NMT on Kaggle's free GPU.")
    ap.add_argument("--version", action="version", version=__version__)
    sub = ap.add_subparsers(dest="cmd", required=True, metavar="command")

    def languages(p) -> None:
        p.add_argument("-s", "--source", default="en", help="source language (default: en)")
        p.add_argument("-t", "--target", default="pt", help="target language (default: pt)")

    t = sub.add_parser("translate", help="translate files or whole folders")
    t.add_argument("inputs", nargs="+", type=Path, metavar="file|folder")
    languages(t)
    t.add_argument("-o", "--output", type=Path, help="output file (single input) or folder (default: next to the original)")
    t.add_argument("--backend", choices=["kaggle", "local"], default="kaggle", help="where the model runs (default: kaggle)")
    t.add_argument("--pages", help="only these PDF pages, e.g. 1-10,42")
    t.add_argument("--no-image-text", action="store_true", help="do not translate text inside PDF figures")
    t.add_argument("--no-report", action="store_true", help="do not write the .report.md file")
    t.add_argument("--force", action="store_true", help="replace existing outputs")
    t.add_argument("--compute-type", default="float16", choices=["float16", "int8_float16", "int8"])
    t.add_argument("--batch-size", type=int, default=32)
    t.add_argument("--beam-size", type=int, default=4)
    t.add_argument("--benchmark", action="store_true", help="compare FP16 and INT8 on your document")
    t.add_argument("--max-sessions", type=int, default=5, help="chained Kaggle sessions (default: 5)")
    t.set_defaults(fn=cmd_translate)

    i = sub.add_parser("inspect", help="show what would be translated, without uploading anything")
    i.add_argument("inputs", nargs="+", type=Path, metavar="file|folder")
    languages(i)
    i.add_argument("--show", type=int, default=0, metavar="N", help="print the first N segments")
    i.set_defaults(fn=cmd_inspect)
    sub.add_parser("formats", help="list supported formats").set_defaults(fn=cmd_formats)
    sub.add_parser("languages", help="list language pairs").set_defaults(fn=cmd_languages)
    sub.add_parser("doctor", help="check credential, quota and fonts").set_defaults(fn=cmd_doctor)
    c = sub.add_parser("clean", help="delete from Kaggle what this tool created")
    c.add_argument("--models", action="store_true", help="also delete the converted models")
    c.add_argument("-y", "--yes", action="store_true", help="do not ask for confirmation")
    c.set_defaults(fn=cmd_clean)
    return ap


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    try:
        return a.fn(a)
    except KeyboardInterrupt:
        print("\n[local] interrupted; if the kernel already started, it keeps running on Kaggle", file=sys.stderr)
        return 130
    except Exception as e:  # noqa: BLE001
        from translate_anything.kaggle.client import KaggleError
        if isinstance(e, KaggleError):
            print(f"[error] {e}", file=sys.stderr)
            return 2
        raise


if __name__ == "__main__":
    sys.exit(main())
