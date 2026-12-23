"""Interface de linha de comando."""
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
        raise SystemExit(f"[erro] intervalo de páginas inválido: {spec!r} (ex.: 1-10,42)") from None
    return sorted(pages)


def collect(inputs: list[Path]) -> list[tuple[Path, Path]]:
    """(arquivo, caminho relativo) de cada entrada; pastas são percorridas inteiras."""
    out: list[tuple[Path, Path]] = []
    for p in inputs:
        if p.is_dir():
            out += [(f, f.relative_to(p)) for f in sorted(p.rglob("*"))
                    if f.is_file() and supported(f) and not any(q.startswith((".", "~$")) for q in f.relative_to(p).parts)]
        elif not p.is_file():
            raise SystemExit(f"[erro] arquivo não encontrado: {p}")
        elif not supported(p):
            hint = HINTS.get(p.suffix.lower())
            raise SystemExit(f"[erro] formato não suportado: {p.suffix or p.name}" + (f". Converta para {hint} e tente de novo" if hint else ". Veja: translate-anything formats"))
        else:
            out.append((p, Path(p.name)))
    if not out:
        raise SystemExit("[erro] nenhum arquivo traduzível encontrado")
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
        raise SystemExit(f"[erro] {e}") from None
    targets = [destination(rel, f, a.target, a.output, len(found) == 1 and not a.inputs[0].is_dir()) for f, rel in found]
    clash = [t for t, (f, _) in zip(targets, found) if t.resolve() == f.resolve()]
    if clash:
        raise SystemExit(f"[erro] a saída sobrescreveria o original: {clash[0]}")
    if len(set(targets)) != len(targets):
        raise SystemExit("[erro] duas entradas gerariam o mesmo arquivo de saída; traduza-as em pastas separadas")
    existing = [t for t in targets if t.exists()]
    if existing and not a.force:
        raise SystemExit(f"[erro] já existe: {existing[0]} (use --force para substituir)")
    con.print(f"[bold]{len(found)}[/] arquivo(s) · {cfg.source} → {LOCALE[cfg.target]} · {cfg.pair.hf_model} · {a.backend}")

    if a.backend == "local":
        from translate_anything.kaggle.runner import run_local
        report, folder = run_local([f for f, _ in found], cfg)
    else:
        from translate_anything.kaggle.runner import run_kaggle
        report, folder = run_kaggle([f for f, _ in found], cfg, a.max_sessions)
    failed = 0
    table = Table("arquivo", "formato", "trechos", "ocorrências", "resultado")
    for (f, _), jf, t, entry in zip(found, cfg.files, targets, report["arquivos"]):
        ok = entry["status"] == "ok"
        failed += not ok
        t.parent.mkdir(parents=True, exist_ok=True)
        if ok:
            shutil.copy2(folder / f"{jf.stored}.out{jf.ext}", t)
        if not a.no_report:
            t.with_name(t.name + ".report.md").write_text(render_report(f.name, report, entry), encoding="utf-8")
        table.add_row(f.name, entry.get("formato", "-"), str(entry.get("trechos", "-")), str(len(entry["ocorrencias"])), str(t) if ok else f"[red]{entry['erro']}[/]")
    con.print(table)
    return 1 if failed else 0


def cmd_inspect(a) -> int:
    """Lê os arquivos localmente e mostra o que seria traduzido, sem enviar nada."""
    table = Table("arquivo", "formato", "trechos", "palavras", "observação")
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
    table = Table("formato", "extensões")
    for label, exts in groups.items():
        table.add_row(label, " ".join(exts))
    con.print(table)
    return 0


def cmd_languages(_) -> int:
    table = Table("par", "destino", "modelo", "glossário", "licença")
    for (s, t), p in LANGUAGE_PAIRS.items():
        table.add_row(f"{s} → {t}", LOCALE[t], p.hf_model, "sim" if JobConfig(source=s, target=t).glossary_path.exists() else "-", p.license)
    con.print(table)
    return 0


def cmd_doctor(_) -> int:
    """Confere tudo que costuma dar errado antes de gastar tempo."""
    ok = True

    def line(good: bool | None, text: str) -> None:
        con.print(("[green]ok[/]    " if good else "[yellow]aviso[/] " if good is None else "[red]falha[/] ") + text)

    from translate_anything.fonts import ensure_fonts
    try:
        ensure_fonts()
        line(True, "fontes")
    except (SystemExit, OSError) as e:
        ok = False
        line(False, f"fontes: {e}")
    try:
        from translate_anything.kaggle.client import KaggleClient
        k = KaggleClient()
        k.api.kernels_list(mine=True, page_size=1)
        line(True, "credencial do Kaggle aceita")
        try:
            gpu = next(q for q in k.quota() if "gpu" in q[0].lower())
            line(True, f"cota de GPU: {gpu[1]}")
        except Exception:  # noqa: BLE001
            line(None, "não consegui ler a cota de GPU (kaggle.com/settings)")
    except Exception as e:  # noqa: BLE001
        ok = False
        line(False, f"Kaggle: {e}")
    line(True if shutil.which("tesseract") else None, "tesseract local" + ("" if shutil.which("tesseract") else " ausente (só faz falta com --backend local)"))
    con.print(f"[dim]estado em {HOME}[/]")
    return 0 if ok else 1


def cmd_clean(a) -> int:
    """Apaga do Kaggle os datasets e notebooks criados por esta ferramenta (prefixo ta-)."""
    from translate_anything.kaggle.client import KaggleClient
    k = KaggleClient()
    items = k.owned("ta-", keep_models=not a.models)
    if not items:
        con.print("nada para apagar")
        return 0
    for kind, ref in items:
        con.print(f"  {kind}: {ref}")
    if not a.yes and input(f"Apagar {len(items)} item(ns) do seu Kaggle? [s/N] ").strip().lower() not in ("s", "sim", "y", "yes"):
        con.print("cancelado")
        return 1
    for kind, ref in items:
        k.delete(kind, ref)
    con.print("apagado")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="translate-anything", description="Traduz documentos preservando a formatação, com NMT na GPU gratuita do Kaggle.")
    ap.add_argument("--version", action="version", version=__version__)
    sub = ap.add_subparsers(dest="cmd", required=True, metavar="comando")

    def languages(p) -> None:
        p.add_argument("-s", "--source", default="en", help="idioma de origem (padrão: en)")
        p.add_argument("-t", "--target", default="pt", help="idioma de destino (padrão: pt)")

    t = sub.add_parser("translate", help="traduz arquivos ou pastas inteiras")
    t.add_argument("inputs", nargs="+", type=Path, metavar="arquivo|pasta")
    languages(t)
    t.add_argument("-o", "--output", type=Path, help="arquivo (entrada única) ou pasta de saída (padrão: ao lado do original)")
    t.add_argument("--backend", choices=["kaggle", "local"], default="kaggle", help="onde o modelo roda (padrão: kaggle)")
    t.add_argument("--pages", help="só estas páginas de PDFs, ex.: 1-10,42")
    t.add_argument("--no-image-text", action="store_true", help="não traduz texto dentro das figuras de PDFs")
    t.add_argument("--no-report", action="store_true", help="não grava o relatório .report.md")
    t.add_argument("--force", action="store_true", help="substitui saídas existentes")
    t.add_argument("--compute-type", default="float16", choices=["float16", "int8_float16", "int8"])
    t.add_argument("--batch-size", type=int, default=32)
    t.add_argument("--beam-size", type=int, default=4)
    t.add_argument("--benchmark", action="store_true", help="compara FP16 e INT8 no seu documento")
    t.add_argument("--max-sessions", type=int, default=5, help="sessões encadeadas do Kaggle (padrão: 5)")
    t.set_defaults(fn=cmd_translate)

    i = sub.add_parser("inspect", help="mostra o que seria traduzido, sem enviar nada")
    i.add_argument("inputs", nargs="+", type=Path, metavar="arquivo|pasta")
    languages(i)
    i.add_argument("--show", type=int, default=0, metavar="N", help="imprime os N primeiros trechos")
    i.set_defaults(fn=cmd_inspect)
    sub.add_parser("formats", help="lista os formatos suportados").set_defaults(fn=cmd_formats)
    sub.add_parser("languages", help="lista os pares de idiomas").set_defaults(fn=cmd_languages)
    sub.add_parser("doctor", help="verifica credencial, cota e fontes").set_defaults(fn=cmd_doctor)
    c = sub.add_parser("clean", help="apaga do Kaggle o que a ferramenta criou")
    c.add_argument("--models", action="store_true", help="apaga também os modelos convertidos")
    c.add_argument("-y", "--yes", action="store_true", help="não pede confirmação")
    c.set_defaults(fn=cmd_clean)
    return ap


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    try:
        return a.fn(a)
    except KeyboardInterrupt:
        print("\n[local] interrompido; se o kernel já começou, ele segue no Kaggle", file=sys.stderr)
        return 130
    except Exception as e:  # noqa: BLE001
        from translate_anything.kaggle.client import KaggleError
        if isinstance(e, KaggleError):
            print(f"[erro] {e}", file=sys.stderr)
            return 2
        raise


if __name__ == "__main__":
    sys.exit(main())
