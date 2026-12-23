"""Pipeline completo. É este módulo que roda dentro do Kaggle.

    python -m core.pipeline --input livro.pdf --config job.json --model DIR --out DIR
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import resource
import time
from pathlib import Path

import pymupdf

from config import ROOT, JobConfig
from core import ocr
from core.checkpoint import Checkpoint
from core.layout import build_paragraphs, link_across_pages
from core.parser import parse_page, text_length
from core.renderer import Renderer
from core.segmenter import Glossary
from core.translator import LOG, DocumentTranslator, Engine, TimeBudgetExceeded, collect_acronyms, detok
from core.validator import content_check, validate_page
from schemas import Paragraph, Region, Run, Style


def say(*a) -> None:
    print(LOG, *a, flush=True)


def rss_mb() -> int:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024


def _ocr_paragraph(i: int, it: ocr.ImageText) -> Paragraph:
    reg = Region(page=it.page, bbox=it.bbox, lines=[it.bbox], baseline=it.bbox[3], pitch=it.size, first_x=it.bbox[0],
                 left=it.bbox[0], right=it.room[2])
    return Paragraph(id=f"ocr{i}", kind="ocr", runs=[Run(text=it.text, style=Style(font="ocr", size=it.size))], regions=[reg])


def benchmark(model_dir: Path, cfg: JobConfig, sample: list[str], work: Path) -> dict:
    """FP16 x INT8 nas mesmas frases: velocidade e concordância das traduções."""
    res, outs = {}, {}
    for ct in ("float16", "int8_float16"):
        db = work / f"bench_{ct}.sqlite"
        db.unlink(missing_ok=True)
        ck = Checkpoint(db)
        e = Engine(model_dir, cfg, ck, ct)
        e._run(sample[:8])  # aquecimento
        t = time.time()
        got = e._run(sample)
        dt = time.time() - t
        outs[ct] = [detok(r.hypotheses[0])[0] for r in got]
        res[ct] = {"segundos": round(dt, 2), "sentencas_s": round(len(sample) / dt, 1),
                   "score_medio": round(sum(r.scores[0] for r in got) / len(got), 4)}
        ck.close()
        db.unlink()
        del e
    same = sum(a == b for a, b in zip(*outs.values()))
    res["identicas"] = f"{same}/{len(sample)}"
    res["divergencias"] = [{"fp16": a, "int8": b} for a, b in zip(*outs.values()) if a != b][:5]
    return res


def run(input_pdf: Path, cfg: JobConfig, model_dir: Path, out: Path) -> dict:
    t0 = time.time()
    out.mkdir(parents=True, exist_ok=True)
    src = pymupdf.open(input_pdf)
    if src.needs_pass:
        raise SystemExit("PDF protegido por senha")
    numbers = [n - 1 for n in cfg.pages if 0 < n <= len(src)] if cfg.pages else list(range(len(src)))
    chosen = set(numbers)
    ckpt = Checkpoint(out / "checkpoint.sqlite")
    say(f"{len(numbers)} de {len(src)} páginas | cache inicial: {ckpt.count()} sentenças")

    # 1-4. extração, OCR e representação intermediária ---------------------------------
    paras: list[Paragraph] = []
    image_items: list[ocr.ImageText] = []
    issues: list[dict] = []
    kept = collections.Counter()
    prev: list[Paragraph] | None = None
    has_ocr = ocr.available()
    figures = 0
    if not has_ocr:
        say("AVISO: tesseract ausente; textos em imagens não serão tratados")
        issues.append({"type": "ocr_indisponivel", "page": 0})
    tp = time.time()
    for i, n in enumerate(numbers):
        page = src[n]
        raw = parse_page(page)
        cur = build_paragraphs(raw)
        if prev is not None and n - 1 in chosen:
            link_across_pages(prev, cur)
        paras += cur
        prev = cur
        area = sum(abs((r & page.rect).get_area()) for r in raw.images) / abs(page.rect.get_area())
        scanned = text_length(page) < 30 and area > 0.7
        if has_ocr and raw.images and cfg.translate_images:
            if n == 0 and scanned:
                issues.append({"type": "capa_preservada", "page": 1})
            else:
                for r in ([page.rect] if scanned else raw.images):
                    try:
                        skipped: list[dict] = []
                        got = ocr.read_region(page, pymupdf.Rect(r), cfg.ocr_language, cfg.ocr_dpi, scanned=scanned, skipped=skipped)
                        figures += 1
                        for it in got:
                            it.figure = figures
                        # figura densa ou mal lida: traduzir só parte dela confunde mais do que ajuda
                        if got and not scanned and (len(got) > cfg.max_figure_labels or len(skipped) > 0.25 * len(got)):
                            issues.append({"type": "figura_mantida_no_original", "page": n + 1, "motivo": "densa ou OCR incerto",
                                           "rotulos": [it.text for it in got] + [q["texto"] for q in skipped]})
                        else:
                            image_items += got
                            issues += skipped
                    except (RuntimeError, OSError) as e:
                        issues.append({"type": "ocr_falhou", "page": n + 1, "erro": str(e)[:120]})
        if (i + 1) % 100 == 0 or i + 1 == len(numbers):
            rate = (i + 1) / (time.time() - tp)
            say(f"extração {i + 1}/{len(numbers)} páginas | {rate:.1f} pág/s | restam {(len(numbers) - i - 1) / rate:.0f}s | RAM {rss_mb()}MB")
        if i % 50 == 0:
            pymupdf.TOOLS.store_shrink(100)
    for p in paras:
        kept[p.kind] += 1
    text_paras = [p for p in paras if p.kind == "text"]
    ocr_paras = [_ocr_paragraph(i, it) for i, it in enumerate(image_items)]
    for p in paras:
        if p.kind == "code":
            issues.append({"type": "codigo_preservado", "page": p.regions[0].page + 1, "texto": p.text[:100]})
        elif p.kind == "formula" and len(p.text) > 60 and sum(r.atom is None for r in p.runs):
            issues.append({"type": "paragrafo_com_fracao_mantido", "page": p.regions[0].page + 1, "texto": p.text[:200]})
    toc = src.get_toc(simple=False) if not cfg.pages else []
    toc_paras = [Paragraph(id=f"toc{i}", runs=[Run(text=t[1], style=Style(font="toc", size=10))],
                           regions=[Region(page=max(0, t[2] - 1), bbox=(0, 0, 1, 1), lines=[], baseline=0, pitch=1, first_x=0, left=0, right=1)])
                 for i, t in enumerate(toc) if t[1].strip()]

    # 5-7. tradução na GPU ---------------------------------------------------------------
    acronyms = collect_acronyms(text_paras)
    bench = None
    if cfg.benchmark_int8:
        from core.segmenter import build_units
        probe = Engine(model_dir, cfg, ckpt)
        sample = [u.text for p in text_paras for u in build_units(p, probe.count, cfg.max_source_tokens) if u.translate and len(u.text) > 40]
        del probe
        random.Random(0).shuffle(sample)
        bench = benchmark(model_dir, cfg, sample[:400], out)
        say("FP16 x INT8:", json.dumps({k: v for k, v in bench.items() if k != "divergencias"}, ensure_ascii=False))
    engine = Engine(model_dir, cfg, ckpt)
    engine.deadline = t0 + cfg.time_budget_s
    say(f"motor: {engine.device} x{engine.replicas} {engine.compute_type} | {len(text_paras)} parágrafos, {len(ocr_paras)} rótulos em imagens")
    tr = DocumentTranslator(engine, Glossary(ROOT / "glossary.json"), acronyms)
    tt = time.time()
    try:
        done = tr.translate(text_paras + toc_paras + ocr_paras)
    except TimeBudgetExceeded:
        ckpt.close()
        say("limite de tempo atingido: checkpoint salvo, retome com o mesmo comando")
        (out / "status.json").write_text(json.dumps({"status": "incomplete"}))
        return {"status": "incomplete"}
    t_translate = time.time() - tt
    issues += tr.issues
    ckpt.mark_pages([n + 1 for n in numbers], "translated")

    # 8-11. reconstrução -------------------------------------------------------------------
    dst = pymupdf.open(input_pdf)
    rend = Renderer(src, cfg.min_font_scale)
    changed = [p for p in text_paras if "".join(r.text for r in done[p.id]).strip() != p.text.strip()]
    by_page: dict[int, list] = collections.defaultdict(list)
    for p in changed:
        for reg in p.regions:
            by_page[reg.page].append((p, reg))
        if bad := content_check(p, done[p.id]):
            issues.append(bad)
    tr0 = time.time()
    for i, n in enumerate(numbers):
        rend.erase(dst[n], by_page.get(n, []))
        if (i + 1) % 200 == 0:
            say(f"limpeza {i + 1}/{len(numbers)} páginas | RAM {rss_mb()}MB")
            pymupdf.TOOLS.store_shrink(100)
    items = [(p, done[p.id]) for p in changed]
    for i in range(0, len(items), 400):
        rend.draw(dst, items[i:i + 400])
        say(f"composição {min(i + 400, len(items))}/{len(items)} parágrafos")
    img = [(it, "".join(r.text for r in done[p.id])) for it, p in zip(image_items, ocr_paras)]
    img = rend.draw_image_text(dst, img)
    issues += rend.report.issues
    for i, t in enumerate(toc):
        if f"toc{i}" in done:
            dst.set_toc_item(i, title="".join(r.text for r in done[f"toc{i}"]))
    if cfg.pages:
        dst.select(numbers)
        src.select(numbers)
    dst.set_metadata({**(dst.metadata or {}), "producer": "pdf-translator (OPUS-MT + PyMuPDF)"})
    dst.subset_fonts(fallback=False)
    target = out / "translated.pdf"
    dst.save(target, garbage=4, deflate=True, use_objstms=1)
    dst.close()
    t_render = time.time() - tr0

    # 12. validação ---------------------------------------------------------------------------
    tv = time.time()
    check = pymupdf.open(target)
    touched_img = collections.defaultdict(list)
    for it, _ in img:
        touched_img[it.page].append(it.room)
    for i, n in enumerate(numbers):
        areas = [(min(r.first_x, r.left), r.bbox[1], r.right, max(r.bbox[3], r.bottom)) for _, r in by_page.get(n, [])] + touched_img[n]
        for q in validate_page(src[i if cfg.pages else n], check[i if cfg.pages else n], areas):
            issues.append({**q, "page": n + 1})
        if (i + 1) % 200 == 0:
            say(f"validação {i + 1}/{len(numbers)} páginas")
    ckpt.mark_pages([n + 1 for n in numbers], "done")
    ckpt.close()

    total = time.time() - t0
    tokens = engine.stats["source_tokens"]
    summary = {
        "status": "complete", "paginas": len(numbers), "paragrafos": dict(kept), "paragrafos_alterados": len(changed),
        "rotulos_em_imagens_traduzidos": len(img),
        "tempo_s": {"total": round(total, 1), "traducao": round(t_translate, 1), "reconstrucao": round(t_render, 1), "validacao": round(time.time() - tv, 1)},
        "velocidade": {"tokens_s": round(tokens / max(0.1, engine.stats["gpu_seconds"])), "paginas_min": round(len(numbers) / total * 60, 1)},
        "memoria": {"ram_pico_mb": rss_mb(), "vram_pico_mb": engine.peak_vram},
        "motor": {"dispositivo": engine.device, "gpus": engine.replicas, "compute_type": engine.compute_type, "batch_final": engine.batch, **engine.stats},
        "benchmark_int8": bench,
        "ocorrencias": dict(collections.Counter(q["type"] for q in issues)),
    }
    (out / "report.json").write_text(json.dumps({"resumo": summary, "ocorrencias": issues}, ensure_ascii=False, indent=1))
    (out / "report.md").write_text(render_report(summary, issues))
    (out / "status.json").write_text(json.dumps({"status": "complete"}))
    say("resumo:", json.dumps({k: v for k, v in summary.items() if k != "benchmark_int8"}, ensure_ascii=False))
    return summary


def render_report(s: dict, issues: list[dict]) -> str:
    md = ["# Relatório da tradução", "", "```json", json.dumps(s, ensure_ascii=False, indent=2), "```", ""]
    by = collections.defaultdict(list)
    for q in issues:
        by[q["type"]].append(q)
    for kind, qs in sorted(by.items()):
        pages = sorted({q["page"] for q in qs})
        md += [f"## {kind} ({len(qs)})", "", f"Páginas: {', '.join(map(str, pages))}", ""]
        if kind == "codigo_preservado":
            continue
        for q in qs[:200]:
            extra = " | ".join(f"{k}: {v}" for k, v in q.items() if k not in ("type", "page"))
            md.append(f"- p. {q['page']}: {extra}")
        if len(qs) > 200:
            md.append(f"- ... mais {len(qs) - 200} em report.json")
        md.append("")
    return "\n".join(md)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    run(a.input, JobConfig.model_validate_json(a.config.read_text()), a.model, a.out)
