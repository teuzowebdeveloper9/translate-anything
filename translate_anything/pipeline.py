"""Pipeline: vários arquivos, um motor, um cache. É o mesmo código no Kaggle e na máquina local.

    python -m translate_anything.pipeline --config job.json --input DIR --model DIR --out DIR
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import resource
import time
import traceback
from pathlib import Path

from translate_anything.config import JobConfig
from translate_anything.core.checkpoint import Checkpoint
from translate_anything.core.segmenter import Glossary, build_units
from translate_anything.core.translator import LOG, DocumentTranslator, Engine, TimeBudgetExceeded, collect_acronyms, detok
from translate_anything.formats import open_handler


def say(*a) -> None:
    print(LOG, *a, flush=True)


def rss_mb() -> int:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024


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
    res["identicas"] = f"{sum(a == b for a, b in zip(*outs.values()))}/{len(sample)}"
    return res


def run(cfg: JobConfig, inputs: Path, model_dir: Path, out: Path, device: str = "auto") -> dict:
    t0 = time.time()
    out.mkdir(parents=True, exist_ok=True)
    ckpt = Checkpoint(out / "checkpoint.sqlite")
    say(f"{len(cfg.files)} arquivo(s) | cache inicial: {ckpt.count()} sentenças")

    # 1. extração -------------------------------------------------------------------
    results: list[dict] = []
    handlers = []
    for i, f in enumerate(cfg.files):
        entry = {"arquivo": f.stored, "status": "ok", "ocorrencias": []}
        results.append(entry)
        try:
            h = open_handler(inputs / f.stored, cfg, f.ext, f.pages)
            paras = h.extract()
        except Exception as e:  # noqa: BLE001 - um arquivo ruim não derruba o lote
            entry.update(status="erro", erro=f"{type(e).__name__}: {e}"[:300])
            say(f"ERRO ao ler {f.stored}{f.ext}: {entry['erro']}")
            continue
        entry.update(formato=h.label, unidade=h.unit, trechos=len(paras), palavras=sum(len(p.text.split()) for p in paras))
        handlers.append((i, f, h, entry))
        say(f"lido {f.stored}{f.ext} ({h.label}): {len(paras)} trechos, {entry['palavras']} palavras")

    # 2. tradução: todos os arquivos juntos, para lotes cheios e terminologia única -------
    glossary = Glossary(cfg.glossary_path)
    jobs, owner = [], {}
    for i, _, h, _ in handlers:
        for p in h.paragraphs:
            key = f"{i}/{p.id}"
            owner[key] = (i, p.id)
            jobs.append(p.model_copy(update={"id": key}))
    bench = None
    if cfg.benchmark_int8 and jobs:
        probe = Engine(model_dir, cfg, ckpt, device=device)
        if probe.device == "cuda":
            sample = [u.text for p in jobs for u in build_units(p, probe.count, cfg.max_source_tokens, cfg.source) if u.translate and len(u.text) > 40]
            random.Random(0).shuffle(sample)
            bench = benchmark(model_dir, cfg, sample[:400], out)
            say("FP16 x INT8:", json.dumps(bench, ensure_ascii=False))
        del probe
    engine = Engine(model_dir, cfg, ckpt, device=device)
    engine.deadline = t0 + cfg.time_budget_s
    say(f"motor: {engine.device} x{engine.replicas} {engine.compute_type}")
    tr = DocumentTranslator(engine, glossary, collect_acronyms(jobs))
    tt = time.time()
    try:
        done = tr.translate(jobs)
    except TimeBudgetExceeded:
        ckpt.close()
        say("limite de tempo atingido: checkpoint salvo")
        (out / "report.json").write_text(json.dumps({"status": "incomplete"}))
        return {"status": "incomplete"}
    t_translate = time.time() - tt
    per_file: dict[int, dict] = collections.defaultdict(dict)
    for key, runs in done.items():
        i, pid = owner[key]
        per_file[i][pid] = runs

    # 3. reconstrução e validação ---------------------------------------------------------
    for i, f, h, entry in handlers:
        t = time.time()
        target = out / f"{f.stored}.out{f.ext}"
        try:
            h.rebuild(per_file[i], target)
            h.validate(target)
            say(f"pronto {f.stored}{f.ext} em {time.time() - t:.1f}s")
        except Exception as e:  # noqa: BLE001
            target.unlink(missing_ok=True)
            entry.update(status="erro", erro=f"{type(e).__name__}: {e}"[:300])
            say(f"ERRO ao reconstruir {f.stored}{f.ext}: {entry['erro']}")
            traceback.print_exc()
        entry["ocorrencias"] = h.issues + [
            {k: v for k, v in q.items() if k != "id"} for q in tr.issues if owner.get(q.get("id", ""), (None,))[0] == i]
    ckpt.close()

    tokens = engine.stats["source_tokens"]
    summary = {
        "status": "complete", "par": f"{cfg.source}->{cfg.target}", "modelo": cfg.pair.hf_model,
        "tempo_s": {"total": round(time.time() - t0, 1), "traducao": round(t_translate, 1)},
        "tokens_s": round(tokens / max(0.1, engine.stats["gpu_seconds"])) if tokens else None,
        "memoria": {"ram_pico_mb": rss_mb(), "vram_pico_mb": engine.peak_vram},
        "motor": {"dispositivo": engine.device, "gpus": engine.replicas, "compute_type": engine.compute_type, "batch_final": engine.batch, **engine.stats},
        "benchmark_int8": bench, "arquivos": results,
    }
    (out / "report.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    say("resumo:", json.dumps({k: v for k, v in summary.items() if k not in ("arquivos", "benchmark_int8")}, ensure_ascii=False))
    return summary


def render_report(name: str, s: dict, entry: dict) -> str:
    """Relatório legível de um arquivo."""
    head = {k: s[k] for k in ("par", "modelo", "tempo_s", "motor", "benchmark_int8") if s.get(k)}
    md = [f"# Relatório da tradução: {name}", "", f"Status: **{entry['status']}**" + (f" ({entry['erro']})" if entry.get("erro") else ""), "",
          "```json", json.dumps(head, ensure_ascii=False, indent=2), "```", ""]
    by = collections.defaultdict(list)
    for q in entry["ocorrencias"]:
        by[q["type"]].append(q)
    if not by:
        md.append("Nenhuma ocorrência.")
    for kind, qs in sorted(by.items()):
        places = sorted({q["page"] for q in qs})
        md += [f"## {kind} ({len(qs)})", "", f"{entry.get('unidade', 'seção').capitalize()}: {', '.join(map(str, places))}", ""]
        if kind == "codigo_preservado":
            continue
        for q in qs[:200]:
            md.append(f"- {q['page']}: " + " | ".join(f"{k}: {v}" for k, v in q.items() if k not in ("type", "page")))
        if len(qs) > 200:
            md.append(f"- ... mais {len(qs) - 200} no relatório JSON")
        md.append("")
    return "\n".join(md) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for a in ("--config", "--input", "--model", "--out"):
        ap.add_argument(a, type=Path, required=True)
    a = ap.parse_args()
    run(JobConfig.model_validate_json(a.config.read_text()), a.input, a.model, a.out)
