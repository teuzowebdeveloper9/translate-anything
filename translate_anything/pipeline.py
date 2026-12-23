"""Pipeline: many files, one engine, one cache. The same code runs on Kaggle and locally.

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
    """FP16 vs INT8 on the same sentences: speed and agreement."""
    res, outs = {}, {}
    for ct in ("float16", "int8_float16"):
        db = work / f"bench_{ct}.sqlite"
        db.unlink(missing_ok=True)
        ck = Checkpoint(db)
        e = Engine(model_dir, cfg, ck, ct)
        e._run(sample[:8])  # warm-up
        t = time.time()
        got = e._run(sample)
        dt = time.time() - t
        outs[ct] = [detok(r.hypotheses[0])[0] for r in got]
        res[ct] = {"seconds": round(dt, 2), "sentences_per_s": round(len(sample) / dt, 1),
                   "mean_score": round(sum(r.scores[0] for r in got) / len(got), 4)}
        ck.close()
        db.unlink()
        del e
    res["identical"] = f"{sum(a == b for a, b in zip(*outs.values()))}/{len(sample)}"
    return res


def run(cfg: JobConfig, inputs: Path, model_dir: Path, out: Path, device: str = "auto") -> dict:
    t0 = time.time()
    out.mkdir(parents=True, exist_ok=True)
    ckpt = Checkpoint(out / "checkpoint.sqlite")
    say(f"{len(cfg.files)} file(s) | initial cache: {ckpt.count()} sentences")

    # 1. extraction -------------------------------------------------------------------
    results: list[dict] = []
    handlers = []
    for i, f in enumerate(cfg.files):
        entry = {"file": f.stored, "status": "ok", "issues": []}
        results.append(entry)
        try:
            h = open_handler(inputs / f.stored, cfg, f.ext, f.pages)
            paras = h.extract()
        except Exception as e:  # noqa: BLE001 - one bad file must not sink the batch
            entry.update(status="error", error=f"{type(e).__name__}: {e}"[:300])
            say(f"ERROR reading {f.stored}{f.ext}: {entry['error']}")
            continue
        entry.update(format=h.label, unit=h.unit, segments=len(paras), words=sum(len(p.text.split()) for p in paras))
        handlers.append((i, f, h, entry))
        say(f"read {f.stored}{f.ext} ({h.label}): {len(paras)} segments, {entry['words']} words")

    # 2. translation: all files together, for full batches and consistent terminology -------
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
    say(f"engine: {engine.device} x{engine.replicas} {engine.compute_type}")
    tr = DocumentTranslator(engine, glossary, collect_acronyms(jobs))
    tt = time.time()
    try:
        done = tr.translate(jobs)
    except TimeBudgetExceeded:
        ckpt.close()
        say("time budget reached: checkpoint saved")
        (out / "report.json").write_text(json.dumps({"status": "incomplete"}))
        return {"status": "incomplete"}
    t_translate = time.time() - tt
    per_file: dict[int, dict] = collections.defaultdict(dict)
    for key, runs in done.items():
        i, pid = owner[key]
        per_file[i][pid] = runs

    # 3. rebuild and validation ---------------------------------------------------------
    for i, f, h, entry in handlers:
        t = time.time()
        target = out / f"{f.stored}.out{f.ext}"
        try:
            h.rebuild(per_file[i], target)
            h.validate(target)
            say(f"done {f.stored}{f.ext} in {time.time() - t:.1f}s")
        except Exception as e:  # noqa: BLE001
            target.unlink(missing_ok=True)
            entry.update(status="error", error=f"{type(e).__name__}: {e}"[:300])
            say(f"ERROR rebuilding {f.stored}{f.ext}: {entry['error']}")
            traceback.print_exc()
        entry["issues"] = h.issues + [
            {k: v for k, v in q.items() if k != "id"} for q in tr.issues if owner.get(q.get("id", ""), (None,))[0] == i]
    ckpt.close()

    tokens = engine.stats["source_tokens"]
    summary = {
        "status": "complete", "pair": f"{cfg.source}->{cfg.target}", "model": cfg.pair.hf_model,
        "time_s": {"total": round(time.time() - t0, 1), "translation": round(t_translate, 1)},
        "tokens_per_s": round(tokens / max(0.1, engine.stats["gpu_seconds"])) if tokens else None,
        "memory": {"peak_ram_mb": rss_mb(), "peak_vram_mb": engine.peak_vram},
        "engine": {"device": engine.device, "gpus": engine.replicas, "compute_type": engine.compute_type, "final_batch": engine.batch, **engine.stats},
        "benchmark_int8": bench, "files": results,
    }
    (out / "report.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    say("summary:", json.dumps({k: v for k, v in summary.items() if k not in ("files", "benchmark_int8")}, ensure_ascii=False))
    return summary


def render_report(name: str, s: dict, entry: dict) -> str:
    """Human-readable report for one file."""
    head = {k: s[k] for k in ("par", "model", "time_s", "engine", "benchmark_int8") if s.get(k)}
    md = [f"# Translation report: {name}", "", f"Status: **{entry['status']}**" + (f" ({entry['error']})" if entry.get("error") else ""), "",
          "```json", json.dumps(head, ensure_ascii=False, indent=2), "```", ""]
    by = collections.defaultdict(list)
    for q in entry["issues"]:
        by[q["type"]].append(q)
    if not by:
        md.append("No issues.")
    for kind, qs in sorted(by.items()):
        places = sorted({q["page"] for q in qs})
        md += [f"## {kind} ({len(qs)})", "", f"{entry.get('unit', 'section').capitalize()}: {', '.join(map(str, places))}", ""]
        if kind == "code_kept":
            continue
        for q in qs[:200]:
            md.append(f"- {q['page']}: " + " | ".join(f"{k}: {v}" for k, v in q.items() if k not in ("type", "page")))
        if len(qs) > 200:
            md.append(f"- ... and {len(qs) - 200} more")
        md.append("")
    return "\n".join(md) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for a in ("--config", "--input", "--model", "--out"):
        ap.add_argument(a, type=Path, required=True)
    a = ap.parse_args()
    run(JobConfig.model_validate_json(a.config.read_text()), a.input, a.model, a.out)
