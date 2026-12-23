"""Tradução em lote com CTranslate2, verificação, nova tentativa e projeção de estilos."""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
import time
from collections import Counter
from pathlib import Path

import ctranslate2
import numpy as np
import sentencepiece as spm

from translate_anything.config import JobConfig
from translate_anything.core.checkpoint import Checkpoint
from translate_anything.core.segmenter import NUMBER, PLACEHOLDER, Glossary, Prepared, Unit, build_units, prepare
from translate_anything.schemas import Paragraph, Run

LOG = "[ta]"


def gpu_stats() -> list[dict]:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10).stdout
        return [dict(zip(("util", "used", "total"), map(int, ln.split(",")))) for ln in out.strip().splitlines()]
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return []


def digits(text: str) -> Counter:
    """Números comparáveis entre locales: 1,000.5 == 1.000,5."""
    return Counter(re.sub(r"[.,]", "", m) for m in NUMBER.findall(PLACEHOLDER.sub(" ", text)))


class TimeBudgetExceeded(RuntimeError):
    pass


class Engine:
    """Modelo + cache. Não conhece PDF."""

    def __init__(self, model_dir: Path, cfg: JobConfig, ckpt: Checkpoint, compute_type: str | None = None,
                 device: str = "auto") -> None:
        self.cfg, self.ckpt = cfg, ckpt
        self.src = spm.SentencePieceProcessor(str(model_dir / "source.spm"))
        self.vocab = set(json.loads((model_dir / "shared_vocabulary.json").read_text()))
        n = 0 if device == "cpu" else ctranslate2.get_cuda_device_count()
        self.device = "cuda" if n else "cpu"
        self.compute_type = (compute_type or cfg.compute_type) if n else "int8"
        self.replicas = max(1, n)
        self.model = ctranslate2.Translator(str(model_dir), device=self.device, compute_type=self.compute_type,
                                            device_index=list(range(n)) if n else 0)
        self.batch = cfg.batch_size
        self.prefix = [cfg.pair.target_prefix] if cfg.pair.target_prefix else []
        self.namespace = f"{cfg.pair.hf_model}@{cfg.pair.revision}|{cfg.pair.target_prefix}|b{cfg.beam_size}|{self.compute_type}"
        self.stats = Counter()
        self.deadline: float | None = None
        self.peak_vram = 0
        self._known: dict[str, bool] = {}

    def count(self, text: str) -> int:
        return len(self.src.encode(text))

    def known_word(self, w: str) -> bool:
        if w not in self._known:
            self._known[w] = all(p in self.vocab for p in self.src.encode(w, out_type=str))
        return self._known[w]

    def key(self, text: str) -> str:
        return hashlib.sha256(f"{self.namespace}|{text}".encode()).hexdigest()

    def _run(self, texts: list[str]):
        toks = [self.prefix + self.src.encode(t, out_type=str) + ["</s>"] for t in texts]
        while True:
            try:
                return self.model.translate_batch(
                    toks, beam_size=self.cfg.beam_size, max_batch_size=self.batch, max_input_length=0,
                    max_decoding_length=2 * max(map(len, toks)) + 20, return_attention=True, return_scores=True,
                    disable_unk=True, repetition_penalty=1.05)
            except RuntimeError as e:
                if "memory" not in str(e).lower() or self.batch <= 1:
                    raise
                self.batch = max(1, self.batch // 2)
                self.stats["oom_retries"] += 1
                print(f"{LOG} VRAM insuficiente: batch reduzido para {self.batch}", flush=True)

    def translate(self, texts: list[str], label: str = "") -> dict[str, tuple]:
        """Traduz textos únicos ainda fora do cache; grava checkpoint a cada bloco."""
        result, todo = {}, []
        for t in dict.fromkeys(texts):
            hit = self.ckpt.get(self.key(t))
            if hit:
                result[t] = hit
            else:
                todo.append(t)
        self.stats["cache_hits"] += len(texts) - len(todo)
        todo.sort(key=len, reverse=True)  # os maiores primeiro: falta de memória aparece logo
        done, t0, last = 0, time.time(), 0.0
        while done < len(todo):
            if self.deadline and time.time() > self.deadline:
                raise TimeBudgetExceeded
            chunk = todo[done:done + self.batch * 8 * self.replicas]
            rows = []
            for t, r in zip(chunk, self._run(chunk)):
                item = (r.hypotheses[0], r.scores[0], np.asarray(r.attention[0], np.float32))
                result[t] = item
                rows.append((self.key(t), t, *item))
            self.ckpt.put_many(rows)
            done += len(chunk)
            self.stats["translated"] += len(chunk)
            self.stats["source_tokens"] += sum(self.count(t) for t in chunk)
            gpus = gpu_stats() if self.device == "cuda" else []
            if gpus:
                self.peak_vram = max(self.peak_vram, *(g["used"] for g in gpus))
                if max(g["used"] / g["total"] for g in gpus) < 0.5 and self.batch < 256:
                    self.batch *= 2  # batch dinâmico: cresce enquanto sobra VRAM
            if time.time() - last > 5 or done == len(todo):
                last = time.time()
                rate = done / max(1e-6, last - t0)
                g = " ".join(f"GPU{i} {x['util']}% {x['used']}MB" for i, x in enumerate(gpus))
                print(f"{LOG} {label} {done}/{len(todo)} sentenças | {rate:.0f}/s | restam {(len(todo) - done) / rate:.0f}s | batch {self.batch} | {g}", flush=True)
        self.stats["gpu_seconds"] += time.time() - t0 if todo else 0
        return result


def detok(tokens: list[str]) -> tuple[str, list[tuple[int, int]]]:
    """Texto final + intervalo de caracteres de cada token."""
    text, spans = "", []
    for t in tokens:
        s = t.replace("▁", " ")
        if not text:
            s = s.lstrip()
        spans.append((len(text), len(text) + len(s)))
        text += s
    return text, spans


# palavras de ligação que o alinhamento costuma arrastar para dentro de um link ou negrito
GLUE = {"pt": {"e", "ou", "de", "da", "do", "das", "dos", "em", "no", "na", "nos", "nas", "com", "para", "por", "que", "ao", "à", "a"},
        "es": {"y", "o", "de", "del", "en", "con", "para", "por", "que", "a", "al"}, "fr": {"et", "ou", "de", "du", "des", "en", "dans", "avec", "pour", "par", "que", "à"},
        "it": {"e", "o", "di", "del", "della", "in", "con", "per", "che", "a"}, "de": {"und", "oder", "von", "in", "mit", "für", "zu"},
        "en": {"and", "or", "of", "in", "with", "for", "to", "that", "by"}}
GLUE_SOURCE = set().union(*GLUE.values()) | {"from", "at", "on"}
REF = re.compile(r"^(Chapter|Table|Figure|Example|Part|Appendix|Section|Equation|Step)s?[\s\xa0]+([\dA-Z][\w.-]*)$")


class DocumentTranslator:
    def __init__(self, engine: Engine, glossary: Glossary, acronyms: set[str]) -> None:
        self.e, self.g, self.acronyms = engine, glossary, acronyms
        self.issues: list[dict] = []

    # ------------------------------------------------------------- verificação
    def _problems(self, u: Unit, prep: Prepared, target: str) -> list[str]:
        out = []
        want = Counter(range(1, len(prep.slots) + 1))
        if Counter(int(n) for n in PLACEHOLDER.findall(target)) != want:
            out.append("protected")
        if digits(prep.source) != digits(target):
            out.append("numbers")
        a, b = len(prep.source), len(target)
        if not target.strip() or (a > 25 and not 0.45 < b / a < 2.4):
            out.append("length")
        words = target.lower().split()
        grams = Counter(tuple(words[i:i + 4]) for i in range(len(words) - 3))
        if grams and grams.most_common(1)[0][1] >= 3:
            out.append("repetition")
        if self.g.missing(prep.source, target):
            out.append("glossary")
        return out

    # ------------------------------------------------------------------ fluxo
    def translate(self, paragraphs: list[Paragraph]) -> dict[str, list[Run]]:
        """Devolve os runs traduzidos por id de parágrafo."""
        plan = {p.id: (p, build_units(p, self.e.count, self.e.cfg.max_source_tokens, self.e.cfg.source))
                for p in paragraphs}
        jobs = [(p, u) for p, us in plan.values() for u in us if u.translate]
        best: dict[int, tuple] = {}

        def attempt(items, label, **kw):
            preps = [(p, u, prepare(u, p.runs, self.e.known_word, self.acronyms, **kw)) for p, u in items]
            res = self.e.translate([x[2].source for x in preps], label)
            retry = []
            for p, u, prep in preps:
                tokens, score, att = res[prep.source]
                probs = self._problems(u, prep, detok(tokens)[0])
                rank = (sum(x != "glossary" for x in probs), len(probs))
                if id(u) not in best or rank < best[id(u)][0]:
                    best[id(u)] = (rank, probs, prep, tokens, att)
                if probs:
                    retry.append((p, u))
            return retry

        bad = attempt(jobs, "tradução")
        self.e.stats["retried"] += len(bad)
        if bad:
            bad = attempt(bad, "glossário", glossary=self.g)
        if bad:
            attempt(bad, "reforço", glossary=self.g, protect_numbers=True)

        self.phrases = self._translate_phrases(plan, best)
        out = {}
        for p, units in plan.values():
            runs: list[Run] = []
            for u in units:
                if not u.translate:
                    runs += self._literal(u, p.runs)
                    continue
                rank, probs, prep, tokens, att = best[id(u)]
                if "protected" in probs or "repetition" in probs:
                    # integridade acima de fluência: mantém o original e registra
                    self.issues.append({"id": p.id, "type": "mantido_no_original", "page": p.page, "motivo": probs, "texto": u.text})
                    runs += self._literal(u, p.runs)
                    continue
                if rank[0]:
                    self.issues.append({"id": p.id, "type": "revisar_traducao", "page": p.page, "motivo": probs,
                                        "texto": u.text, "traducao": detok(tokens)[0]})
                runs += self._project(u, p, prep, tokens, att)
            out[p.id] = _compact(runs)
            for r in out[p.id]:
                if not r.atom and not r.style.mono:
                    r.text = self.g.normalize(r.text)
            self.g.typography(out[p.id], p.text)
        return out

    @staticmethod
    def _styled_spans(p: Paragraph, prep: Prepared) -> tuple[int | None, list[tuple[int, int, int]]]:
        """Run que serve de base para a sentença e trechos com estilo diferente dele."""
        weight = Counter()
        for a, b, r in prep.spans:
            st = p.runs[r].style
            if not p.runs[r].atom:
                weight[r] += (b - a) * (0.2 if st.link or st.mono else 0.35 if st.bold or st.italic else 1)
        keys = {r: p.runs[r].style.key() for r in weight}
        by_style = Counter()
        for r, w in weight.items():
            by_style[keys[r]] += w
        if not by_style:
            return None, []
        top = by_style.most_common(1)[0][0]
        base = next(r for r in keys if keys[r] == top)
        spans = []
        for a, b, r in sorted(prep.spans):
            text = prep.source[a:b].strip()
            if r in keys and keys[r] != top and re.search(r"\w", text) and not re.fullmatch(r"(XQ\d+[\s,.]*)+", text):
                spans.append((a, b, r))  # placeholders carregam o próprio estilo
        return base, spans

    def _translate_phrases(self, plan, best) -> dict[str, str]:
        """Traduz cada trecho enfatizado isoladamente: se aparecer igual na frase, a posição é exata."""
        want = []
        for p, units in plan.values():
            for u in units:
                if u.translate:
                    prep = best[id(u)][2]
                    want += [prep.source[a:b].strip() for a, b, _ in self._styled_spans(p, prep)[1]]
        want = [w for w in dict.fromkeys(want) if len(w.split()) <= 12]
        if not want:
            return {}
        return {w: detok(r[0])[0].rstrip(".") for w, r in self.e.translate(want, "ênfases").items()}

    @staticmethod
    def _literal(u: Unit, runs: list[Run]) -> list[Run]:
        return [Run(text=c, style=runs[r].style, atom=runs[r].atom) for c, r in zip(u.text, u.styles)]

    # ------------------------------------------------- projeção de estilos
    def _project(self, u: Unit, p: Paragraph, prep: Prepared, tokens: list[str], att: np.ndarray) -> list[Run]:
        target, spans = detok(tokens)
        base, styled = self._styled_spans(p, prep)
        if base is None:
            base = u.styles[0]
        owner = [base] * len(target)

        pieces = self.e.src.encode(prep.source, return_type="proto").pieces
        char_at = [i for i, c in enumerate(prep.source) for _ in c.encode()] + [len(prep.source)]
        src_pos = [(char_at[q.begin], char_at[q.end]) for q in pieces]  # o SentencePiece conta em bytes
        k = len(self.e.prefix)
        core = att[:len(tokens), k:k + len(src_pos)]  # sem prefixo de idioma e sem </s>
        taken = [False] * len(target)
        # palavras do alvo e os tokens que as formam
        words = [(m.start(), m.end()) for m in re.finditer(r"[^\s]+", target)]

        for a, b, r in styled:
            text = prep.source[a:b].strip()
            rel = a / max(1, len(prep.source))
            hit = self._literal_hit(text, target, taken, rel)
            if not hit and (alone := self.phrases.get(text)):
                hit = self._literal_hit(alone, target, taken, rel)
            if not hit and core.size:
                hit = self._attention_hit(a, b, src_pos, core, spans, words, taken, text)
            hit = self._trim(hit, text, target)
            if not hit and p.runs[r].style.link:
                # perder um link é perder conteúdo: vai para a posição proporcional
                at = [w for w in words if not any(taken[w[0]:w[1]])]
                if at:
                    n, i = len(text.split()), round(a / max(1, len(prep.source)) * len(at))
                    i = min(i, len(at) - 1)
                    hit = self._trim((at[i][0], at[min(len(at) - 1, i + n - 1)][1]), text, target)
            if not hit:
                self.e.stats["style_lost"] += 1
                self.issues.append({"id": p.id, "type": "enfase_perdida", "page": p.page, "texto": text})
                if p.runs[r].style.link:
                    self.issues.append({"id": p.id, "type": "link_sem_posicao", "page": p.page, "texto": text})
                continue
            for i in range(*hit):
                owner[i], taken[i] = r, True

        if re.search(r"[^\W_][)\]\"”’']?$", prep.source) and re.search(r"[^\W\d_]{2,}\.$", target):
            target, owner = target[:-1], owner[:-1]  # o modelo gosta de pontuar rótulos e nomes
        first = target.split(" ", 1)[0]
        if u.text[:1].islower() and target[:1].isupper() and first[1:].islower():
            target = target[:1].lower() + target[1:]
        out, pos = [], 0
        for m in list(PLACEHOLDER.finditer(target)) + [None]:
            end = m.start() if m else len(target)
            out += [Run(text=(c.upper() if u.upper else c), style=p.runs[o].style) for c, o in zip(target[pos:end], owner[pos:end])]
            if m:
                content, r, own = prep.slots[int(m.group(1)) - 1]
                if own and any(p.runs[o].style.rise for o in own):
                    out += [Run(text=c, style=p.runs[o].style) for c, o in zip(content, own)]
                    pos = m.end()
                    continue
                src = p.runs[r]
                if src.style.rise and out and out[-1].text == " ":
                    out.pop()  # nota volta a encostar na palavra
                style = src.style if (src.atom or src.style.mono or src.style.rise or (src.style.link and content[:1] in "“\"")) else p.runs[owner[m.start()]].style
                out.append(Run(text=content.upper() if u.upper and not src.atom else content, style=style, atom=src.atom))
                pos = m.end()
        return out

    def _trim(self, hit, text: str, target: str):
        """Tira das pontas a pontuação e as palavras de ligação que não estavam no trecho original."""
        if not hit:
            return None
        a, b = hit
        if text[-1:].isalnum():
            while b > a and target[b - 1] in ",.;:!?":
                b -= 1
        links = GLUE.get(self.e.cfg.target, set())
        while text.split()[0].lower() not in GLUE_SOURCE and (m := re.match(r"(\w+)\s+(?=\S)", target[a:b])) and m[1].lower() in links:
            a += m.end()
        while text.split()[-1].lower() not in GLUE_SOURCE and (m := re.search(r"(?<=\S)\s+(\w+)$", target[a:b])) and m[1].lower() in links:
            b = a + m.start()
        return (a, b) if b > a else None

    def _literal_hit(self, text: str, target: str, taken: list[bool], rel: float):
        cands = [text]
        if m := REF.match(text):
            word = self.g.references.get(m[1], m[1])
            cands = [f"{word} {m[2]}", f"{word}\xa0{m[2]}", m[2]]
        for c in cands:
            hits = [m.span() for m in re.finditer(rf"(?<!\w){re.escape(c)}(?!\w)", target, re.I) if not any(taken[m.start():m.end()])]
            if hits:
                return min(hits, key=lambda h: abs(h[0] / max(1, len(target)) - rel))
        return None

    @staticmethod
    def _attention_hit(a, b, src_pos, core, spans, words, taken, text):
        cols = [i for i, (x, y) in enumerate(src_pos) if x < b and y > a and y > x]
        if not cols:
            return None
        norm = core / (core.sum(1, keepdims=True) + 1e-6)
        conf = np.minimum(1.0, core.sum(1) * 3)
        tok = norm[:, cols].sum(1)
        scores = []
        for x, y in words:
            idx = [i for i, (s, e) in enumerate(spans) if s < y and e > x]
            w = conf[idx] + 1e-3
            free = not any(taken[x:y])
            # palavras funcionais têm alinhamento fraco: pesam pouco para os dois lados
            scores.append((float((tok[idx] * w).sum() / w.sum()) - 0.42) * float(w.max()) if free else -9.0)
        limit = max(2, int(len(text.split()) * 1.8) + 2)
        rng = None
        for edge in (0.12, 0.03):  # o trecho começa e termina em palavra bem alinhada; na 2ª passada, menos exigente
            best = edge / 2
            for i in range(len(words)):
                if scores[i] < edge:
                    continue
                acc = 0.0
                for j in range(i, min(len(words), i + limit)):
                    acc += scores[j]
                    if acc > best and scores[j] >= edge:
                        best, rng = acc, (i, j)
            if rng:
                break
        if not rng:
            return None
        # estende até onde a maior parte da atenção ainda cai dentro do trecho (verbos auxiliares, artigos)
        i, j = rng
        share = [float(np.mean([tok[k] for k, (s, e) in enumerate(spans) if s < y and e > x])) for x, y in words]
        while j + 1 < len(words) and j - i + 1 < limit and share[j + 1] > 0.5 and not any(taken[words[j + 1][0]:words[j + 1][1]]):
            j += 1
        rng = (i, j)
        return words[rng[0]][0], words[rng[1]][1]


def _compact(runs: list[Run]) -> list[Run]:
    out: list[Run] = []
    for r in runs:
        if out and out[-1].atom is r.atom is None and out[-1].style == r.style:
            out[-1].text += r.text
        elif out and r.atom is not None and out[-1].atom == r.atom:
            continue
        else:
            out.append(Run(text=r.atom.text if r.atom else r.text, style=r.style, atom=r.atom))
    # pontuação final não faz parte de links/ênfases projetados por palavra
    fixed: list[Run] = []
    for i, r in enumerate(out):
        tail = r"[\s,.;:]+$" if r.text.count("(") >= r.text.count(")") > 0 else r"[\s,.;:)\]”]+$"
        m = re.search(tail, r.text) if (r.style.link and not r.atom and i + 1 < len(out)) else None
        if m and m.start() > 0 and not out[i + 1].style.link:
            fixed.append(r.model_copy(update={"text": r.text[:m.start()]}))
            out[i + 1] = out[i + 1].model_copy(update={"text": m.group(0) + out[i + 1].text}) if not out[i + 1].atom else out[i + 1]
            if out[i + 1].atom:
                fixed.append(Run(text=m.group(0), style=r.style.model_copy(update={"link": None, "underline": False})))
        else:
            fixed.append(r)
    return fixed


def collect_acronyms(paragraphs: list[Paragraph]) -> set[str]:
    c = Counter()
    for p in paragraphs:
        t = p.text
        if any(ch.islower() for ch in t):
            c.update(re.findall(r"\b[A-Z]{2,6}\b", t))
    return {w for w, n in c.items() if n >= 2} - {"A", "I"}
