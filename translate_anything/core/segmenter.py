"""Parágrafo -> unidades de tradução com proteção de conteúdo e mapa de estilos."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import pysbd

from translate_anything.schemas import Paragraph, Run

PLACEHOLDER = re.compile(r"XQ(\d+)")
PROTECT = re.compile(
    r"""%\{[^{}]*\} | \{\{[^{}]*\}\} | \$\{[^{}]*\} | \{[\w.:!]*\}   # {{x}} ${x} {x}
      | %\(\w+\)[sdif] | %\d+\$[sdif@] | %[sdif@](?!\w)  # printf
      | https?://[^\s,;)\]]+[^\s,;.)\]]      # URLs
      | www\.[^\s,;)]+[^\s,;.)]
      | \b[\w.+-]+@[\w-]+\.[\w.-]*\w        # e-mails
      | \b(?:\w+[/.])+\w*\.(?:com|org|io|ai|gov|edu|net|in|py|json|yaml|txt|md)\b(?:/\w+)*
      | </?[A-Za-z_][\w-]*>                 # <BOS>
      | \b\w+(?:\.\w+)*\(\)                 # func()
      | \b[A-Za-z]\w*_\w+                   # snake_case
      | \b\w+=[\w.]+                        # temperature=0.7
    """, re.X)
NUMBER = re.compile(r"\d+(?:[.,]\d+)*")


@dataclass
class Unit:
    """Uma sentença (ou trecho) pronta para o modelo."""

    text: str  # texto original, sem placeholders
    styles: list[int]  # índice do run de origem, por caractere
    lead: str = ""  # espaços que antecedem a unidade
    lead_run: int = 0
    translate: bool = True
    upper: bool = False
    result: list[Run] = field(default_factory=list)


@dataclass
class Prepared:
    source: str
    slots: list[tuple[str, int, list[int] | None]]  # conteúdo final, run de origem e, se misto, run por caractere
    spans: list[tuple[int, int, int]]  # (início, fim, run) no texto preparado


@lru_cache(maxsize=4)
def _segmenter(lang: str) -> pysbd.Segmenter:
    # o PySBD não tem português; as regras do espanhol (abreviações, pontuação) são as mais próximas
    return pysbd.Segmenter(language={"pt": "es"}.get(lang, lang), clean=False)


def sentences(text: str, lang: str = "en") -> list[tuple[int, int]]:
    """Intervalos [início, fim) cobrindo 100% do texto não vazio."""
    out, pos = [], 0
    for seg in _segmenter(lang).segment(text):
        core = seg.strip()
        i = text.find(core, pos)
        if not core or i < 0 or text[pos:i].strip():
            continue
        out.append((i, i + len(core)))
        pos = i + len(core)
    if not out or text[pos:].strip():  # o segmentador perdeu algo: não arrisca
        start = len(text) - len(text.lstrip())
        return [(start, len(text.rstrip()))]
    # não separa fragmentos minúsculos ("1.", "e.g.")
    merged = [out[0]]
    for a, b in out[1:]:
        pa, pb = merged[-1]
        if pb - pa < 4 or b - a < 3 or text[a:a + 1].islower():
            merged[-1] = (pa, b)
        else:
            merged.append((a, b))
    return merged


def split_long(text: str, a: int, b: int, count, limit: int) -> list[tuple[int, int]]:
    """Quebra trechos acima do limite de tokens em pontuação e, em último caso, em espaço."""
    if count(text[a:b]) <= limit or b - a < 40:
        return [(a, b)]
    mid = (a + b) // 2
    for pat in (r"[;:]\s", r",\s", r"\s"):
        cuts = [m.end() for m in re.finditer(pat, text[a:b]) if 10 < m.end() < b - a - 10]
        if cuts:
            c = a + min(cuts, key=lambda c: abs(a + c - mid))
            left_end = a + len(text[a:c].rstrip())
            return split_long(text, a, left_end, count, limit) + split_long(text, c, b, count, limit)
    return [(a, b)]


def _is_note(r: Run) -> bool:
    return r.style.rise > 0 and not r.atom and bool(re.fullmatch(r"[\s\d,*†‡]+", r.text))


def build_units(p: Paragraph, count, limit: int, lang: str = "en") -> list[Unit]:
    text, owner = p.text, []
    for i, r in enumerate(p.runs):
        owner += [i] * len(r.text)
    link_chars = sum(len(r.text) for r in p.runs if r.style.link)
    if link_chars > 0.45 * len(text) and len(p.runs) > 1:
        # índice e sumários: cada entrada é um termo independente
        ranges, pos = [], 0
        for r in p.runs:
            m = re.search(r"\w.*\w|\w", r.text, re.S)
            if m:
                ranges.append((pos + m.start(), pos + m.end()))
            pos += len(r.text)
    else:
        # chamadas de nota (sobrescritos) não podem grudar no ponto final nem confundir o segmentador
        clean = "".join(" " if _is_note(p.runs[o]) else c for c, o in zip(text, owner))
        ranges = [s for a, b in sentences(clean, lang) for s in split_long(text, a, b, count, limit)]
    units, pos = [], 0
    for a, b in ranges + [(len(text), len(text))]:
        if a > pos:  # tudo que fica entre unidades é preservado literalmente
            units.append(Unit(text[pos:a], owner[pos:a], translate=False))
        if b > a:
            t = text[a:b]
            letters = [c for c in t if c.isalpha()]
            has_words = any(len(w) > 1 for w in re.findall(r"[A-Za-z]+", t))
            atoms_only = all(p.runs[o].atom or p.runs[o].style.mono or not c.isalpha() for c, o in zip(t, owner[a:b]))
            units.append(Unit(t, owner[a:b], translate=has_words and not atoms_only,
                              upper=len(letters) > 6 and all(c.isupper() for c in letters)))
        pos = b
    return units


class Glossary:
    def __init__(self, path: Path) -> None:
        data = json.loads(path.read_text()) if path.exists() else {}
        self.references: dict[str, str] = data.get("_references", {})
        self.spelling = [(re.compile(rf"\b{k}", re.I), v) for k, v in data.get("_normalize", {}).items()]
        raw = {k: v for k, v in data.items() if not k.startswith("_")}
        self.terms = sorted(raw.items(), key=lambda kv: -len(kv[0]))
        self.rx = [(re.compile(rf"(?<![\w-]){re.escape(k)}(s?)(?![\w-])", re.I), v) for k, v in self.terms]

    def normalize(self, text: str) -> str:
        """Grafias de Portugal que escapam do modelo -> português do Brasil."""
        for rx, v in self.spelling:
            text = rx.sub(lambda m: m.expand(v)[:1].upper() + m.expand(v)[1:] if m.group(0)[0].isupper() else m.expand(v), text)
        return text

    @staticmethod
    def typography(runs: list[Run], source: str) -> None:
        """Aspas curvas e travessões só quando o original os usa."""
        curly, dash = "“" in source or "”" in source, "—" in source
        prev = " "
        for r in runs:
            if r.atom or r.style.mono:
                prev = "x"
                continue
            out = ""
            for c in r.text:
                if c == '"' and curly:
                    c = "“" if prev.isspace() or prev in "([—-" else "”"
                out += c
                prev = c
            if dash and r is runs[0] and source.lstrip().startswith("—"):
                out = re.sub(r"^(\s*)- ?", r"\1—", out)  # travessão de atribuição ou de diálogo
            r.text = re.sub(r"(?<=[^\s\d]) - (?=\S)", " — ", out) if dash else out

    def find(self, text: str) -> list[tuple[int, int, str, dict]]:
        """Ocorrências sem sobreposição, com o termo mais longo vencendo."""
        used, out = [False] * len(text), []
        for rx, v in self.rx:
            if v.get("only_short") and len(text.split()) > 3:
                continue
            for m in rx.finditer(text):
                if any(used[m.start():m.end()]):
                    continue
                used[m.start():m.end()] = [True] * (m.end() - m.start())
                out.append((m.start(), m.end(), v.get("plural", v["use"]) if m.group(1) else v["use"], v))
        return sorted(out, key=lambda o: o[0])

    def missing(self, source: str, target: str) -> bool:
        low = target.lower()
        return any(not any(a in low for a in v["accept"]) for *_, v in self.find(source))


def prepare(u: Unit, runs: list[Run], known_word, acronyms: set[str], *, glossary: Glossary | None = None,
            protect_numbers: bool = False) -> Prepared:
    """Substitui o que não pode ser alterado por XQn, que o modelo copia intacto."""
    text = u.text
    marks: list[tuple[int, int, str, int]] = []
    used = [False] * len(text)

    def add(a: int, b: int, content: str, run: int) -> None:
        if a < b and not any(used[a:b]):
            used[a:b] = [True] * (b - a)
            marks.append((a, b, content, run))

    for m in re.finditer(r"\w+", text):  # W_AB, i^th: base e índice formam um símbolo só
        own = u.styles[m.start():m.end()]
        if len(set(own)) > 1 and len(own) <= 12 and any(runs[o].style.rise and not _is_note(runs[o]) for o in own) \
                and not any(runs[o].atom or _is_note(runs[o]) for o in own):
            add(m.start(), m.end(), m.group(0), own[0])
    i = 0
    while i < len(text):  # fórmulas e código inline
        r = u.styles[i]
        j = i
        while j < len(text) and u.styles[j] == r:
            j += 1
        cited = runs[r].style.link and re.match(r"\s*[“\"]", text[i:j])  # título de artigo citado fica no original
        if text[i:j].strip() and (cited or runs[r].atom or runs[r].style.mono or _is_note(runs[r])):
            seg = text[i:j]
            a = i + len(seg) - len(seg.lstrip())
            add(a, i + len(seg.rstrip()), seg.strip(), r)
        i = j
    for m in PROTECT.finditer(text):
        add(m.start(), m.end(), m.group(0), u.styles[m.start()])
    for m in re.finditer(r"\S+", text):  # caracteres fora do vocabulário virariam <unk>
        if not any(used[m.start():m.end()]) and not all(known_word(w) for w in re.split("[—–]", m.group(0)) if w):
            add(m.start(), m.end(), m.group(0), u.styles[m.start()])
    if glossary:
        for a, b, repl, _ in glossary.find(text):
            if text[a:b].istitle() or (text[a].isupper() and a == 0):
                repl = repl[0].upper() + repl[1:]
            add(a, b, repl, u.styles[a])
    if protect_numbers:
        for m in NUMBER.finditer(text):
            add(m.start(), m.end(), m.group(0), u.styles[m.start()])
    marks.sort()

    out, slots, owners, pos = "", [], [], 0
    for a, b, content, run in marks + [(len(text), len(text), "", 0)]:
        for c, o in zip(text[pos:a], u.styles[pos:a]):
            c = " - " if c == "—" else "-" if c == "–" else c  # o modelo não conhece travessão
            out += c
            owners += [o] * len(c)
        if b > a:
            tag = f"XQ{len(slots) + 1}"
            if out and out[-1].isalnum():  # o placeholder precisa ser uma palavra isolada
                tag = " " + tag
            out += tag
            owners += [run] * len(tag)
            own = u.styles[a:b]
            slots.append((content, run, own if len(set(own)) > 1 and content == text[a:b] else None))
        pos = b
    if u.upper:  # CAIXA ALTA degrada o modelo: traduz em minúsculas e reverte no fim
        out = re.sub(r"[A-Z][A-Z’']+", lambda m: m.group(0) if m.group(0) in acronyms or m.group(0) == "XQ" else m.group(0).lower(), out)
        out = out[:1].upper() + out[1:]
    spans, i = [], 0
    while i < len(owners):
        j = i
        while j < len(owners) and owners[j] == owners[i]:
            j += 1
        spans.append((i, j, owners[i]))
        i = j
    return Prepared(out, slots, spans)
