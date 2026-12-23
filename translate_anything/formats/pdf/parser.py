"""PDF -> linhas com estilo. A montagem de parágrafos fica em layout.py."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

import pymupdf

from translate_anything.schemas import Atom, Run, Style

FLAGS = pymupdf.TEXT_PRESERVE_LIGATURES | pymupdf.TEXT_PRESERVE_WHITESPACE
LINK_KEYS = ("kind", "uri", "page", "to", "zoom", "file", "nameddest")


@dataclass
class Line:
    bbox: tuple[float, float, float, float]
    baseline: float
    runs: list[Run]
    size: float
    kind: str = "text"
    right: float = 0.0
    bottom: float = 0.0
    in_table: bool = False
    cell: tuple | None = None
    xs: list[list[float]] = field(default_factory=list)  # x inicial de cada caractere, por run
    leads: bool = False  # marcador que introduz um item
    starts: bool = False  # precedida por marcador desenhado (vetor)
    indent: float = 0.0  # x do marcador que antecede a linha

    @property
    def text(self) -> str:
        return "".join(r.text for r in self.runs)


@dataclass
class RawPage:
    number: int
    width: float
    height: float
    lines: list[Line]
    fills: list[tuple]  # (rect, cor) de retângulos preenchidos "altos"
    images: list[pymupdf.Rect]
    links: list[dict] = field(default_factory=list)


def is_math_font(name: str) -> bool:
    n = name.lower()
    return any(k in n for k in ("mathjax", "type3", "cmmi", "cmsy", "cmex", "stix", "cambriamath", "msam", "msbm"))


def is_mono_font(name: str, flags: int) -> bool:
    n = name.lower()
    return bool(flags & 8) or any(k in n for k in ("mono", "courier", "consol", "menlo"))


def serialize_link(link: dict) -> str:
    d = {}
    for k in LINK_KEYS:
        if (v := link.get(k)) is not None:
            d[k] = [v.x, v.y] if isinstance(v, pymupdf.Point) else v
    return json.dumps(d, sort_keys=True)


def deserialize_link(s: str) -> dict:
    d = json.loads(s)
    if "to" in d and isinstance(d["to"], list):
        d["to"] = pymupdf.Point(d["to"])
    return d


def _overlap(a: pymupdf.Rect, b: pymupdf.Rect) -> float:
    r = a & b
    return 0.0 if r.is_empty else r.width / max(0.1, a.width)


def _find_link(r: pymupdf.Rect, underlined: bool, links: list[tuple[pymupdf.Rect, str, bool]]) -> str | None:
    """Links de várias linhas têm um retângulo único que cobre também o texto vizinho.
    Nesse caso só vale o texto sublinhado, e o menor retângulo vence."""
    mid = (r.tl + r.br) / 2
    hits = [(lr.get_area(), s) for lr, s, has_line in links if lr.contains(mid) and (underlined or not has_line)]
    return min(hits)[1] if hits else None


def _coalesce(lines: list[pymupdf.Rect]) -> list[pymupdf.Rect]:
    """Sublinhados desenhados palavra a palavra viram uma linha só."""
    out: list[pymupdf.Rect] = []
    for r in sorted(lines, key=lambda r: (round(r.y0, 1), r.x0)):
        p = out[-1] if out else None
        if p and abs(p.y0 - r.y0) < 0.3 and abs(p.height - r.height) < 0.5 and r.x0 - p.x1 < 1.0:
            p.x1 = max(p.x1, r.x1)
        else:
            out.append(pymupdf.Rect(r))
    return out


def text_length(page: pymupdf.Page) -> int:
    return len("".join(page.get_text().split()))


def _classify(ln: Line) -> str:
    if ln.kind == "marker":
        return "marker"  # texto rotacionado: não é refluído
    chars = sum(len(r.text.strip()) for r in ln.runs)
    math = sum(len(r.text.strip()) for r in ln.runs if r.atom)
    if math > 0.6 * chars:
        return "formula"
    if all(r.style.mono for r in ln.runs if r.text.strip()):
        return "code"
    return "text" if any(c.isalpha() for c in ln.text) else "marker"


def _splice(big: Line, sub: Line) -> None:
    """Insere os runs de `sub` em `big` na posição horizontal correta."""
    x = sub.bbox[0]
    runs, xs, placed = [], [], False
    for r, cx in zip(big.runs, big.xs):
        if not placed and cx[-1] > x - 0.5:
            k = next(i for i, c in enumerate(cx) if c > x - 0.5)
            if k and not r.atom:
                runs.append(r.model_copy(update={"text": r.text[:k]}))
                xs.append(cx[:k])
            elif k:
                k = 0
            runs += sub.runs
            xs += sub.xs
            placed = True
            r, cx = r.model_copy(update={"text": r.text[k:]}) if k else r, cx[k:]
        runs.append(r)
        xs.append(cx)
    if not placed:
        runs += sub.runs
        xs += sub.xs
    big.runs, big.xs = runs, xs
    big.bbox = (min(big.bbox[0], sub.bbox[0]), min(big.bbox[1], sub.bbox[1]),
                max(big.bbox[2], sub.bbox[2]), max(big.bbox[3], sub.bbox[3]))


def _split_fraction(p: Line, q: Line) -> bool:
    """`p` termina no numerador e `q` começa no denominador da mesma fração inline?"""
    a, b = p.runs[-1].atom, q.runs[0].atom
    tol = 9 if all(r.atom or not r.text.strip() for r in q.runs) else 1.5
    if not a or not b or abs(p.baseline - q.baseline) > tol or p.kind != "text" or q.kind != "text":
        return False
    first = min(r.atom.bbox[0] for r in p.runs[-3:] if r.atom)
    return first - 6 < b.bbox[0] < a.bbox[2] + 3 and q.bbox[2] > p.bbox[2]


def _belongs(p: Line, ln: Line) -> bool:
    """`ln` é continuação horizontal, sobrescrito ou subscrito de `p`?"""
    if p.kind != "text" or ln.kind != "text":
        return False
    gap = max(ln.bbox[0] - p.bbox[2], p.bbox[0] - ln.bbox[2])
    v = min(p.bbox[3], ln.bbox[3]) - max(p.bbox[1], ln.bbox[1])
    small = min(p.bbox[3] - p.bbox[1], ln.bbox[3] - ln.bbox[1])
    if abs(p.baseline - ln.baseline) < 1 and abs(p.size - ln.size) < 1.5:
        return -1.5 <= gap <= 0.6 * p.size
    lo, hi = sorted((p.size, ln.size))
    if lo < 0.85 * hi and v > 0.25 * small:
        return gap <= 0.3 * hi  # inclui o caso em que cai numa lacuna interna
    return -1.0 <= gap <= 0.3 * hi and v > 0.5 * small


def _merge_touching(lines: list[Line]) -> list[Line]:
    """Remonta linhas fragmentadas em torno de código inline, sobrescritos e subscritos."""
    out = list(lines)
    changed = True
    while changed:
        changed = False
        for i, p in enumerate(out):
            for j in range(len(out) - 1, i, -1):
                q = out[j]
                pair = (p, q) if _split_fraction(p, q) else (q, p) if _split_fraction(q, p) else None
                if pair:
                    top, low = pair
                    for r in low.runs:
                        if r.atom:
                            r.atom.baseline = top.baseline
                    top.runs, top.xs = top.runs + low.runs, top.xs + low.xs
                    top.bbox = tuple(pymupdf.Rect(top.bbox) | pymupdf.Rect(low.bbox))
                    out[i] = p = top
                    del out[j]
                    changed = True
                    continue
                if not _belongs(p, q):
                    continue
                big, sub = (p, q) if p.size >= q.size else (q, p)
                shift = big.baseline - sub.baseline
                if abs(shift) >= 1:
                    for r in sub.runs:
                        if not r.atom:
                            r.style.rise = round(r.style.rise + shift, 1)
                _splice(big, sub)
                out[i] = p = big
                del out[j]
                changed = True
    return out


MARKER = re.compile(r"^\s*(?:[•◦▪‣·○●■□➢✓*–—-]|\d{1,3}[.)]?|[a-zA-Z][.)]|\[\d+\])\s+(?=\S)")
FOOTNOTE = re.compile(r"^\s*\d{1,3}\s*$")


def _split_marker(ln: Line) -> list[Line]:
    """Separa "1. ", "•" e números de nota: ficam intactos na página e só o texto é refluído."""
    if ln.kind != "text":
        return [ln]
    m = MARKER.match(ln.text)
    note = len(ln.runs) > 1 and FOOTNOTE.match(ln.runs[0].text) and ln.runs[0].style.size < 0.85 * ln.size
    if not m and not note:
        return [ln]
    if not note and re.match(r"\s*\d+\s", ln.text):  # "3 modelos..." é frase, não marcador
        return [ln]
    text = ln.text
    cx = [x for run in ln.xs for x in run]
    n = len(ln.runs[0].text) if note else m.end()
    while n < len(text) and text[n].isspace():
        n += 1
    if n >= len(text) or len(cx) != len(text):
        return [ln]
    head, tail, hx, tx, left = [], [], [], [], n
    for r, xs in zip(ln.runs, ln.xs):
        k = min(left, len(r.text))
        if k:
            head.append(r.model_copy(update={"text": r.text[:k]}))
            hx.append(xs[:k])
        if k < len(r.text):
            tail.append(r.model_copy(update={"text": r.text[k:]}))
            tx.append(xs[k:])
        left -= k
    solid = len(text[:n].rstrip())
    end = cx[solid] if solid < n else cx[n]
    x0, y0, x1, y1 = ln.bbox
    return [Line((x0, y0, end, y1), ln.baseline, head, ln.size, "marker", xs=hx),
            Line((cx[n], y0, x1, y1), ln.baseline, tail, ln.size, "text", xs=tx)]


def parse_page(page: pymupdf.Page) -> RawPage:
    thin, fills, dots = [], [], []
    for g in page.get_drawings():
        if 1.5 < g["rect"].width < 9 and 1.5 < g["rect"].height < 9:
            dots.append(g["rect"])
        for it in g["items"]:
            color = g.get("fill") or g.get("color")
            if it[0] == "re":
                r = pymupdf.Rect(it[1])
                if r.height <= 2.2 and r.width > 2:
                    thin.append(r)
                elif g.get("fill") and r.height > 6:
                    fills.append((r, tuple(round(c, 4) for c in color)))
            elif it[0] == "l" and abs(it[1].y - it[2].y) < 0.5:
                thin.append(pymupdf.Rect(min(it[1].x, it[2].x), it[1].y - 0.4, max(it[1].x, it[2].x), it[1].y + 0.4))
    thin = _coalesce(thin)
    links = page.get_links()
    link_data = []
    for ln in links:
        lr = pymupdf.Rect(ln["from"])
        link_data.append((lr, serialize_link(ln), any(_overlap(t, lr + (0, 0, 0, 3)) > 0.9 for t in thin)))

    lines: list[Line] = []
    for block in page.get_text("rawdict", flags=FLAGS, sort=False)["blocks"]:
        for ln in block.get("lines", []):
            for sp in ln["spans"]:
                sp["text"] = "".join(c["c"] for c in sp["chars"])
            horizontal = abs(ln["dir"][0] - 1) < 0.01
            runs: list[Run] = []
            xs: list[list[float]] = []
            chars = 0
            base0 = max(ln["spans"], key=lambda q: (not is_math_font(q["font"]), len(q["text"])))["origin"][1]
            for sp in ln["spans"]:
                if not sp["text"]:
                    continue
                r = pymupdf.Rect(sp["bbox"])
                n = len(sp["text"].strip())
                chars += n
                font, flags = sp["font"], sp["flags"]
                math = is_math_font(font)
                base = sp["origin"][1]
                mono = is_mono_font(font, flags)
                bg = None
                for fr, col in fills:
                    # fundo que acompanha só este trecho (código inline)
                    if fr.height < sp["size"] * 2 and fr.width < r.width + 12 and _overlap(r, fr) > 0.9 and fr.y0 <= base <= fr.y1:
                        bg = col
                under = n > 0 and any(base - 0.5 <= t.y0 <= base + sp["size"] * 0.3 and _overlap(r, t) > 0.6 for t in thin)
                style = Style(
                    font=font, size=round(sp["size"], 2), color=sp["color"],
                    bold=bool(flags & 16) or "bold" in font.lower(),
                    italic=bool(flags & 2) or "ital" in font.lower() or "obli" in font.lower(),
                    mono=mono, serif="sans" not in font.lower() and (bool(flags & 4) or "serif" in font.lower()),
                    underline=under,
                    background=bg, rise=0.0 if math or abs(base0 - base) < 1 else round(base0 - base, 1),
                    link=_find_link(r, under, link_data) if n else None,
                )
                atom = Atom(page=page.number, bbox=tuple(r), baseline=base0, text=sp["text"]) if math else None
                runs.append(Run(text=sp["text"], style=style, atom=atom))
                xs.append([c["bbox"][0] for c in sp["chars"]])
            if not chars:
                continue
            main = max(ln["spans"], key=lambda s: len(s["text"]))
            lines.append(Line(bbox=tuple(ln["bbox"]), baseline=base0, runs=runs, xs=xs,
                              size=round(main["size"], 2), kind="text" if horizontal else "marker"))
    lines = _merge_touching(lines)
    for ln in lines:
        ln.kind = _classify(ln)
    lines = [part for ln in lines for part in _split_marker(ln)]
    for ln in lines:
        x0, y0, _, y1 = ln.bbox
        ln.starts = ln.kind == "text" and any(2 < x0 - r.x1 < 22 and y0 < (r.y0 + r.y1) / 2 < y1 for r in dots)
    images = [pymupdf.Rect(i["bbox"]) for i in page.get_image_info()]
    return RawPage(page.number, page.rect.width, page.rect.height, lines, fills, images, links)
