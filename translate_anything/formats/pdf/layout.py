"""Reconstrução de parágrafos a partir de linhas soltas.

Muitos PDFs (calibre, Chrome) entregam um bloco por linha. Espaçamento não basta
para achar o fim do parágrafo: o índice remissivo, por exemplo, usa a mesma
entrelinha do texto corrido. O sinal decisivo é "a próxima palavra caberia na
linha anterior?": se cabia e não foi colocada, houve quebra de parágrafo.
"""
from __future__ import annotations

import re

import pymupdf

from translate_anything.formats.pdf.parser import Line, RawPage
from translate_anything.schemas import Atom, Paragraph, Region, Run

WHITE = (1.0, 1.0, 1.0)
CELL_PAD = 7.0
TERMINAL = re.compile(r"[.!?:;…][\"”’')\]]*\s*$")


def _table_regions(page: RawPage) -> list[tuple[pymupdf.Rect, list[float]]]:
    """Regiões de tabela inferidas pelas células coloridas: (retângulo, bordas x)."""
    cells = [r for r, c in page.fills if min(c) < 0.999 and r.height > 18 and r.width > 25]
    groups: list[list[pymupdf.Rect]] = []
    for r in sorted(cells, key=lambda r: r.y0):
        for g in groups:
            if r.y0 <= max(q.y1 for q in g) + 260 and any(abs(r.x0 - q.x0) < 1.5 or abs(r.y0 - q.y0) < 1.5 for q in g):
                g.append(r)
                break
        else:
            groups.append([r])
    out = []
    for g in groups:
        xs = sorted({round(x, 1) for r in g for x in (r.x0, r.x1)})
        xs = [x for i, x in enumerate(xs) if i == 0 or x - xs[i - 1] > 2]
        if len(xs) < 3:
            continue
        box = pymupdf.Rect(xs[0], min(r.y0 for r in g), xs[-1], max(r.y1 for r in g))
        # última linha branca: estende até o fim do contêiner branco que envolve a tabela
        for r, c in page.fills:
            if c == WHITE and r.contains(box) and r.height < page.height * 0.95 and abs(r.x0 - box.x0) < 2:
                box.y1 = max(box.y1, r.y1)
        out.append((box, xs))
    return out


_METRICS = {k: pymupdf.Font(k) for k in ("tiro", "tibo", "helv", "hebo", "cour")}


def _first_chunk_width(line: Line) -> float:
    """Largura do menor pedaço que o navegador poderia ter puxado para cima."""
    m = re.match(r"\s*([^ \-—–/]+[\-—–/]?)", line.text)
    chunk = m.group(1) if m else line.text.strip()
    st = _dominant(line)
    name = "cour" if st.mono else ("tibo" if st.bold else "tiro") if st.serif else ("hebo" if st.bold else "helv")
    font = _METRICS[name]
    # calibra pela largura real da linha: absorve diferenças entre a fonte do PDF e a métrica
    full = font.text_length(line.text.strip(), line.size) or 1.0
    ratio = min(1.25, max(0.8, (line.bbox[2] - line.bbox[0]) / full))
    return (font.text_length(chunk, line.size) + font.text_length(" ", line.size)) * ratio


def _annotate(page: RawPage) -> None:
    tables = _table_regions(page)
    body_right = max([ln.bbox[2] for ln in page.lines if ln.kind == "text"] or [page.width * 0.9])
    body_right = max(body_right, page.width - min([ln.bbox[0] for ln in page.lines if ln.bbox[2] - ln.bbox[0] > 100] or [72]))
    body_right = min(body_right, page.width - 20)
    for ln in page.lines:
        x0, y0, x1, y1 = ln.bbox
        cy = (y0 + y1) / 2
        ln.right = body_right
        for box, xs in tables:
            if box.y0 - 1 <= cy <= box.y1 + 1 and box.x0 - 2 <= x0 <= box.x1:
                col = max((i for i, x in enumerate(xs[:-1]) if x <= x0 + 1), default=0)
                ln.in_table = True
                ln.right = max(x1, xs[col + 1] - CELL_PAD)
                ln.cell = (round(box.y0), col)
        for o in page.lines:  # vizinho na mesma altura limita a largura
            if o is not ln and o.bbox[0] > x1 - 1 and min(o.bbox[3], y1) - max(o.bbox[1], y0) > 0.5 * (y1 - y0):
                ln.right = min(ln.right, max(x1, o.bbox[0] - 5))


def _dominant(line: Line):
    return max((r for r in line.runs if not r.atom), key=lambda r: len(r.text), default=line.runs[0]).style


def _mid(line: Line) -> float:
    return (line.bbox[0] + line.bbox[2]) / 2


def _centered(line: Line, page: RawPage) -> bool:
    left = page.width - line.right
    return abs(_mid(line) - page.width / 2) < 3 and line.bbox[0] > left + 6 and not line.in_table


def _same_paragraph(a: Line, b: Line, page: RawPage, first: Line) -> bool:
    if a.kind != "text" or b.kind not in ("text", "marker") or a.cell != b.cell or b.leads or b.starts:
        return False
    if abs(a.size - b.size) > 0.6:
        return False
    dy = b.baseline - a.baseline
    if not 0.8 * a.size < dy < (2.05 if a.size < 13 else 1.85) * a.size:
        return False
    sa, sb = _dominant(a), _dominant(b)
    if a.size > 16 and (sa.bold, sa.color) != (sb.bold, sb.color):
        return False
    if any(im.y0 > a.bbox[1] and im.y1 < b.bbox[3] for im in page.images):
        return False
    dx = b.bbox[0] - a.bbox[0]
    if abs(dx) > 2.5:
        if not a.in_table and abs(_mid(a) - _mid(b)) < 3 and abs(_mid(a) - page.width / 2) < 4:
            return True  # legenda centralizada
        hanging = a is first and a.indent and abs(b.bbox[0] - a.indent) < 40
        if not hanging:
            return False
    slack = a.right - a.bbox[2]
    return slack < _first_chunk_width(b) + 1.0


def _merge_atoms(runs: list[Run]) -> list[Run]:
    """Junta spans vizinhos de fórmula em um único átomo e runs de mesmo estilo."""
    out: list[Run] = []
    for r in runs:
        if r.atom and len(out) > 1 and out[-2].atom and not out[-1].atom and not out[-1].text.strip() \
                and out[-2].atom.page == r.atom.page and out[-2].atom.bbox[2] > r.atom.bbox[0] > out[-2].atom.bbox[0] \
                and abs(out[-2].atom.baseline - r.atom.baseline) < 1:
            out.pop()  # numerador e denominador separados por um espaço fantasma
        p = out[-1] if out else None
        if p and p.atom and r.atom and p.atom.page == r.atom.page and abs(p.atom.baseline - r.atom.baseline) < 1:
            box = pymupdf.Rect(p.atom.bbox) | pymupdf.Rect(r.atom.bbox)
            p.atom = Atom(page=p.atom.page, bbox=tuple(box), baseline=p.atom.baseline, text=p.atom.text + r.atom.text)
            p.text = p.atom.text
        elif p and not p.atom and not r.atom and p.style == r.style:
            p.text += r.text
        else:
            out.append(r.model_copy(deep=True))
    return out


def _join(lines: list[Line]) -> list[Run]:
    runs: list[Run] = []
    for i, ln in enumerate(lines):
        cur = [r.model_copy(deep=True) for r in ln.runs]
        if i:
            prev = runs[-1]
            glue = not prev.text.rstrip().endswith(("-", "—", "–", "/")) or prev.text.rstrip().endswith((" -", " –"))
            if glue and not prev.text.endswith(" "):
                same_link = prev.style.link and prev.style.link == cur[0].style.link
                if prev.atom or (prev.style.link and not same_link) or prev.style.background:
                    base = cur[0] if not cur[0].atom else None
                    if base and not base.style.link and not base.style.background:
                        base.text = " " + base.text
                    else:
                        plain = prev.style.model_copy(update={"link": None, "underline": False, "background": None})
                        runs.append(Run(text=" ", style=plain))
                else:
                    prev.text += " "
        runs += cur
    return _merge_atoms(runs)


def _region(page: RawPage, lines: list[Line]) -> Region:
    box = pymupdf.Rect(lines[0].bbox)
    for ln in lines[1:]:
        box |= pymupdf.Rect(ln.bbox)
    pitch = (lines[-1].baseline - lines[0].baseline) / (len(lines) - 1) if len(lines) > 1 else lines[0].size * 1.5
    return Region(page=page.number, bbox=tuple(box), lines=[ln.bbox for ln in lines], baseline=lines[0].baseline,
                  pitch=pitch, first_x=lines[0].bbox[0], left=lines[1].bbox[0] if len(lines) > 1 else lines[0].bbox[0],
                  right=max(box.x1, min(ln.right for ln in lines)))


def _undo_false_markers(lines: list[Line]) -> list[Line]:
    """"...ver a Figura 2-|19. Eles..." não é item de lista: continua a linha anterior."""
    out: list[Line] = []
    i = 0
    while i < len(lines):
        m = lines[i]
        nxt = lines[i + 1] if i + 1 < len(lines) else None
        if m.kind == "marker" and nxt is not None and nxt.indent:
            m.leads = True
            a = out[-1] if out else None
            if a and a.kind == "text" and abs(a.bbox[0] - m.bbox[0]) < 2.5 and not TERMINAL.search(a.text) \
                    and 0.8 * a.size < m.baseline - a.baseline < 1.85 * a.size \
                    and m.runs[0].style.rise == 0 and a.right - a.bbox[2] < _first_chunk_width(m) + 1:
                nxt.runs, nxt.xs, nxt.indent = m.runs + nxt.runs, m.xs + nxt.xs, 0.0
                nxt.bbox = (m.bbox[0], min(m.bbox[1], nxt.bbox[1]), nxt.bbox[2], max(m.bbox[3], nxt.bbox[3]))
                i += 1
                continue
        out.append(m)
        i += 1
    return out


def build_paragraphs(page: RawPage) -> list[Paragraph]:
    _annotate(page)
    # fragmentos de fórmula "contaminam" pedaços sobrepostos (frações, expoentes)
    formulas = [pymupdf.Rect(ln.bbox) for ln in page.lines if ln.kind == "formula"]
    for ln in page.lines:
        r = pymupdf.Rect(ln.bbox)
        if ln.kind != "formula" and any((r & f).get_area() > 0.3 * r.get_area() for f in formulas):
            ln.kind = "formula"

    for m, ln in zip(page.lines, page.lines[1:]):
        if m.kind == "marker" and ln.kind == "text" and abs(m.baseline - ln.baseline) < 1 and 0 <= ln.bbox[0] - m.bbox[2] < 25:
            ln.indent = m.bbox[0]  # primeira linha de item de lista ou nota
    page.lines = _undo_false_markers(page.lines)
    groups: list[list[Line]] = []
    for ln in page.lines:
        for g in reversed(groups[-12:]):
            if _same_paragraph(g[-1], ln, page, g[0]):
                g.append(ln)
                break
        else:
            groups.append([ln])

    out = []
    for i, g in enumerate(groups):
        kind = g[0].kind
        centered = kind == "text" and not g[0].in_table and not g[0].indent and (
            all(_centered(ln, page) for ln in g)
            or (len(g) > 1 and all(abs(_mid(ln) - page.width / 2) < 4 for ln in g)
                and abs(g[-1].bbox[0] - g[0].bbox[0]) > 2.5))
        out.append(Paragraph(id=f"p{page.number + 1}-{i}", kind=kind, runs=_join(g), regions=[_region(page, g)],
                             align="center" if centered else "left", in_table=g[0].in_table))
    # fração empilhada no meio da frase: refluir quebraria a fórmula, então o parágrafo fica como está
    for p in out:
        if p.kind == "text":
            box = pymupdf.Rect(p.regions[0].bbox)
            for f in formulas:
                if box.contains((f.tl + f.br) / 2) and any(
                        ln[1] - 3 < (f.y0 + f.y1) / 2 < ln[3] + 3 and f.x0 < ln[2] + 12 for ln in p.regions[0].lines):
                    p.kind = "formula"
                    break
    texts = [p for p in out if p.kind == "text"]
    for i, p in enumerate(texts):
        for q in texts[i + 1:]:
            if any((pymupdf.Rect(u) & pymupdf.Rect(v)).get_area() > 0.15 * min(pymupdf.Rect(u).get_area(), pymupdf.Rect(v).get_area())
                   for u in p.regions[0].lines for v in q.regions[0].lines):
                p.kind = q.kind = "formula"
    _set_bottoms(page, out)
    return out


def _set_bottoms(page: RawPage, paras: list[Paragraph]) -> None:
    """Até onde cada região pode crescer para baixo sem encostar em nada."""
    obstacles = [pymupdf.Rect(p.regions[0].bbox) for p in paras] + list(page.images)
    floor = max([o.y1 for o in obstacles] + [page.height - 72])
    for p in paras:
        reg = p.regions[0]
        x0, y0, x1, y1 = reg.bbox
        limit = min(floor, page.height - 20)
        for o in obstacles:
            if o.y0 >= y1 - 2 and o.x0 < reg.right and o.x1 > x0:
                limit = min(limit, o.y0 - 2)
        for r, _ in page.fills:  # não atravessa a borda da célula/caixa que o contém, nem entra na próxima
            if r.y0 <= y0 + 2 and y1 - 2 <= r.y1 and r.x0 <= x0 + 2 and r.x1 >= x1 - 2 and r.height > (y1 - y0):
                limit = min(limit, r.y1 - 2)
            elif r.y0 >= y1 - 1 and r.x0 < reg.right and r.x1 > x0:
                limit = min(limit, r.y0 - 2)
        reg.bottom = max(limit, y1)




def link_across_pages(prev: list[Paragraph], nxt: list[Paragraph]) -> bool:
    """Une a frase cortada pela virada de página. Retorna True se uniu."""
    a = next((p for p in reversed(prev) if p.kind != "marker"), None)
    b = next((p for p in nxt if p.kind != "marker"), None)
    if not a or not b or a.kind != "text" or b.kind != "text" or a.in_table or b.in_table:
        return False
    ra, rb = a.regions[-1], b.regions[0]
    if any(p.kind != "marker" and p.regions[-1].bbox[1] > ra.bbox[3] for p in prev if p is not a):
        return False
    sa, sb = a.runs[-1].style, b.runs[0].style
    if abs(sa.size - sb.size) > 0.6 or abs(ra.lines[-1][0] - rb.lines[0][0]) > 2.5 or TERMINAL.search(a.text):
        return False
    first = b.text.lstrip()[:1]
    last = ra.lines[-1]
    # mesmo critério usado dentro da página: a próxima palavra caberia na última linha?
    chunk = re.match(r"[^ \-—–/]+[\-—–/]?", b.text.lstrip())
    face = _METRICS["tiro" if sb.serif else "helv"]
    if ra.right - last[2] > face.text_length((chunk[0] if chunk else first) + " ", sb.size) * 1.1 + 1:
        return False
    if not a.text.endswith((" ", "-", "—")):
        a.runs.append(Run(text=" ", style=a.runs[-1].style.model_copy(update={"link": None, "underline": False, "background": None})))
    a.runs = _merge_atoms(a.runs + b.runs)
    a.regions += b.regions
    nxt.remove(b)
    return True
