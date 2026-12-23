"""Rebuilds the PDF: erases only the original text and typesets the translation in the same place."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import cache, lru_cache

import pymupdf

from translate_anything.fonts import HERE as FONT_DIR  # noqa: E402
from translate_anything.formats.pdf.parser import deserialize_link
from translate_anything.schemas import Atom, Paragraph, Region, Run, Style

SUFFIX = {(False, False): "Regular", (True, False): "Bold", (False, True): "Italic", (True, True): "BoldItalic"}
MIN_LEADING = 1.16


def _family(st: Style) -> str:
    return "Mono" if st.mono else "Serif" if st.serif else "Sans"


@cache
def _load(path: str) -> pymupdf.Font:
    return pymupdf.Font(fontfile=path)


@cache
def font_chain(family: str, bold: bool, italic: bool) -> tuple[tuple[str, str], ...]:
    """(alias, file) in order of preference. Liberation is metric-compatible with
    Times/Arial/Courier; Noto covers missing glyphs."""
    sfx = SUFFIX[(bold, italic)]
    names = [f"Liberation{family}-{sfx}", f"Noto{family if family == 'Mono' else family}-{sfx}",
             f"NotoSans{'Mono' if family == 'Mono' else ''}-{sfx}", f"NotoSans-{sfx}", "NotoSans-Regular",
             "NotoSansMono-Regular", "NotoSansMath-Regular", "NotoSansSymbols2-Regular"]
    seen = [(re.sub(r"\W", "", n), str(FONT_DIR / f"{n}.ttf")) for n in dict.fromkeys(names) if (FONT_DIR / f"{n}.ttf").exists()]
    if not seen:
        raise FileNotFoundError(f"No fonts in {FONT_DIR}")
    return tuple(seen)


@lru_cache(maxsize=200_000)
def pick(ch: str, family: str, bold: bool, italic: bool) -> tuple[str, str]:
    chain = font_chain(family, bold, italic)
    for f in chain:
        if _load(f[1]).has_glyph(ord(ch)):
            return f
    return chain[0]


@lru_cache(maxsize=200_000)
def advance(ch: str, path: str) -> float:
    return _load(path).text_length(ch, 1.0)


@dataclass
class Glyph:
    ch: str
    run: int
    atom: Atom | None = None


@dataclass
class Word:
    """Unbreakable unit for line breaking."""

    glyphs: list[Glyph]
    space: bool = False  # followed by a space
    space_run: int = 0


@dataclass
class LineOut:
    words: list[Word]
    width: float


@dataclass
class Report:
    issues: list[dict] = field(default_factory=list)

    def add(self, kind: str, page: int, **info) -> None:
        self.issues.append({"type": kind, "page": page + 1, **info})


def _size(st: Style, scale: float) -> float:
    return st.size * scale


def _gw(g: Glyph, runs: list[Run], scale: float) -> float:
    if g.atom:
        return (g.atom.bbox[2] - g.atom.bbox[0]) * scale + 1.0
    st = runs[g.run].style
    return advance(g.ch, pick(g.ch, _family(st), st.bold, st.italic)[1]) * _size(st, scale)


def to_words(runs: list[Run]) -> list[Word]:
    words: list[Word] = []
    cur: list[Glyph] = []

    def flush(space: bool, run: int = 0) -> None:
        nonlocal cur
        if cur:
            words.append(Word(cur, space, run))
        elif space and words:
            words[-1].space = True
        cur = []

    for i, r in enumerate(runs):
        if r.atom:
            cur.append(Glyph("", i, r.atom))
            continue
        for ch in r.text:
            if ch in " \t\n\r\u2009\u200a\u2002\u2003":
                flush(True, i)
            else:
                cur.append(Glyph(ch, i))
                if ch in "-—–/" and len(cur) > 1 and not cur[-2].ch.isdigit():
                    flush(False)
    flush(False)
    return words


class Composer:
    """Line breaking with progressive fitting: leading first, then font size. Never truncates."""

    def __init__(self, runs: list[Run], min_scale: float) -> None:
        self.runs, self.words, self.min_scale = runs, to_words(runs), min_scale
        self.size = max((r.style.size for r in runs if not r.atom), default=10.0)
        self._w1 = [sum(_gw(g, runs, 1.0) for g in w.glyphs) for w in self.words]
        self._s1 = [self._space(w) for w in self.words]

    def _space(self, w: Word) -> float:
        if not w.space:
            return 0.0
        st = self.runs[w.space_run].style
        return advance(" ", pick(" ", _family(st), st.bold, st.italic)[1]) * st.size

    def break_lines(self, widths, scale: float) -> list[LineOut] | None:
        """widths(i) = width of line i. None if some word does not fit."""
        lines, cur, width, gap = [], [], 0.0, 0.0
        for k, w in enumerate(self.words):
            ww = self._w1[k] * scale
            if cur and width + gap + ww > widths(len(lines)) + 0.3:
                lines.append(LineOut(cur, width))
                cur, width, gap = [], 0.0, 0.0
            if not cur and ww > widths(len(lines)) + 0.3:
                return None
            cur.append(w)
            width += gap + ww
            gap = self._s1[k] * scale
        if cur:
            lines.append(LineOut(cur, width))
        return lines

    def split_unbreakable(self, limit: float) -> None:
        """URLs wider than the column: allow breaks between characters."""
        out = []
        for w in self.words:
            acc, part = 0.0, []
            for g in w.glyphs:
                gw = _gw(g, self.runs, 1.0)
                if part and acc + gw > limit:
                    out.append(Word(part))
                    part, acc = [], 0.0
                part.append(g)
                acc += gw
            out.append(Word(part, w.space, w.space_run))
        self.words = out
        self._w1 = [sum(_gw(g, self.runs, 1.0) for g in w.glyphs) for w in out]
        self._s1 = [self._space(w) for w in out]

    def fit(self, regions: list[Region]):
        """Returns (lines per region, leading, scale, did it fit?)."""
        size = self.size
        orig = min(max(r.pitch, size * MIN_LEADING) for r in regions)
        desc = size * 0.24

        def capacity(r: Region, pitch: float, full: bool) -> int:
            soft = r.lines[-1][3] + max(0.0, min((r.bottom - r.bbox[3]) * 0.35, pitch * 0.3))
            floor = max(r.bottom if full else soft, r.lines[-1][3])
            return max(1, int((floor - desc - r.baseline) / pitch + 1.02))

        def attempt(scale: float, pitch: float, full: bool):
            caps = [capacity(r, pitch, full) for r in regions]

            def widths(i: int) -> float:
                for r, c in zip(regions, caps):
                    if i < c:
                        return r.right - (r.first_x if i == 0 and r is regions[0] else r.left)
                    i -= c
                return regions[-1].right - regions[-1].left

            lines = self.break_lines(widths, scale)
            if lines is None or len(lines) > sum(caps):
                return None
            out, i = [], 0
            for c in caps:
                out.append(lines[i:i + c])
                i += c
            return out

        steps = [1.0, 0.93, 0.87, 0.81, 0.75, 0.70]
        for full in (False, True):
            for f in steps:
                pitch = max(size * 1.2, orig * f) if not full else max(size * MIN_LEADING, orig * f * 0.92)
                if got := attempt(1.0, min(pitch, orig), full):
                    return got, min(pitch, orig), 1.0, True
        scale = 0.98
        while scale >= 0.45:
            pitch = max(size * scale * MIN_LEADING, min(orig, size * scale * 1.3) if scale > self.min_scale else 0)
            for full in (False, True):
                for pt in (pitch, size * scale * MIN_LEADING):
                    if got := attempt(scale, pt, full):
                        return got, pt, scale, scale >= self.min_scale
            scale -= 0.02
        # last resort: keep all the content even if it exceeds the area
        self.split_unbreakable(max(10.0, min(r.right - r.left for r in regions)))
        lines = self.break_lines(lambda i: max(12.0, regions[-1].right - regions[-1].left), 0.45) or []
        return [[] for _ in regions[:-1]] + [lines], size * 0.45 * MIN_LEADING, 0.45, False


class Renderer:
    def __init__(self, original: pymupdf.Document, min_scale: float = 0.70) -> None:
        self.src, self.min_scale = original, min_scale
        self.report = Report()
        self._atoms: dict[int, pymupdf.Document] = {}

    # --------------------------------------------------------------- erasing
    @staticmethod
    def erase(page: pymupdf.Page, regions: list[tuple[Paragraph, Region]]) -> None:
        """Removes glyphs and the vectors attached to the text (underlines, code backgrounds)."""
        if not regions:
            return
        for link in page.get_links():
            mid = (link["from"].tl + link["from"].br) / 2
            for p, reg in regions:
                if any(pymupdf.Rect(ln).intersects(link["from"]) for ln in reg.lines) and (
                        pymupdf.Rect(reg.bbox) + (-3, -3, 3, 3)).contains(mid):
                    page.delete_link(link)
                    break
        # step 1: vectors only (underlines and code backgrounds), without touching any glyph
        rects = [pymupdf.Rect(it[1]) for g in page.get_drawings() for it in g["items"] if it[0] == "re"]
        for g in page.get_drawings():
            if g["rect"].height <= 2.2:
                w = (g.get("width") or 0) if g["type"] != "f" else 0  # stroke: its width is not part of the rectangle
                rects.append(g["rect"] + (-w, -w, w, w))
        found = False
        for p, reg in regions:
            if not any(r.style.underline or r.style.background or r.style.link or r.atom for r in p.runs):
                continue
            size = max(r.style.size for r in p.runs)
            for t in rects:
                if t.height > 2 * size:
                    continue
                cy = (t.y0 + t.y1) / 2
                if any(t.x0 >= x0 - 6 and t.x1 <= x1 + 6 and y0 - 2 <= cy <= y1 + 3 for x0, y0, x1, y1 in reg.lines):
                    page.add_redact_annot(t + (-0.6, -0.4, 0.6, 0.4), fill=False, cross_out=False)
                    found = True
        if found:
            page.apply_redactions(images=pymupdf.PDF_REDACT_IMAGE_NONE, text=pymupdf.PDF_REDACT_TEXT_NONE,
                                  graphics=pymupdf.PDF_REDACT_LINE_ART_REMOVE_IF_COVERED)
        # step 2: glyphs only
        for p, reg in regions:
            for x0, y0, x1, y1 in reg.lines:
                h = y1 - y0
                page.add_redact_annot(pymupdf.Rect(x0 - 0.5, y0 + 0.22 * h, x1 + 0.5, y1 - 0.2 * h), fill=False, cross_out=False)
        page.apply_redactions(images=pymupdf.PDF_REDACT_IMAGE_NONE, graphics=pymupdf.PDF_REDACT_LINE_ART_NONE)

    # ------------------------------------------------------------ typesetting
    def _atom_source(self, pno: int) -> pymupdf.Document:
        """Copy of the page containing only formulas, so the searchable text stays clean."""
        if pno not in self._atoms:
            doc = pymupdf.open()
            doc.insert_pdf(self.src, from_page=pno, to_page=pno, links=False, annots=False)
            pg = doc[0]
            from translate_anything.formats.pdf.parser import is_math_font
            for b in pg.get_text("rawdict", flags=0)["blocks"]:
                for ln in b["lines"]:
                    for s in ln["spans"]:
                        ink = [pymupdf.Rect(c["bbox"]) for c in s["chars"] if not c["c"].isspace()]
                        if ink and not is_math_font(s["font"]):
                            x0, x1 = ink[0].x0 + 0.2, max(ink[-1].x1 - 0.2, ink[0].x0 + 0.6)
                            h = ink[0].height
                            pg.add_redact_annot(pymupdf.Rect(x0, ink[0].y0 + 0.3 * h, x1, ink[0].y1 - 0.3 * h), fill=False, cross_out=False)
            pg.apply_redactions(images=pymupdf.PDF_REDACT_IMAGE_REMOVE, graphics=pymupdf.PDF_REDACT_LINE_ART_NONE)
            self._atoms[pno] = doc
        return self._atoms[pno]

    def draw(self, doc: pymupdf.Document, items: list[tuple[Paragraph, list[Run]]]) -> None:
        """Typesets the paragraphs (which may span more than one page)."""
        shapes: dict[int, pymupdf.Shape] = {}
        links: list[tuple[int, pymupdf.Rect, str]] = []
        atoms: list[tuple[int, pymupdf.Rect, Atom]] = []
        for p, runs in items:
            if not any(r.text.strip() for r in runs):
                self.report.add("empty_translation", p.regions[0].page, text=p.text)
                continue
            comp = Composer(runs, self.min_scale)
            per_region, pitch, scale, ok = comp.fit(p.regions)
            if not ok:
                self.report.add("font_shrunk_too_much", p.regions[0].page, scale=round(scale, 2), text=p.text[:160])
            for k, (reg, lines) in enumerate(zip(p.regions, per_region)):
                if not lines:
                    continue
                if reg.page not in shapes:
                    shapes[reg.page] = doc[reg.page].new_shape()
                self._draw_lines(shapes[reg.page], p, reg, k == 0, lines, runs, pitch, scale, links, atoms)
        for shape in shapes.values():
            shape.commit(overlay=True)
        for pno, rect, atom in atoms:
            doc[pno].show_pdf_page(rect, self._atom_source(atom.page), 0, clip=pymupdf.Rect(atom.bbox))
        for pno, rect, data in links:
            try:
                doc[pno].insert_link({**deserialize_link(data), "from": rect})
            except (ValueError, KeyError, RuntimeError) as e:
                self.report.add("link_not_recreated", pno, error=type(e).__name__)

    def _fit_label(self, it, text: str):
        """(lines, size, font, occupied rectangle), or None if it does not fit comfortably."""
        avail, box = pymupdf.Rect(it.room), pymupdf.Rect(it.bbox)
        f = pick("a", "Sans", it.bold, False)
        face = _load(f[1])
        longest = max(it.rows, key=len)
        natural = it.size * box.width / max(1.0, face.text_length(longest, it.size))  # condensed fonts
        size = min(it.size, max(natural * 1.05, it.size * 0.65))
        floor = size * 0.72
        extra = max(0.0, avail.width - box.width * 1.5) / 2
        if it.align == "center":
            avail = pymupdf.Rect(min(box.x0, avail.x0 + extra), avail.y0, max(box.x1, avail.x1 - extra), avail.y1)
        while size >= floor:
            lines, cur = [], ""
            for w in text.split():
                t = f"{cur} {w}".strip()
                if cur and face.text_length(t, size) > avail.width:
                    lines.append(cur)
                    cur = w
                else:
                    cur = t
            lines.append(cur)
            width = max(face.text_length(q, size) for q in lines)
            if len(lines) * size * 1.15 <= avail.height + size * 0.35 and width <= avail.width:
                x = box.x0 if it.align == "left" else (box.x0 + box.x1 - width) / 2
                x = min(max(x, avail.x0), max(avail.x0, avail.x1 - width))
                mid = (box.y0 + box.y1) / 2
                h = len(lines) * size * 1.15
                return lines, size, f, pymupdf.Rect(x, mid - h / 2, x + width, mid + h / 2)
            size *= 0.95
        return None

    def draw_image_text(self, doc: pymupdf.Document, items) -> list:
        """Covers raster labels with the local background color and writes the translation on top (the image
        itself is not modified). Each figure is all-or-nothing; returns the labels actually replaced."""
        figures: dict[int, list] = {}
        for it, text in items:
            figures.setdefault(it.figure, []).append((it, text.strip()))
        drawn = []
        for group in figures.values():
            todo = [(it, t) for it, t in group if t.lower() != it.text.strip().lower()]
            fits = [(it, t, self._fit_label(it, t)) for it, t in todo]
            why = "translation did not fit" if any(not f for *_, f in fits) else None
            if not why:
                keep = [pymupdf.Rect(it.bbox) for it, t in group if t.lower() == it.text.strip().lower()]
                boxes = [f[3] | pymupdf.Rect(it.bbox) for it, _, f in fits]
                for i, r in enumerate(boxes):
                    if any((r & o).get_area() > 0.5 for o in boxes[i + 1:] + keep):
                        why = "labels too close together"
                        break
            if why:
                self.report.add("figure_kept", group[0][0].page, reason=why, labels=[it.text for it, _ in group])
                continue
            for it, t, (lines, size, f, r) in fits:
                shape = doc[it.page].new_shape()
                shape.draw_rect(pymupdf.Rect(it.bbox) + (-1, -1, 1, 1))
                shape.finish(fill=it.bg, color=None, width=0)
                y = r.y0 + size * 0.93
                for q in lines:
                    w = _load(f[1]).text_length(q, size)
                    x = r.x0 if it.align == "left" else (r.x0 + r.x1 - w) / 2
                    shape.insert_text((x, y), q, fontname=f[0], fontfile=f[1], fontsize=size, color=it.fg)
                    y += size * 1.15
                shape.commit(overlay=True)
                drawn.append((it, t))
        return drawn

    def _draw_lines(self, shape, p, reg, first, lines, runs, pitch, scale, links, atoms) -> None:
        page = shape.page
        for i, line in enumerate(lines):
            x = reg.first_x if (i == 0 and first) else reg.left
            if p.align == "center":
                x = (page.rect.width - line.width) / 2
            y = reg.baseline + i * pitch
            segs: list[list] = []  # [run, font, text, x0, x1]
            for w_i, w in enumerate(line.words):
                glyphs = list(w.glyphs)
                if w.space and w_i < len(line.words) - 1:
                    glyphs.append(Glyph(" ", w.space_run))
                for g in glyphs:
                    gw = _gw(g, runs, scale)
                    if g.atom:
                        x0, y0, x1, y1 = g.atom.bbox
                        dy = g.atom.baseline
                        atoms.append((reg.page, pymupdf.Rect(x + 0.5, y + (y0 - dy) * scale, x + 0.5 + (x1 - x0) * scale, y + (y1 - dy) * scale), g.atom))
                        segs.append([None, None, "", x, x + gw])
                    else:
                        st = runs[g.run].style
                        f = pick(g.ch, _family(st), st.bold, st.italic)
                        if segs and segs[-1][0] == g.run and segs[-1][1] == f:
                            segs[-1][2] += g.ch
                            segs[-1][4] = x + gw
                        else:
                            segs.append([g.run, f, g.ch, x, x + gw])
                    x += gw
            self._paint(shape, reg.page, segs, runs, y, scale, links)

    @staticmethod
    def _paint(shape, pno, segs, runs, y, scale, links) -> None:
        for run, f, text, x0, x1 in segs:  # backgrounds first
            if run is not None and (bg := runs[run].style.background) and text.strip():
                size = runs[run].style.size * scale
                shape.draw_rect(pymupdf.Rect(x0 - 2, y - size * 0.95, x1 + 2, y + size * 0.32))
                shape.finish(fill=bg, color=None, width=0)
        last_link = None
        for run, f, text, x0, x1 in segs:
            if run is None or not text:
                continue
            st = runs[run].style
            size = st.size * scale
            rise = max(-0.3 * size, min(st.rise * scale, 0.42 * size))  # does not run into the line above
            color = pymupdf.sRGB_to_pdf(st.color)
            if text.strip():
                shape.insert_text((x0, y - rise), text, fontname=f[0], fontfile=f[1], fontsize=size, color=color)
            end = x1 - (len(text) - len(text.rstrip())) * advance(" ", f[1]) * size
            if st.underline and text.strip():
                t = max(0.5, size * 0.07)
                yu = y - rise + size * 0.1
                shape.draw_rect(pymupdf.Rect(x0, yu, end, yu + t))
                shape.finish(fill=color, color=None, width=0)
            if st.link and text.strip():
                rect = pymupdf.Rect(x0, y - size * 0.85, end, y + size * 0.25)
                if last_link and last_link[2] == st.link and rect.x0 - last_link[1].x1 < size:
                    last_link[1].x1 = rect.x1
                else:
                    last_link = (pno, rect, st.link)
                    links.append(last_link)
