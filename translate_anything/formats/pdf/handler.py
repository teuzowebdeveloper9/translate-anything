"""PDF: extração, OCR, reconstrução no mesmo layout e validação visual."""
from __future__ import annotations

import collections
import time
from pathlib import Path

import pymupdf

from translate_anything.core.translator import LOG
from translate_anything.formats.base import Handler
from translate_anything.formats.pdf import ocr
from translate_anything.formats.pdf.layout import build_paragraphs, link_across_pages
from translate_anything.formats.pdf.parser import parse_page, text_length
from translate_anything.formats.pdf.renderer import Renderer
from translate_anything.formats.pdf.validator import content_check, validate_page
from translate_anything.schemas import Paragraph, Run, Style


def say(*a) -> None:
    print(LOG, *a, flush=True)


class PdfHandler(Handler):
    label = "PDF"
    unit = "página"

    def extract(self) -> list[Paragraph]:
        cfg, src = self.cfg, pymupdf.open(self.path, filetype="pdf")
        if src.needs_pass:
            raise ValueError("PDF protegido por senha")
        self.src = src
        self.numbers = [n - 1 for n in self.pages if 0 < n <= len(src)] if self.pages else list(range(len(src)))
        if not self.numbers:
            raise ValueError("nenhuma das páginas pedidas existe no arquivo")
        chosen, prev, figures = set(self.numbers), None, 0
        paras: list[Paragraph] = []
        self.image_items: list[ocr.ImageText] = []
        has_ocr = ocr.available()
        if not has_ocr:
            self.issues.append({"type": "ocr_indisponivel", "page": 0})
        t0 = time.time()
        for i, n in enumerate(self.numbers):
            page = src[n]
            raw = parse_page(page)
            cur = build_paragraphs(raw)
            if prev is not None and n - 1 in chosen:
                link_across_pages(prev, cur)
            paras += cur
            prev = cur
            area = sum(abs((r & page.rect).get_area()) for r in raw.images) / abs(page.rect.get_area())
            scanned = text_length(page) < 30 and area > 0.7
            if raw.images and has_ocr and cfg.translate_images:
                if n == 0 and scanned and len(src) > 1:
                    self.issues.append({"type": "capa_preservada", "page": 1})
                else:
                    for r in ([page.rect] if scanned else raw.images):
                        figures += 1
                        self._figure(page, pymupdf.Rect(r), scanned, figures)
            elif scanned:
                self.issues.append({"type": "pagina_digitalizada_sem_ocr", "page": n + 1})
            if (i + 1) % 100 == 0 or i + 1 == len(self.numbers):
                rate = (i + 1) / max(1e-6, time.time() - t0)
                say(f"extração {i + 1}/{len(self.numbers)} páginas | {rate:.1f} pág/s | restam {(len(self.numbers) - i - 1) / rate:.0f}s")
            if i % 50 == 0:
                pymupdf.TOOLS.store_shrink(100)
        self.text = [p for p in paras if p.kind == "text"]
        self.kept = collections.Counter(p.kind for p in paras)
        for p in paras:
            if p.kind == "code":
                self.issues.append({"type": "codigo_preservado", "page": p.page, "texto": p.text[:100]})
            elif p.kind == "formula" and len(p.text) > 60 and any(r.atom is None for r in p.runs):
                self.issues.append({"type": "paragrafo_com_formula_mantido", "page": p.page, "texto": p.text[:200]})
        style = Style(font="ocr", size=10)
        self.labels = [Paragraph(id=f"ocr{i}", kind="ocr", runs=[Run(text=it.text, style=style)], loc=it.page + 1) for i, it in enumerate(self.image_items)]
        self.toc = [] if self.pages else src.get_toc(simple=False)
        titles = [Paragraph(id=f"toc{i}", runs=[Run(text=t[1], style=style)], loc=max(1, t[2])) for i, t in enumerate(self.toc) if t[1].strip()]
        self.paragraphs = self.text + titles + self.labels
        return self.paragraphs

    def _figure(self, page, rect, scanned: bool, number: int) -> None:
        skipped: list[dict] = []
        try:
            got = ocr.read_region(page, rect, self.cfg.ocr_language, self.cfg.ocr_dpi, scanned=scanned, skipped=skipped)
        except (RuntimeError, OSError) as e:
            self.issues.append({"type": "ocr_falhou", "page": page.number + 1, "erro": str(e)[:120]})
            return
        for i, it in enumerate(got):
            it.figure = number * 1000 + i if scanned else number * 1000  # em página digitalizada cada bloco é independente
        # figura densa ou mal lida: traduzir só parte dela confunde mais do que ajuda
        if got and not scanned and (len(got) > self.cfg.max_figure_labels or len(skipped) > 0.25 * len(got)):
            self.issues.append({"type": "figura_mantida_no_original", "page": page.number + 1, "motivo": "densa ou OCR incerto",
                                "rotulos": [it.text for it in got] + [q["texto"] for q in skipped]})
        else:
            self.image_items += got
            self.issues += skipped

    def rebuild(self, done, out: Path) -> None:
        dst, rend = pymupdf.open(self.path, filetype="pdf"), Renderer(self.src, self.cfg.min_font_scale)
        changed = [p for p in self.text if "".join(r.text for r in done[p.id]).strip() != p.text.strip()]
        self.by_page = collections.defaultdict(list)
        for p in changed:
            for reg in p.regions:
                self.by_page[reg.page].append((p, reg))
            if bad := content_check(p, done[p.id]):
                self.issues.append(bad)
        for i, n in enumerate(self.numbers):
            rend.erase(dst[n], self.by_page.get(n, []))
            if (i + 1) % 200 == 0:
                pymupdf.TOOLS.store_shrink(100)
        items = [(p, done[p.id]) for p in changed]
        for i in range(0, len(items), 400):
            rend.draw(dst, items[i:i + 400])
            if len(items) > 400:
                say(f"composição {min(i + 400, len(items))}/{len(items)} parágrafos")
        self.drawn = rend.draw_image_text(dst, [(it, "".join(r.text for r in done[p.id])) for it, p in zip(self.image_items, self.labels)])
        self.issues += rend.report.issues
        for i, _ in enumerate(self.toc):
            if f"toc{i}" in done:
                dst.set_toc_item(i, title="".join(r.text for r in done[f"toc{i}"]))
        if self.pages:
            dst.select(self.numbers)
        dst.set_metadata({**(dst.metadata or {}), "producer": "translate-anything (OPUS-MT + PyMuPDF)"})
        dst.subset_fonts(fallback=False)
        dst.save(out, garbage=4, deflate=True, use_objstms=1)
        dst.close()

    def validate(self, out: Path) -> None:
        check, images = pymupdf.open(out, filetype="pdf"), collections.defaultdict(list)
        for it, _ in self.drawn:
            images[it.page].append(it.room)
        for i, n in enumerate(self.numbers):
            areas = [(min(r.first_x, r.left), r.bbox[1], r.right, max(r.bbox[3], r.bottom)) for _, r in self.by_page.get(n, [])] + images[n]
            self.issues += [{**q, "page": n + 1} for q in validate_page(self.src[n], check[i if self.pages else n], areas)]
