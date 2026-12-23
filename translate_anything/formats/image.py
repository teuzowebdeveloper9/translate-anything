"""Imagens avulsas: OCR, tradução e escrita por cima do texto original."""
from __future__ import annotations

import cv2
import numpy as np
import pymupdf

from translate_anything.formats.base import Handler
from translate_anything.formats.pdf import ocr
from translate_anything.formats.pdf.renderer import Renderer


class ImageHandler(Handler):
    label = "Imagem"

    def extract(self):
        if not ocr.available():
            raise RuntimeError("imagens precisam do Tesseract instalado (no Kaggle ele já vem)")
        img = cv2.imdecode(np.frombuffer(self.path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("imagem inválida ou formato não suportado")
        self.h, self.w = img.shape[:2]
        ok, png = cv2.imencode(".png", img)
        self.doc = pymupdf.open()
        self.scale = max(1.0, max(self.w, self.h) / 1200)  # pontos do PDF por imagem
        page = self.doc.new_page(width=self.w / self.scale, height=self.h / self.scale)
        page.insert_image(page.rect, stream=png.tobytes())
        zoom = max(1.0, min(3.0, 1800 / max(self.w, self.h))) * self.scale
        self.items = ocr.read_region(self.doc[0], page.rect, self.cfg.ocr_language, int(72 * zoom), scanned=False, skipped=self.issues)
        for i, it in enumerate(self.items):
            it.figure = i  # aqui cada rótulo é independente
        self.ids = [self.add_text(it.text) for it in self.items]
        return self.paragraphs

    def rebuild(self, done, out):
        r = Renderer(self.doc)
        r.draw_image_text(self.doc, [(it, "".join(q.text for q in done.get(pid, [])) or it.text) for it, pid in zip(self.items, self.ids)])
        for q in r.report.issues:
            self.issues.append({**q, "type": "rotulo_mantido_no_original"})
        pix = self.doc[0].get_pixmap(matrix=pymupdf.Matrix(self.scale, self.scale), alpha=False)
        a = np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w, 3)[:, :, ::-1]
        ok, data = cv2.imencode(self.ext, a, [cv2.IMWRITE_JPEG_QUALITY, 95] if self.ext in (".jpg", ".jpeg") else [])
        out.write_bytes(data.tobytes())
