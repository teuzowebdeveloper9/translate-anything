"""Checks the result page by page: content, overlap and visual fidelity."""
from __future__ import annotations

import re

import cv2
import numpy as np
import pymupdf

from translate_anything.schemas import Paragraph


def _gray(page: pymupdf.Page, dpi: int = 60) -> np.ndarray:
    p = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY, alpha=False)
    return np.frombuffer(p.samples, np.uint8).reshape(p.h, p.stride)[:, :p.w]


def _overlaps(page: pymupdf.Page) -> int:
    """Pairs of words that really overlap (not just touching font boxes)."""
    words = sorted(page.get_text("words"), key=lambda w: w[1])
    n = 0
    for i, a in enumerate(words):
        for b in words[i + 1:]:
            if b[1] > a[3]:
                break
            w = min(a[2], b[2]) - max(a[0], b[0])
            h = min(a[3], b[3]) - max(a[1], b[1])
            if w > 2 and h > 0.45 * min(a[3] - a[1], b[3] - b[1]):
                n += 1
    return n


def validate_page(src: pymupdf.Page, dst: pymupdf.Page, touched: list[tuple], base_overlaps: int | None = None) -> list[dict]:
    n, out = src.number + 1, []
    if len(src.get_images()) > len(dst.get_images()):
        out.append({"type": "image_lost", "page": n})
    over = _overlaps(dst)
    if over > (_overlaps(src) if over else 0):
        out.append({"type": "overlap", "page": n, "pairs": over})
    lost = [w[4] for w in dst.get_text("words") if w[2] > dst.rect.width + 1 or w[3] > dst.rect.height + 1 or w[0] < -1]
    if lost and len(lost) > sum(1 for w in src.get_text("words") if w[2] > src.rect.width + 1 or w[3] > src.rect.height + 1):
        out.append({"type": "text_off_page", "page": n, "text": " ".join(lost)[:120]})
    if "\ufffd" in dst.get_text() and "\ufffd" not in src.get_text():
        out.append({"type": "invalid_character", "page": n})
    a, b = _gray(src), _gray(dst)
    mask = np.full(a.shape, 255, np.uint8)
    k = 60 / 72
    for x0, y0, x1, y1 in touched:
        cv2.rectangle(mask, (int(x0 * k) - 4, int(y0 * k) - 4), (int(x1 * k) + 4, int(y1 * k) + 4), 0, -1)
    diff = cv2.bitwise_and(cv2.absdiff(a, b), mask)
    changed = float((diff > 40).mean())
    if changed > 0.0015:
        out.append({"type": "visual_change_outside_text", "page": n, "fraction": round(changed, 4)})
    return out


def content_check(p: Paragraph, runs) -> dict | None:
    """Formulas and URLs must exist on both sides."""
    want = [r.atom.text for r in p.runs if r.atom]
    got = [r.atom.text for r in runs if r.atom]
    if sorted(want) != sorted(got):
        return {"type": "formula_lost", "page": p.regions[0].page + 1, "text": p.text[:160]}
    text = "".join(r.text for r in runs)
    for url in re.findall(r"https?://[^\s,;)]+[^\s,;.)]", p.text):
        if url not in text:
            return {"type": "url_changed", "page": p.regions[0].page + 1, "text": url}
    return None
