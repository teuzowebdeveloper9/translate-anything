"""Tesseract: páginas digitalizadas e textos embutidos em figuras."""
from __future__ import annotations

import re
import shutil
import subprocess
from dataclasses import dataclass

import cv2
import numpy as np
import pymupdf


@dataclass
class ImageText:
    page: int
    bbox: tuple
    room: tuple  # área livre em volta onde a tradução pode crescer
    text: str
    size: float
    bg: tuple
    fg: tuple
    align: str
    bold: bool
    rows: list
    figure: int = 0


def available() -> bool:
    return shutil.which("tesseract") is not None


def _tsv(img: np.ndarray, lang: str, psm: int) -> list[dict]:
    ok, png = cv2.imencode(".png", img)
    r = subprocess.run(["tesseract", "stdin", "stdout", "-l", lang, "--psm", str(psm), "tsv"],
                       input=png.tobytes(), capture_output=True, timeout=180, env={"OMP_THREAD_LIMIT": "1", "PATH": "/usr/bin:/usr/local/bin:/opt/conda/bin"})
    if r.returncode:
        raise RuntimeError(r.stderr.decode(errors="replace")[:200])
    rows = r.stdout.decode(errors="replace").splitlines()
    head = rows[0].split("\t")
    out = []
    for ln in rows[1:]:
        d = dict(zip(head, ln.split("\t")))
        if d.get("level") == "5" and d.get("text", "").strip():
            out.append({"x0": int(d["left"]), "y0": int(d["top"]), "x1": int(d["left"]) + int(d["width"]),
                        "y1": int(d["top"]) + int(d["height"]), "conf": float(d["conf"]), "text": d["text"],
                        "line": (d["block_num"], d["par_num"], d["line_num"])})
    return out


def _boxes(gray: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Interiores de retângulos: o Tesseract costuma ignorar texto cercado por bordas."""
    H, W = gray.shape
    edges = cv2.dilate(cv2.Canny(gray, 40, 120), np.ones((3, 3), np.uint8))
    found, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    out: list[tuple[int, int, int, int]] = []
    for c in sorted(found, key=cv2.contourArea):
        x, y, w, h = cv2.boundingRect(c)
        if not (60 < w < 0.6 * W and 30 < h < 0.6 * H) or cv2.contourArea(c) < 0.75 * w * h:
            continue
        p = max(6, int(0.05 * min(w, h)))
        r = (x + p, y + p, x + w - p, y + h - p)
        if not any(abs(r[0] - q[0]) + abs(r[1] - q[1]) + abs(r[2] - q[2]) + abs(r[3] - q[3]) < 60 for q in out):
            out.append(r)
    return out[:40]


def _boxed_words(gray: np.ndarray, lang: str, words: list[dict]) -> list[dict]:
    extra: list[dict] = []
    for n, (x0, y0, x1, y1) in enumerate(_boxes(gray)):
        inside = [w for w in words + extra if w["x0"] < x1 and w["x1"] > x0 and w["y0"] < y1 and w["y1"] > y0]
        if inside or gray[y0:y1, x0:x1].std() < 4:
            continue
        for w in _tsv(gray[y0:y1, x0:x1], lang, 6):
            extra.append({**w, "x0": w["x0"] + x0, "x1": w["x1"] + x0, "y0": w["y0"] + y0, "y1": w["y1"] + y0, "line": (f"box{n}", *w["line"])})
    return extra


def _lines(words: list[dict]) -> list[dict]:
    groups: dict = {}
    for w in words:
        groups.setdefault(w["line"], []).append(w)
    out = []
    for ws in groups.values():
        ws.sort(key=lambda w: w["x0"])
        h = float(np.median([w["y1"] - w["y0"] for w in ws]))
        cur = [ws[0]]
        for w in ws[1:]:
            if w["x0"] - cur[-1]["x1"] > (2.5 if str(w["line"][0]).startswith("box") else 0.9) * h:  # rótulos distintos na mesma altura
                out.append(cur)
                cur = []
            cur.append(w)
        out.append(cur)
    return [{"x0": min(w["x0"] for w in c), "y0": min(w["y0"] for w in c), "x1": max(w["x1"] for w in c),
             "y1": max(w["y1"] for w in c), "conf": min(w["conf"] for w in c), "text": " ".join(w["text"] for w in c)} for c in out]


def _stack(lines: list[dict]) -> list[list[dict]]:
    """Junta linhas empilhadas do mesmo rótulo."""
    out: list[list[dict]] = []
    for ln in sorted(lines, key=lambda q: (q["y0"], q["x0"])):
        h = ln["y1"] - ln["y0"]
        for g in out:
            p = g[-1]
            ph = p["y1"] - p["y0"]
            same = abs((p["x0"] + p["x1"]) - (ln["x0"] + ln["x1"])) < 1.2 * h or abs(p["x0"] - ln["x0"]) < 0.4 * h
            if -0.3 * h < ln["y0"] - p["y1"] < 0.75 * h and same and 0.65 < h / max(1, ph) < 1.5:
                g.append(ln)
                break
        else:
            out.append([ln])
    return out


def _background(img: np.ndarray, x0, y0, x1, y1) -> tuple[np.ndarray, float]:
    """Cor do anel em volta do texto e o quanto ela varia."""
    H, W = img.shape[:2]
    p = 3
    a, b, c, d = max(0, x0 - p), max(0, y0 - p), min(W, x1 + p), min(H, y1 + p)
    ring = np.concatenate([img[b:y0 or 1, a:c].reshape(-1, 3), img[y1:d, a:c].reshape(-1, 3),
                           img[b:d, a:x0 or 1].reshape(-1, 3), img[b:d, x1:c].reshape(-1, 3)])
    if not len(ring):
        return np.array([255, 255, 255]), 99.0
    med = np.median(ring, axis=0)
    return med, float((np.abs(ring - med).max(1) > 18).mean())


def _grow(img: np.ndarray, bg, x0, y0, x1, y1) -> tuple[int, int, int, int]:
    """Expande a caixa enquanto só houver fundo liso."""
    H, W = img.shape[:2]
    flat = lambda s: s.size and (np.abs(s.reshape(-1, 3).astype(int) - bg).max(1) < 18).all()  # noqa: E731
    lim, step = int(0.6 * (x1 - x0)) + 2 * (y1 - y0), 2
    a, c = x0 - 3, x1 + 3
    while a - step > 0 and x0 - a < lim and flat(img[y0:y1, a - step:a]):
        a -= step
    while c + step < W and c - x1 < lim and flat(img[y0:y1, c:c + step]):
        c += step
    b, d, vlim = y0 - 2, y1 + 2, int(0.8 * (y1 - y0))
    while b - step > 0 and y0 - b < vlim and flat(img[b - step:b, x0:x1]):
        b -= step
    while d + step < H and d - y1 < vlim and flat(img[d:d + step, x0:x1]):
        d += step
    pad = 4
    return min(x0, a + pad), min(y0, b + pad), max(x1, c - pad), max(y1, d - pad)


def read_region(page: pymupdf.Page, clip: pymupdf.Rect, lang: str, dpi: int, *, scanned: bool,
                skipped: list[dict]) -> list[ImageText]:
    clip = clip & page.rect
    if clip.is_empty or clip.width < 40 or clip.height < 25:
        return []
    zoom = dpi / 72
    pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), clip=clip, alpha=False)
    img = np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w, 3)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    out = []
    words = _tsv(gray, lang, 3 if scanned else 11)
    if not scanned:
        words += _boxed_words(gray, lang, words)
    for g in _stack(_lines(words)):
        x0, y0 = min(q["x0"] for q in g), min(q["y0"] for q in g)
        x1, y1 = max(q["x1"] for q in g), max(q["y1"] for q in g)
        text = " ".join(q["text"] for q in g)
        words = re.findall(r"[A-Za-z]{3,}", text)
        if not words or sum(map(len, words)) < 0.55 * len(text.replace(" ", "")):
            continue  # números, eixos, símbolos
        info = {"page": page.number + 1, "texto": text}
        if min(q["conf"] for q in g) < (40 if scanned else 80):
            skipped.append({**info, "type": "texto_em_imagem_baixa_confianca"})
            continue
        bg, noise = _background(img, x0, y0, x1, y1)
        if noise > 0.08 and not scanned:
            skipped.append({**info, "type": "texto_em_imagem_fundo_complexo"})
            continue
        crop = img[y0:y1, x0:x1].reshape(-1, 3).astype(int)
        dist = np.abs(crop - bg).max(1)
        ink = crop[dist >= max(40, np.percentile(dist, 97) * 0.8)]
        if not len(ink):
            continue
        fg = np.median(ink, axis=0)
        # altura da linha -> corpo: com ascendente/descendente ~0.95em, só x-height/caixa alta ~0.72em
        ratio = []
        for q in g:
            tall = bool(re.search(r"[A-Zbdfhklt\d]", q["text"]))
            deep = bool(re.search(r"[gjpqy,()]", q["text"]))
            ratio.append((q["y1"] - q["y0"]) / (0.5 + 0.22 * tall + 0.21 * deep))
        size = float(np.median(ratio)) / zoom
        if size < 4:
            continue
        ink_ratio = float((dist > 60).mean())
        to_pt = lambda a, b, c, d: (clip.x0 + a / zoom, clip.y0 + b / zoom, clip.x0 + c / zoom, clip.y0 + d / zoom)  # noqa: E731
        left = len(g) > 1 and max(q["x0"] for q in g) - min(q["x0"] for q in g) < 0.3 * (y1 - y0) / len(g)
        centers = [q["x0"] + q["x1"] for q in g]
        centered = max(centers) - min(centers) < 0.6 * (y1 - y0) / len(g)
        out.append(ImageText(page.number, to_pt(x0, y0, x1, y1), to_pt(*_grow(img, bg, x0, y0, x1, y1)), text, size,
                             tuple(float(c) / 255 for c in bg), tuple(float(c) / 255 for c in fg),
                             "left" if (left and not centered) or scanned else "center", ink_ratio > 0.3,
                             [q["text"] for q in g]))
    return out
