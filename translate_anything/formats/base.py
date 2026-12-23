"""Format contract: extract styled paragraphs and rebuild the file with the translation."""
from __future__ import annotations

import re
import zipfile
from abc import ABC, abstractmethod
from collections.abc import Callable
from pathlib import Path

from translate_anything.config import LOCALE, JobConfig
from translate_anything.schemas import Atom, Paragraph, Run, Style

MAX_UNZIPPED = 2 * 1024**3
OPAQUE = "\ufffc"
Done = dict[str, list[Run]]


class Handler(ABC):
    """A file being translated. `extract` and `rebuild` run in the same process and may keep state."""

    label = ""
    unit = "section"  # what `Paragraph.loc` counts

    def __init__(self, path: Path, ext: str, cfg: JobConfig, pages: list[int] | None = None) -> None:
        self.path, self.ext, self.cfg, self.pages = path, ext, cfg, pages
        self.issues: list[dict] = []
        self.paragraphs: list[Paragraph] = []
        self.locale = LOCALE.get(cfg.target, cfg.target)

    @abstractmethod
    def extract(self) -> list[Paragraph]: ...

    @abstractmethod
    def rebuild(self, done: Done, out: Path) -> None: ...

    def validate(self, out: Path) -> None:
        """Format-specific checks; appends to `self.issues`."""

    def add(self, runs: list[Run], loc: int = 1) -> str:
        pid = f"s{len(self.paragraphs)}"
        self.paragraphs.append(Paragraph(id=pid, runs=runs, loc=loc))
        return pid

    def add_text(self, text: str, loc: int = 1) -> str:
        return self.add([run(text)], loc)


def run(text: str, ref: str = "", *, link: bool = False, code: bool = False, note: bool = False, emphasis: bool = False) -> Run:
    return Run(text=text, style=Style(font="x", size=10, ref=ref, bold=emphasis, mono=code, link=ref if link else None, rise=1.0 if note else 0.0))


def opaque(ref: str) -> Run:
    """Inline element the model may only move around (image, code, formula)."""
    return Run(text=OPAQUE, style=Style(font="x", size=10), atom=Atom(page=0, bbox=(0, 0, 0, 0), baseline=0, text=ref))


def translatable(text: str) -> bool:
    return bool(re.search(r"[^\W\d_]{2,}", text))


def read_text(path: Path) -> tuple[str, str, str]:
    """(text with \\n, encoding, original line ending)."""
    raw = path.read_bytes()
    for enc in ("utf-8-sig" if raw.startswith(b"\xef\xbb\xbf") else "utf-8", "utf-16" if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else "cp1252", "latin-1"):
        try:
            text = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    eol = "\r\n" if "\r\n" in text else "\n"
    return text.replace("\r\n", "\n"), enc, eol


def write_text(path: Path, text: str, enc: str, eol: str) -> None:
    """Keeps the original encoding when it can hold the translation; otherwise UTF-8."""
    text = text.replace("\n", eol)
    try:
        data = text.encode(enc)
    except UnicodeEncodeError:
        data = text.encode("utf-8")
    path.write_bytes(data)


def open_zip(path: Path) -> zipfile.ZipFile:
    z = zipfile.ZipFile(path)
    if sum(i.file_size for i in z.infolist()) > MAX_UNZIPPED:
        raise ValueError("archive too large when decompressed")
    return z


def rewrite_zip(src: Path, dst: Path, changed: dict[str, bytes], also: Callable[[str, bytes], bytes] | None = None) -> None:
    """Copies the package replacing only the changed parts; order and compression are kept (EPUB and ODF require it)."""
    with open_zip(src) as zin, zipfile.ZipFile(dst, "w") as zout:
        for info in zin.infolist():
            data = changed.get(info.filename, None)
            if data is None:
                data = zin.read(info.filename)
            if also:
                data = also(info.filename, data)
            zout.writestr(info, data, compress_type=info.compress_type)


def keep_edges(original: str, runs: list[Run]) -> list[Run]:
    """Keeps the leading and trailing whitespace of the original segment."""
    lead = original[:len(original) - len(original.lstrip())]
    trail = original[len(original.rstrip()):] if original.strip() else ""
    out = [r.model_copy(deep=True) for r in runs if r.text]
    if out and not out[0].atom:
        out[0].text = lead + out[0].text.lstrip()
    if out and not out[-1].atom:
        out[-1].text = out[-1].text.rstrip() + trail
    return out
