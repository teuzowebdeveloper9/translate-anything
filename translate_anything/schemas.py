"""Intermediate representation (IR) shared by the parsers, the translator and the renderers."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

BBox = tuple[float, float, float, float]
Kind = Literal["text", "code", "formula", "marker", "ocr"]


class Style(BaseModel):
    font: str
    size: float
    color: int = 0
    bold: bool = False
    italic: bool = False
    mono: bool = False
    serif: bool = True
    underline: bool = False
    ref: str = ""  # source formatting in non-PDF formats (opaque to the translator)
    background: tuple[float, float, float] | None = None
    rise: float = 0.0  # superscript (+) or subscript (-), in points
    link: str | None = None  # serialized destination; reinserted at the new position

    def key(self) -> str:
        return self.model_dump_json()


class Atom(BaseModel):
    """Opaque fragment (inline formula): clipped from the original, never translated."""

    page: int
    bbox: BBox
    baseline: float
    text: str


class Run(BaseModel):
    text: str
    style: Style
    atom: Atom | None = None


class Region(BaseModel):
    """Area of a page taken by a paragraph (which may span pages)."""

    page: int
    bbox: BBox
    lines: list[BBox]
    baseline: float  # of the first line
    pitch: float  # original leading
    first_x: float  # start of the first line
    left: float  # start of the others (differs in lists and notes)
    right: float  # usable right limit
    bottom: float = 0.0  # usable bottom limit


class Paragraph(BaseModel):
    id: str
    kind: Kind = "text"
    runs: list[Run]
    regions: list[Region] = []
    loc: int = 0  # page, slide, sheet or chapter (1-based) when there are no regions
    align: Literal["left", "center"] = "left"
    in_table: bool = False

    @property
    def text(self) -> str:
        return "".join(r.text for r in self.runs)

    @property
    def page(self) -> int:
        return self.regions[0].page + 1 if self.regions else self.loc


class Page(BaseModel):
    number: int  # 0-based
    width: float
    height: float
    scanned: bool = False
    paragraphs: list[Paragraph] = []
