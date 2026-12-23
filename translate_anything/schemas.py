"""Representação intermediária (IR) entre o parser, o tradutor e o renderizador."""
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
    ref: str = ""  # formatação de origem em formatos não-PDF (opaca para o tradutor)
    background: tuple[float, float, float] | None = None
    rise: float = 0.0  # sobrescrito (+) ou subscrito (-), em pontos
    link: str | None = None  # destino serializado; reinserido na nova posição

    def key(self) -> str:
        return self.model_dump_json()


class Atom(BaseModel):
    """Trecho opaco (fórmula inline): recortado do original, nunca traduzido."""

    page: int
    bbox: BBox
    baseline: float
    text: str


class Run(BaseModel):
    text: str
    style: Style
    atom: Atom | None = None


class Region(BaseModel):
    """Área de uma página ocupada por um parágrafo (que pode atravessar páginas)."""

    page: int
    bbox: BBox
    lines: list[BBox]
    baseline: float  # da primeira linha
    pitch: float  # entrelinha original
    first_x: float  # início da primeira linha
    left: float  # início das demais (difere em listas e notas)
    right: float  # limite direito utilizável
    bottom: float = 0.0  # limite inferior utilizável


class Paragraph(BaseModel):
    id: str
    kind: Kind = "text"
    runs: list[Run]
    regions: list[Region] = []
    loc: int = 0  # página, slide, planilha ou capítulo (1-based) quando não há regiões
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
