"""Registro de formatos. Para adicionar um: implemente `Handler` e acrescente a extensão aqui."""
from __future__ import annotations

from importlib import import_module
from pathlib import Path

from translate_anything.config import JobConfig

_F = "translate_anything.formats."
REGISTRY: dict[str, tuple[str, str]] = {
    **{e: (_F + "pdf.handler", "PdfHandler") for e in (".pdf",)},
    **{e: (_F + "ooxml", "DocxHandler") for e in (".docx", ".docm")},
    **{e: (_F + "ooxml", "PptxHandler") for e in (".pptx", ".pptm")},
    **{e: (_F + "ooxml", "XlsxHandler") for e in (".xlsx", ".xlsm")},
    **{e: (_F + "markup", "OdfHandler") for e in (".odt", ".odp", ".ods")},
    **{e: (_F + "markup", "EpubHandler") for e in (".epub",)},
    **{e: (_F + "markup", "HtmlHandler") for e in (".html", ".htm", ".xhtml")},
    **{e: (_F + "markup", "XliffHandler") for e in (".xlf", ".xliff")},
    **{e: (_F + "markdown", "MarkdownHandler") for e in (".md", ".markdown")},
    **{e: (_F + "markdown", "NotebookHandler") for e in (".ipynb",)},
    **{e: (_F + "text", "TxtHandler") for e in (".txt",)},
    **{e: (_F + "text", "SubtitleHandler") for e in (".srt", ".vtt")},
    **{e: (_F + "text", "CsvHandler") for e in (".csv", ".tsv")},
    **{e: (_F + "data", "JsonHandler") for e in (".json",)},
    **{e: (_F + "data", "YamlHandler") for e in (".yaml", ".yml")},
    **{e: (_F + "data", "PoHandler") for e in (".po", ".pot")},
    **{e: (_F + "data", "PropertiesHandler") for e in (".properties",)},
    **{e: (_F + "image", "ImageHandler") for e in (".png", ".jpg", ".jpeg", ".webp")},
}
HINTS = {".doc": ".docx", ".ppt": ".pptx", ".xls": ".xlsx", ".rtf": ".docx", ".mobi": ".epub", ".azw3": ".epub"}


def supported(path: Path) -> bool:
    return path.suffix.lower() in REGISTRY


def handler_class(ext: str):
    module, name = REGISTRY[ext.lower()]
    return getattr(import_module(module), name)


def open_handler(path: Path, cfg: JobConfig, ext: str | None = None, pages: list[int] | None = None):
    ext = (ext or path.suffix).lower()
    return handler_class(ext)(path, ext, cfg, pages)
