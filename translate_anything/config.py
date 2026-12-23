"""Configuração central: idiomas suportados, parâmetros do trabalho e pastas de estado."""
from __future__ import annotations

import os
from pathlib import Path

from pydantic import BaseModel

PACKAGE = Path(__file__).resolve().parent
HOME = Path(os.environ.get("TRANSLATE_ANYTHING_HOME") or Path.home() / ".cache" / "translate-anything")


class LanguagePair(BaseModel):
    hf_model: str
    revision: str  # commit fixado: o mesmo comando dá o mesmo resultado amanhã
    target_prefix: str = ""  # token de idioma exigido por modelos com vários idiomas de destino
    license: str = "cc-by-4.0"


def _p(name: str, revision: str, prefix: str = "", lic: str = "cc-by-4.0") -> LanguagePair:
    return LanguagePair(hf_model=f"Helsinki-NLP/{name}", revision=revision, target_prefix=prefix, license=lic)


LANGUAGE_PAIRS: dict[tuple[str, str], LanguagePair] = {
    ("en", "pt"): _p("opus-mt-tc-big-en-pt", "9f2863d807ecf91a374bdbecb8d01e402e90622e", ">>pob<<"),  # pt-BR
    ("en", "es"): _p("opus-mt-tc-big-en-es", "8f4d4924189681076e9c642b2fd85278d793fd4d"),
    ("en", "fr"): _p("opus-mt-tc-big-en-fr", "6e062862ced6f5622a589ab2aadc2a1d4978db78"),
    ("en", "it"): _p("opus-mt-tc-big-en-it", "592d2cfb0797867f1dd223e49141de051faa65c7"),
    ("en", "de"): _p("opus-mt-en-de", "6183067f769a302e3861815543b9f312c71b0ca4"),
    ("pt", "en"): _p("opus-mt-ROMANCE-en", "e9ca9975e3972afd80732f08ce01d3a1339f47f8", lic="apache-2.0"),
    ("es", "en"): _p("opus-mt-es-en", "c96e2c5399ebfae4fc43d9669556b9afa74bb69d", lic="apache-2.0"),
    ("fr", "en"): _p("opus-mt-fr-en", "c4aed37b318c763fd177aa449b44e3b783cc6c02", lic="apache-2.0"),
    ("de", "en"): _p("opus-mt-de-en", "1a922f3b32a8e809e17a47d4b32142d8105924e5", lic="apache-2.0"),
}
TESSERACT = {"en": "eng", "pt": "por", "es": "spa", "fr": "fra", "it": "ita", "de": "deu"}
LOCALE = {"pt": "pt-BR", "en": "en-US", "es": "es-ES", "fr": "fr-FR", "it": "it-IT", "de": "de-DE"}


class JobFile(BaseModel):
    """Um arquivo do lote. O nome original nunca sai da máquina local."""

    stored: str  # nome neutro usado no Kaggle
    ext: str
    pages: list[int] | None = None  # 1-based, só para PDF


class JobConfig(BaseModel):
    """Configuração enviada ao Kaggle (nunca contém credenciais)."""

    source: str = "en"
    target: str = "pt"
    files: list[JobFile] = []
    compute_type: str = "float16"
    batch_size: int = 32
    beam_size: int = 4
    max_source_tokens: int = 200
    time_budget_s: int = 8 * 3600  # para sozinho antes do limite de sessão do Kaggle
    ocr_dpi: int = 300
    translate_images: bool = True
    max_figure_labels: int = 14
    benchmark_int8: bool = False
    min_font_scale: float = 0.70

    @property
    def pair(self) -> LanguagePair:
        try:
            return LANGUAGE_PAIRS[(self.source, self.target)]
        except KeyError:
            known = ", ".join(f"{a}->{b}" for a, b in LANGUAGE_PAIRS)
            raise ValueError(f"Par {self.source}->{self.target} não suportado. Disponíveis: {known}") from None

    @property
    def ocr_language(self) -> str:
        return TESSERACT[self.source]

    @property
    def glossary_path(self) -> Path:
        return PACKAGE / "glossaries" / f"{self.source}-{self.target}.json"
