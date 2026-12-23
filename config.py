"""Configuração central. Tudo que é ajustável mora aqui."""
from pathlib import Path

from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent


class LanguagePair(BaseModel):
    hf_model: str
    revision: str
    target_prefix: str  # token de idioma exigido pelos modelos OPUS multilíngues


# Para suportar outro par, basta registrar outro modelo OPUS-MT aqui.
LANGUAGE_PAIRS: dict[tuple[str, str], LanguagePair] = {
    ("en", "pt"): LanguagePair(
        hf_model="Helsinki-NLP/opus-mt-tc-big-en-pt",
        revision="9f2863d807ecf91a374bdbecb8d01e402e90622e",
        target_prefix=">>pob<<",  # português do Brasil (>>por<< = Portugal)
    ),
}


class JobConfig(BaseModel):
    """Configuração enviada ao Kaggle (nunca contém credenciais)."""

    source: str = "en"
    target: str = "pt"
    pages: list[int] | None = None  # 1-based; None = documento inteiro
    compute_type: str = "float16"
    batch_size: int = 32
    beam_size: int = 4
    max_source_tokens: int = 200
    time_budget_s: int = 8 * 3600  # para sozinho antes do limite de sessão do Kaggle
    ocr_language: str = "eng"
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
            raise ValueError(f"Par {self.source}->{self.target} não suportado. Disponíveis: {known}")
