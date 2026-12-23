"""Collects the open (OFL) fonts used for typesetting: Liberation (system) and Noto (Google Fonts)."""
import shutil
import urllib.request
from pathlib import Path

from translate_anything.config import HOME, PACKAGE

BUNDLED = PACKAGE / "fonts_data"  # only present in the bundle sent to Kaggle
HERE = BUNDLED if BUNDLED.exists() else HOME / "fonts"
SYSTEM = [Path("/usr/share/fonts"), Path("/usr/local/share/fonts"), Path.home() / ".fonts", Path.home() / ".local/share/fonts"]
STYLES = ("Regular", "Bold", "Italic", "BoldItalic")
GH = "https://github.com/notofonts/notofonts.github.io/raw/main/fonts/{fam}/hinted/ttf/{fam}-{sty}.ttf"


def ensure_fonts() -> None:
    HERE.mkdir(parents=True, exist_ok=True)
    names = [f"Liberation{f}-{s}" for f in ("Serif", "Sans", "Mono") for s in STYLES]
    index = {p.name: p for d in SYSTEM if d.exists() for p in d.rglob("*.ttf")}
    for n in names:
        dst = HERE / f"{n}.ttf"
        if not dst.exists():
            if dst.name not in index:
                raise SystemExit(f"Missing font {dst.name}. Install it with: sudo apt install fonts-liberation")
            shutil.copy2(index[dst.name], dst)
    noto = [("NotoSerif", s) for s in STYLES] + [("NotoSans", s) for s in STYLES] + [
        ("NotoSansMono", "Regular"), ("NotoSansMono", "Bold"), ("NotoSansMath", "Regular"), ("NotoSansSymbols2", "Regular")]
    for fam, sty in noto:
        dst = HERE / f"{fam}-{sty}.ttf"
        if not dst.exists():
            with urllib.request.urlopen(GH.format(fam=fam, sty=sty), timeout=60) as r:
                dst.write_bytes(r.read())


if __name__ == "__main__":
    ensure_fonts()
    print(len(list(HERE.glob("*.ttf"))), "fonts ready")
