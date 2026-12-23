"""Testes do núcleo e do PDF: rápidos, sem rede, GPU nem modelo: o motor de NMT é simulado."""
import re

import numpy as np
import pymupdf
import pytest

from translate_anything.cli import parse_pages
from translate_anything.config import PACKAGE, JobConfig
from translate_anything.core.checkpoint import Checkpoint
from translate_anything.core.segmenter import Glossary, build_units, prepare, sentences
from translate_anything.core.translator import _compact, digits
from translate_anything.fonts import HERE as FONTS
from translate_anything.fonts import ensure_fonts
from translate_anything.formats.pdf.layout import build_paragraphs, link_across_pages
from translate_anything.formats.pdf.parser import parse_page
from translate_anything.formats.pdf.renderer import Composer, Renderer
from translate_anything.formats.pdf.validator import validate_page
from translate_anything.kaggle.client import KaggleError, assert_no_secrets
from translate_anything.kaggle.runner import build_bundle
from translate_anything.schemas import Paragraph, Region, Run, Style

ST = Style(font="LiberationSerif", size=12)
ensure_fonts()
FONT = str(FONTS / "LiberationSerif-Regular.ttf")


def region(**kw):
    d = dict(page=0, bbox=(72, 90, 300, 104), lines=[(72, 90, 300, 104)], baseline=100, pitch=18, first_x=72, left=72, right=300, bottom=120)
    return Region(**{**d, **kw})


def make_pdf(pages):
    doc = pymupdf.open()
    for lines in pages:
        pg = doc.new_page()
        for x, y, t in lines:
            pg.insert_text((x, y), t, fontname="LS", fontfile=FONT, fontsize=12)
    return pymupdf.open("pdf", doc.tobytes())


L1 = "The quick brown fox jumps over the lazy dog and then runs away from all the noisy wild"
L2 = "animals living in the forest."


def test_lines_become_paragraph_and_short_line_breaks():
    doc = make_pdf([[(72, 100, L1), (72, 118, L2), (72, 136, "another entry"), (72, 154, "third entry")]])
    texts = [p.text for p in build_paragraphs(parse_page(doc[0]))]
    assert texts == [f"{L1} {L2}", "another entry", "third entry"]


def test_sentence_joined_across_pages():
    doc = make_pdf([[(72, 100, L1)], [(72, 100, L2)]])
    a, b = (build_paragraphs(parse_page(p)) for p in doc)
    assert link_across_pages(a, b) and not b
    assert [r.page for r in a[-1].regions] == [0, 1]


def test_list_marker_stays_out_of_text():
    doc = make_pdf([[(72, 100, "1. " + L1), (87, 118, L2)]])
    ps = build_paragraphs(parse_page(doc[0]))
    assert [p.kind for p in ps] == ["marker", "text"]
    assert ps[1].text == f"{L1} {L2}"


def test_sentences_cover_everything():
    t = "First one. See e.g. Fig. 2 for v1.5 details! Is it? Yes."
    r = sentences(t)
    assert "".join(t[a:b] for a, b in r).replace(" ", "") == t.replace(" ", "")


def test_units_reassemble_original():
    p = Paragraph(id="x", runs=[Run(text="Hello world. ", style=ST), Run(text="More text here.", style=ST)], regions=[region()])
    assert "".join(u.text for u in build_units(p, len, 9999)) == p.text


def test_protected_content_becomes_placeholders():
    runs = [Run(text="Set temperature=0.7 at https://a.io/x_y and call ", style=ST), Run(text="run()", style=ST.model_copy(update={"mono": True}))]
    p = Paragraph(id="x", runs=runs, regions=[region()])
    u = next(u for u in build_units(p, len, 9999) if u.translate)
    prep = prepare(u, runs, lambda w: True, set())
    assert [q[0] for q in prep.slots] == ["temperature=0.7", "https://a.io/x_y", "run()"]
    assert re.findall(r"XQ\d", prep.source) == ["XQ1", "XQ2", "XQ3"]


def test_glossary_longest_match_and_plural():
    g = Glossary(PACKAGE / "glossaries" / "en-pt.json")
    assert [f[2] for f in g.find("prompt engineering uses tokens")] == ["engenharia de prompt", "tokens"]
    assert g.missing("the prompt", "a sugestão") and not g.missing("the prompt", "o prompt")
    assert g.normalize("Indirecto") == "Indireto"


def test_digits_ignore_locale():
    assert digits("1,000.5 and 3") == digits("1.000,5 e 3") != digits("1.000,5")


def test_checkpoint_roundtrip(tmp_path):
    c = Checkpoint(tmp_path / "c.sqlite")
    att = np.array([[0.0, 1.0], [0.5, 0.25]])
    c.put_many([("k", "src", ["▁a", "b"], -0.1, att)])
    c.close()
    tok, score, got = Checkpoint(tmp_path / "c.sqlite").get("k")
    assert tok == ["▁a", "b"] and np.allclose(got, att, atol=0.01)


@pytest.mark.parametrize("n", [1, 12, 60, 400])
def test_composer_never_drops_text(n):
    text = " ".join(f"palavra{i}" for i in range(n))
    got, *_ = Composer([Run(text=text, style=ST)], 0.7).fit([region()])
    out = " ".join("".join(g.ch for g in w.glyphs) for reg in got for ln in reg for w in ln.words)
    assert out == text


def test_composer_handles_unbreakable_url():
    got, *_ = Composer([Run(text="https://x.io/" + "a" * 400, style=ST)], 0.7).fit([region()])
    assert sum(len(w.glyphs) for reg in got for ln in reg for w in ln.words) == 413


def test_render_replaces_text_and_keeps_rest():
    src = make_pdf([[(72, 100, L1), (72, 118, L2), (72, 300, "Untouched line")]])
    src[0].draw_rect(pymupdf.Rect(60, 200, 200, 250), fill=(1, 0, 0))
    src = pymupdf.open("pdf", src.tobytes())
    dst = pymupdf.open("pdf", src.tobytes())
    p = build_paragraphs(parse_page(src[0]))[0]
    r = Renderer(src)
    r.erase(dst[0], [(p, p.regions[0])])
    r.draw(dst, [(p, [Run(text="Tradução com acentuação: ção, é, ü.", style=p.runs[0].style)])])
    t = dst[0].get_text()
    assert "Tradução com acentuação: ção, é, ü." in t and "quick" not in t and "Untouched line" in t
    assert not validate_page(src[0], dst[0], [p.regions[0].bbox])


def test_validator_flags_overlap():
    src = make_pdf([[(72, 100, "one two")]])
    dst = make_pdf([[(72, 100, "one two"), (73, 101, "xyz abc")]])
    assert "sobreposicao" in {q["type"] for q in validate_page(src[0], dst[0], [(60, 80, 300, 120)])}


def test_secrets_never_uploaded(tmp_path):
    (tmp_path / "ok.txt").write_text("nada")
    assert_no_secrets(tmp_path)
    (tmp_path / "x.txt").write_text("KGAT_" + "0" * 32)
    with pytest.raises(KaggleError):
        assert_no_secrets(tmp_path)


def test_bundle_has_no_private_files(tmp_path):
    import zipfile
    names = zipfile.ZipFile(build_bundle(JobConfig(), tmp_path / "app.bin")).namelist()
    assert "translate_anything/pipeline.py" in names and "job.json" in names
    assert not any(n.startswith(("input", "output", "storage", ".venv")) for n in names)


def test_misc():
    assert parse_pages("1-3,7") == [1, 2, 3, 7]
    with pytest.raises(ValueError):
        JobConfig(source="xx").pair
    assert len(_compact([Run(text="a", style=ST), Run(text="b", style=ST)])) == 1


def test_subscript_symbol_is_one_placeholder():
    runs = [Run(text="the product W", style=ST), Run(text="AB", style=ST.model_copy(update={"rise": -3.0})), Run(text=" is large", style=ST)]
    p = Paragraph(id="x", runs=runs, regions=[region()])
    u = next(u for u in build_units(p, len, 9999) if u.translate)
    prep = prepare(u, runs, lambda w: True, set())
    assert prep.source == "the product XQ1 is large" and prep.slots[0][0] == "WAB" and prep.slots[0][2] == [0, 1, 1]


def test_drawn_bullet_starts_new_item():
    src = make_pdf([[(90, 100, L1), (90, 118, "What is an extraordinarily long question like this one about?")]])
    for y in (96, 114):
        src[0].draw_circle((78, y), 2.2, fill=(0, 0, 0))
    ps = build_paragraphs(parse_page(pymupdf.open("pdf", src.tobytes())[0]))
    assert [p.text for p in ps][0] == L1 and len(ps) == 2


def _label(text, x, figure=1):
    from translate_anything.formats.pdf.ocr import ImageText
    return ImageText(0, (x, 100, x + 60, 112), (x - 5, 96, x + 65, 116), text, 11, (1, 1, 1), (0, 0, 0), "center", False, [text], figure)


def test_figure_labels_are_all_or_nothing():
    doc = make_pdf([[(72, 700, "x")]])
    r = Renderer(doc)
    assert len(r.draw_image_text(doc, [(_label("Input", 100), "Entrada"), (_label("Output", 200), "Saída")])) == 2
    assert not r.draw_image_text(doc, [(_label("Input", 100), "Entrada"), (_label("Output", 300), "palavra " * 20)])
    assert r.report.issues[-1]["type"] == "figura_mantida_no_original"


def test_every_source_language_can_be_segmented():
    from translate_anything.config import LANGUAGE_PAIRS, TESSERACT
    for src, _ in LANGUAGE_PAIRS:
        assert len(sentences("Uma frase aqui. Outra frase ali.", src)) == 2 and src in TESSERACT


def test_short_last_line_is_not_joined_to_next_page():
    doc = make_pdf([[(72, 100, L1), (72, 118, "index entry")], [(72, 100, "another entry")]])
    a, b = (build_paragraphs(parse_page(p)) for p in doc)
    assert not link_across_pages(a, b)
