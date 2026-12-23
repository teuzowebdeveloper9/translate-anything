"""Ida e volta de cada formato com um tradutor falso (MAIÚSCULAS): estrutura tem de sobreviver."""
import json
import zipfile

import pytest

from translate_anything.config import JobConfig, JobFile
from translate_anything.formats import REGISTRY, open_handler

CFG = JobConfig()


def roundtrip(path, fake=str.upper):
    h = open_handler(path, CFG)
    done = {p.id: [r.model_copy(update={"text": r.text if r.atom or r.style.mono else fake(r.text)}) for r in p.runs] for p in h.extract()}
    out = path.with_name("out" + path.suffix)
    h.rebuild(done, out)
    return out, h


def text_case(tmp_path, name, source, fake=str.upper):
    p = tmp_path / name
    p.write_text(source, encoding="utf-8")
    out, h = roundtrip(p, fake)
    return out.read_text(encoding="utf-8"), h


MD = """---
title: keep me
---

# Main title

Some **bold text** and *soft words* with `code_here` and a [link text](https://a.io/x_(y)).
This continues the line.

- [ ] first item
- second item with $x^2$ math
  1. nested item

> quoted words

| Name | Value |
|------|:-----:|
| hello there | `a|b` |

```python
print("do not touch")
```

![alt words](img.png) after image[^1]

[^1]: a footnote
[ref]: https://a.io
"""


def test_markdown(tmp_path):
    out, _ = text_case(tmp_path, "a.md", MD)
    for s in ("title: keep me", "# MAIN TITLE", "**BOLD TEXT**", "*SOFT WORDS*", "`code_here`", "[LINK TEXT](https://a.io/x_(y))", "THIS CONTINUES",
              "- [ ] FIRST ITEM", "$x^2$ MATH", "  1. NESTED ITEM", "> QUOTED WORDS", "| HELLO THERE | `a|b` |", 'print("do not touch")',
              "![alt words](img.png) AFTER IMAGE[^1]", "[^1]: A FOOTNOTE", "[ref]: https://a.io", "|------|:-----:|"):
        assert s in out, s


def test_markdown_identity(tmp_path):
    src = MD.replace("(y)).\nThis", "(y)). This")
    assert text_case(tmp_path, "a.md", src, str)[0] == src


def test_notebook(tmp_path):
    nb = {"cells": [{"cell_type": "markdown", "metadata": {}, "source": ["# Hello world\n", "\n", "Some text"]},
                    {"cell_type": "code", "metadata": {}, "source": ["x = 'hello world'"], "outputs": []}], "metadata": {}, "nbformat": 4, "nbformat_minor": 5}
    out = json.loads(text_case(tmp_path, "a.ipynb", json.dumps(nb))[0])
    assert out["cells"][0]["source"] == ["# HELLO WORLD\n", "\n", "SOME TEXT"] and out["cells"][1] == nb["cells"][1]


HTML = """<!DOCTYPE html>
<html lang="en"><head><title>Page title</title><meta name="description" content="A summary"><style>p{color:red}</style></head>
<body><h1>Big heading</h1><p>Read <b>this <i>very</i> thing</b> and <a href="/x" class="k">the docs</a>.<br>Second line</p>
<ul><li>one item<ul><li>inner item</li></ul></li></ul><p>Use <code>pip install</code> now</p><pre>keep this</pre>
<img src="a.png" alt="A picture"><p translate="no">leave alone</p><script>var a = "hello there";</script></body></html>"""


def test_html(tmp_path):
    out, _ = text_case(tmp_path, "a.html", HTML)
    for s in ("<!DOCTYPE html>", 'lang="pt-BR"', "<title>PAGE TITLE</title>", 'content="A SUMMARY"', "<b>THIS <i>VERY</i> THING</b>",
              '<a href="/x" class="k">THE DOCS</a>.<br>SECOND LINE', "<li>ONE ITEM<ul><li>INNER ITEM</li></ul></li>", "<code>pip install</code>",
              "<pre>keep this</pre>", 'alt="A PICTURE"', "leave alone", 'var a = "hello there"', "p{color:red}"):
        assert s in out, s


def test_html_link_can_move(tmp_path):
    p = tmp_path / "a.html"
    p.write_text('<p>The <b>red</b> car</p>')
    h = open_handler(p, CFG)
    (para,) = h.extract()
    the, red, car = para.runs
    h.rebuild({para.id: [the.model_copy(update={"text": "O carro "}), red.model_copy(update={"text": "vermelho"})]}, tmp_path / "o.html")
    assert (tmp_path / "o.html").read_text() == "<p>O carro <b>vermelho</b></p>"


def test_epub(tmp_path):
    p = tmp_path / "a.epub"
    x = '<html xmlns="http://www.w3.org/1999/xhtml"><head><title>Chapter one</title></head><body><p>Hello&nbsp;big <em>world</em></p></body></html>'
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("mimetype", "application/epub+zip", zipfile.ZIP_STORED)
        z.writestr("META-INF/container.xml", '<container xmlns="urn:oasis:names:tc:opendocument:xmlns:container"><rootfiles><rootfile full-path="O/c.opf"/></rootfiles></container>')
        z.writestr("O/c.opf", '<package xmlns="http://www.idpf.org/2007/opf" xmlns:dc="http://purl.org/dc/elements/1.1/"><metadata><dc:title>My book</dc:title><dc:language>en</dc:language></metadata>'
                   '<manifest><item id="a" href="a.xhtml" media-type="application/xhtml+xml"/></manifest><spine><itemref idref="a"/></spine></package>')
        z.writestr("O/a.xhtml", x)
        z.writestr("O/i.png", b"\x89PNG raw")
    out, _ = roundtrip(p)
    with zipfile.ZipFile(out) as z:
        assert z.infolist()[0].filename == "mimetype" and z.infolist()[0].compress_type == zipfile.ZIP_STORED
        a, opf = z.read("O/a.xhtml").decode(), z.read("O/c.opf").decode()
        assert "<em>WORLD</em>" in a and "HELLO" in a and "MY BOOK" in opf and ">pt-BR<" in opf and z.read("O/i.png") == b"\x89PNG raw"


def test_docx(tmp_path):
    docx = pytest.importorskip("docx")
    d = docx.Document()
    d.add_heading("The title", 1)
    para = d.add_paragraph("Some ")
    para.add_run("bold").bold = True
    para.add_run(" words")
    d.add_table(1, 1).cell(0, 0).text = "cell text"
    d.sections[0].header.paragraphs[0].text = "page header"
    p = tmp_path / "a.docx"
    d.save(p)
    out, _ = roundtrip(p)
    n = docx.Document(out)
    assert [q.text for q in n.paragraphs] == ["THE TITLE", "SOME BOLD WORDS"] and n.paragraphs[0].style.name == "Heading 1"
    assert [(r.text, r.bold) for r in n.paragraphs[1].runs] == [("SOME ", None), ("BOLD", True), (" WORDS", None)]
    assert n.tables[0].cell(0, 0).text == "CELL TEXT" and n.sections[0].header.paragraphs[0].text == "PAGE HEADER"


def test_pptx(tmp_path):
    pptx = pytest.importorskip("pptx")
    d = pptx.Presentation()
    s = d.slides.add_slide(d.slide_layouts[1])
    s.shapes.title.text = "Slide title"
    s.placeholders[1].text = "first point\nsecond point"
    s.notes_slide.notes_text_frame.text = "speaker notes"
    p = tmp_path / "a.pptx"
    d.save(p)
    out, h = roundtrip(p)
    s = pptx.Presentation(out).slides[0]
    assert s.shapes.title.text == "SLIDE TITLE" and s.placeholders[1].text == "FIRST POINT\nSECOND POINT"
    assert s.notes_slide.notes_text_frame.text == "SPEAKER NOTES" and h.paragraphs[0].page == 1


def test_xlsx_keeps_tables_and_formulas_valid(tmp_path):
    xl = pytest.importorskip("openpyxl")
    from openpyxl.worksheet.table import Table
    wb = xl.Workbook()
    ws = wb.active
    for row in (["Name", "Status"], ["blue car", "done now"], ["red car", "open yet"]):
        ws.append(row)
    ws["D1"], ws["E1"] = "free text", '=IF(B2="done now",1,0)'
    ws.add_table(Table(displayName="T1", ref="A1:B3"))
    p = tmp_path / "a.xlsx"
    wb.save(p)
    out, h = roundtrip(p)
    w = xl.load_workbook(out).active
    assert [c.value for c in w[1]][:4] == ["Name", "Status", None, "FREE TEXT"] and w["A2"].value == "BLUE CAR"
    assert w["B2"].value == "done now" and w["E1"].value == '=IF(B2="done now",1,0)'
    assert {q["type"] for q in h.issues} == {"celula_preservada"}


def test_odt(tmp_path):
    p = tmp_path / "a.odt"
    ns = 'xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0"'
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("mimetype", "application/vnd.oasis.opendocument.text", zipfile.ZIP_STORED)
        z.writestr("content.xml", f'<office:document-content {ns}><office:body><office:text><text:h>Main head</text:h><text:p>go <text:span text:style-name="B">bold</text:span><text:tab/>after tab</text:p></office:text></office:body></office:document-content>')
        z.writestr("styles.xml", f"<office:document-styles {ns}/>")
    out, _ = roundtrip(p)
    c = zipfile.ZipFile(out).read("content.xml").decode()
    assert '<text:h>MAIN HEAD</text:h>' in c and 'GO <text:span text:style-name="B">BOLD</text:span><text:tab/>AFTER TAB' in c


def test_srt_joins_sentence_and_redistributes(tmp_path):
    src = "1\n00:00:01,000 --> 00:00:02,000\n<i>this sentence is\nsplit across</i>\n\n2\n00:00:02,100 --> 00:00:03,000\ntwo different cues.\n\n3\n00:00:04,000 --> 00:00:05,000\n- Hello there\n- Good morning\n"
    p = tmp_path / "a.srt"
    p.write_text(src)
    out, h = roundtrip(p)
    got = out.read_text()
    assert h.paragraphs[0].text == "this sentence is split across two different cues."
    assert "<i>THIS SENTENCE IS SPLIT ACROSS</i>" in got and "\nTWO DIFFERENT CUES." in got and "- HELLO THERE\n- GOOD MORNING" in got
    assert [q for q in got.split("\n") if "-->" in q] == [q for q in src.split("\n") if "-->" in q]


def test_txt_rewraps_and_keeps_blank_lines(tmp_path):
    a = "This is a long hard wrapped paragraph that goes on\nand on for more than a single line of plain text\nuntil it ends."
    out, h = text_case(tmp_path, "a.txt", f"Title\n\n{a}\n\n\nshort line\nother line\n")
    assert h.paragraphs[1].text == a.replace("\n", " ") and out == f"TITLE\n\n{a.upper()}\n\n\nSHORT LINE\nOTHER LINE\n"


def test_csv_skips_identifiers(tmp_path):
    out, _ = text_case(tmp_path, "a.csv", 'id;note;url\nab_12;"hello; big ""world""";https://a.io\n')
    assert out.splitlines()[1] == 'ab_12;"HELLO; BIG ""WORLD""";https://a.io'


def test_json(tmp_path):
    src = {"id": "some words", "home": {"title": "Hello {name}", "n": 3, "list": ["two words", "https://a.io"], "p": "{n, plural, one {x} other {y}}"}}
    out, h = text_case(tmp_path, "a.json", json.dumps(src, indent=4))
    got = json.loads(out)
    assert got["id"] == "some words" and got["home"]["list"] == ["TWO WORDS", "https://a.io"] and got["home"]["n"] == 3
    assert got["home"]["p"] == src["home"]["p"] and h.issues[0]["type"] == "icu_preservado" and '\n    "id"' in out


def test_yaml_keeps_comments(tmp_path):
    out, _ = text_case(tmp_path, "a.yml", "# note\nen:\n  hello: \"good day\"  # greet\n  url: http://a.io\n")
    assert out == "# note\nen:\n  hello: \"GOOD DAY\"  # greet\n  url: http://a.io\n"


def test_po_only_fills_blanks_and_marks_fuzzy(tmp_path):
    out, _ = text_case(tmp_path, "a.po", 'msgid ""\nmsgstr "Language: en\\n"\n\nmsgid "good day"\nmsgstr ""\n\nmsgid "bye now"\nmsgstr "tchau"\n')
    assert 'msgstr "GOOD DAY"' in out and "#, fuzzy" in out and 'msgstr "tchau"' in out and "Language: pt_BR" in out


def test_properties(tmp_path):
    assert text_case(tmp_path, "a.properties", "# c\nmenu.open = Open the file\nx.path=/a/b\n")[0] == "# c\nmenu.open = OPEN THE FILE\nx.path=/a/b\n"


def test_xliff(tmp_path):
    src = ('<xliff version="1.2" xmlns="urn:oasis:names:tc:xliff:document:1.2"><file source-language="en"><body><trans-unit id="1"><source>click <g id="1">here</g></source></trans-unit>'
           '<trans-unit id="2"><source>old one</source><target>feito</target></trans-unit></body></file></xliff>')
    out, _ = text_case(tmp_path, "a.xlf", src)
    assert '>CLICK <g id="1">HERE</g></target>' in out and "<target>feito</target>" in out and 'target-language="pt-BR"' in out and "<source>click" in out


def test_xml_entities_are_not_expanded(tmp_path):
    p = tmp_path / "a.xlf"
    p.write_text('<!DOCTYPE x [<!ENTITY e SYSTEM "file:///etc/hostname">]><xliff version="1.2"><file><body><trans-unit id="1"><source>hello &e; there</source></trans-unit></body></file></xliff>')
    h = open_handler(p, CFG)
    assert all("hello" in q.text or "there" in q.text for q in h.extract())
    host = open("/etc/hostname").read().strip()
    assert not any(host in q.text for q in h.paragraphs)


def test_image_requires_ocr_or_works(tmp_path):
    from translate_anything.formats.pdf import ocr
    if ocr.available():
        pytest.skip("coberto pelo teste no Kaggle")
    p = tmp_path / "a.png"
    p.write_bytes(b"x")
    with pytest.raises(RuntimeError):
        open_handler(p, CFG).extract()


def test_every_registered_format_has_a_handler():
    from translate_anything.formats import handler_class
    assert all(handler_class(e).label for e in REGISTRY)


def test_one_bad_file_does_not_stop_the_batch(tmp_path, monkeypatch):
    import translate_anything.pipeline as pl

    class FakeEngine:
        device, replicas, compute_type, batch, peak_vram, stats = "cpu", 1, "int8", 1, 0, __import__("collections").Counter()

        def __init__(self, *a, **k): ...

    class FakeTranslator:
        issues = []

        def __init__(self, *a): ...

        def translate(self, ps):
            return {p.id: [r.model_copy(update={"text": r.text.upper()}) for r in p.runs] for p in ps}

    monkeypatch.setattr(pl, "Engine", FakeEngine)
    monkeypatch.setattr(pl, "DocumentTranslator", FakeTranslator)
    (tmp_path / "f0.bin").write_text("hello there")
    (tmp_path / "f1.bin").write_text("{broken")
    cfg = JobConfig(files=[JobFile(stored="f0.bin", ext=".txt"), JobFile(stored="f1.bin", ext=".json")])
    r = pl.run(cfg, tmp_path, tmp_path, tmp_path / "o")
    assert [e["status"] for e in r["arquivos"]] == ["ok", "erro"] and (tmp_path / "o" / "f0.bin.out.txt").read_text() == "HELLO THERE"


def test_markdown_admonition_survives(tmp_path):
    out, _ = text_case(tmp_path, "a.md", "> [!TIP]\n> Start with a baseline.\n> It helps.\n")
    assert out == "> [!TIP]\n> START WITH A BASELINE. IT HELPS.\n"


def test_csv_machine_header_is_kept(tmp_path):
    out, _ = text_case(tmp_path, "a.csv", "id,review\n1,good thing\n")
    assert out == "id,review\n1,GOOD THING\n"


def test_srt_keeps_final_newline(tmp_path):
    src = "1\n00:00:01,000 --> 00:00:02,000\nhello there.\n"
    assert text_case(tmp_path, "a.srt", src, str)[0] == src
