"""Builds one sample document per format in examples/source/ (original content made for this project).

    pip install -e '.[dev]' && python examples/make_examples.py
"""
import json
import zipfile
from pathlib import Path

import cv2
import docx
import numpy as np
import openpyxl
import pptx
import pymupdf
from docx.shared import RGBColor

OUT = Path(__file__).resolve().parent / "source"
OUT.mkdir(exist_ok=True)

INTRO = "Every machine learning project starts with a question, not with a model."
(OUT / "guide.md").write_text(f"""# Shipping your first model

{INTRO} Before writing code, **define how you will measure success** and read the [evaluation guide](https://example.com/eval).

> [!TIP]
> Start with a simple baseline. It is surprisingly hard to beat.

## Checklist

1. Collect a small, *representative* dataset.
2. Run `python train.py --epochs 3` and check the logs.
3. Compare the results with the baseline.

| Metric | What it tells you |
|--------|-------------------|
| Latency | How long users wait for an answer |
| Accuracy | How often the answer is correct |

```python
# this comment stays in English
print("hello world")
```
""")
(OUT / "movie.srt").write_text("""1
00:00:01,000 --> 00:00:03,200
I have been looking for you

2
00:00:03,300 --> 00:00:05,000
since the day the lights went out.

3
00:00:06,000 --> 00:00:08,000
- Did anyone follow you?
- No, I came alone.

4
00:00:09,000 --> 00:00:11,000
<i>Nobody knew what would happen next.</i>
""")
(OUT / "app.json").write_text(json.dumps({"home": {"title": "Welcome back, {name}!", "cta": "Create a new project", "docs": "https://example.com/docs"},
                                          "errors": {"network": "Check your connection and try again.", "limit": "You have used %d of your credits."}}, indent=2) + "\n")
(OUT / "app.po").write_text('msgid ""\nmsgstr ""\n"Language: en\\n"\n"Content-Type: text/plain; charset=UTF-8\\n"\n\nmsgid "Save your changes before leaving."\nmsgstr ""\n\n'
                            'msgid "Delete file"\nmsgstr "Excluir arquivo"\n')
(OUT / "config.yaml").write_text('# interface text\nen:\n  greeting: "Good morning, %{user}"\n  help: Ask a question to get started  # home screen\n')
(OUT / "reviews.csv").write_text('id,review,score\nr_001,"The battery lasts all day, and it charges fast.",5\nr_002,The screen is too dark outdoors.,2\n')
(OUT / "letter.txt").write_text("""Dear neighbor,

The community garden opens again next Saturday, and we would love your
help preparing the soil. Bring gloves, water and anyone who enjoys
spending a morning outside.

See you there!
""")
(OUT / "page.html").write_text("""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Weather station</title><style>b{color:teal}</style></head>
<body><h1>Build a weather station</h1><p>You will need a <b>temperature sensor</b>, a small board and <a href="https://example.com/kit">our starter kit</a>.</p>
<ul><li>Connect the sensor to the board.</li><li>Run <code>station start</code>.</li></ul></body></html>
""")
(OUT / "lesson.ipynb").write_text(json.dumps({"cells": [
    {"cell_type": "markdown", "metadata": {}, "source": ["## Loading the data\n", "\n", "We use $n = 100$ samples to keep the example fast."]},
    {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": ["data = load('samples.csv')"]}],
    "metadata": {}, "nbformat": 4, "nbformat_minor": 4}, indent=1) + "\n")

d = docx.Document()
d.add_heading("Quarterly report", 0)
p = d.add_paragraph("Sales grew ")
r = p.add_run("eighteen percent")
r.bold, r.font.color.rgb = True, RGBColor(0xC0, 0x20, 0x20)
p.add_run(" this quarter, mostly because of the ")
p.add_run("new online store").italic = True
p.add_run(".")
for t in ("Hire two support analysts.", "Open the second warehouse."):
    d.add_paragraph(t, style="List Bullet")
t = d.add_table(2, 2, style="Light Grid Accent 1")
for c, v in zip((c for row in t.rows for c in row.cells), ("Region", "Result", "North", "Above the target")):
    c.text = v
d.save(OUT / "report.docx")

s = pptx.Presentation()
sl = s.slides.add_slide(s.slide_layouts[1])
sl.shapes.title.text = "Why backups matter"
sl.placeholders[1].text = "Hardware fails without warning\nPeople delete the wrong files\nRestoring is the real test"
sl.notes_slide.notes_text_frame.text = "Tell the story about the lost photos."
s.save(OUT / "slides.pptx")

wb = openpyxl.Workbook()
ws = wb.active
for row in (["Task", "Owner", "Days"], ["Write the user manual", "Ana", 4], ["Review the contract", "Leo", 2], ["Total", None, "=SUM(C2:C3)"]):
    ws.append(row)
wb.save(OUT / "plan.xlsx")

with zipfile.ZipFile(OUT / "story.epub", "w", zipfile.ZIP_DEFLATED) as z:
    z.writestr("mimetype", "application/epub+zip", zipfile.ZIP_STORED)
    z.writestr("META-INF/container.xml", '<?xml version="1.0"?><container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container"><rootfiles>'
               '<rootfile full-path="book.opf" media-type="application/oebps-package+xml"/></rootfiles></container>')
    z.writestr("book.opf", '<?xml version="1.0"?><package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="i"><metadata xmlns:dc="http://purl.org/dc/elements/1.1/">'
               '<dc:identifier id="i">demo</dc:identifier><dc:title>The lighthouse keeper</dc:title><dc:language>en</dc:language></metadata><manifest>'
               '<item id="c1" href="c1.xhtml" media-type="application/xhtml+xml"/><item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" properties="nav"/></manifest>'
               '<spine><itemref idref="c1"/></spine></package>')
    z.writestr("nav.xhtml", '<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops"><head><title>Contents</title></head><body><nav epub:type="toc"><ol>'
               '<li><a href="c1.xhtml">The storm</a></li></ol></nav></body></html>')
    z.writestr("c1.xhtml", '<html xmlns="http://www.w3.org/1999/xhtml"><head><title>The storm</title></head><body><h1>The storm</h1><p>The old keeper climbed the stairs <em>one last time</em>. '
               'The wind had been howling since noon, and the ships were still far from the harbor.</p></body></html>')

HTML = f"""<h1>Reading a chart</h1><p>{INTRO} The same is true for charts: <b>decide what you want to learn</b> before you look at the
colors. A good chart answers <i>one question</i> clearly, and it makes the answer easy to verify. When a chart tries to
answer five questions at once, readers usually remember none of them.</p><h2>Three habits</h2><ul><li>Read the axes before the lines.</li>
<li>Ask what is missing from the picture.</li><li>Check where the numbers come from, as explained in <a href="https://example.com">our data guide</a>.</li></ul>
<p>Use the command <code>plot --style clean</code> to remove the decoration that does not carry information.</p>"""
CSS = "body{font-family:serif;font-size:12.5px;line-height:1.65} h1{font-family:sans-serif;color:#0b5c74} h2{font-family:sans-serif;color:#c2571a} a{color:#c2002d} code{font-family:monospace}"
tmp = OUT / "chart.pdf"
w, story = pymupdf.DocumentWriter(str(tmp)), pymupdf.Story(HTML, user_css=CSS)
page = pymupdf.Rect(0, 0, 420, 595)
more = True
while more:
    dev = w.begin_page(page)
    more, _ = story.place(page + (48, 48, -48, -48))
    story.draw(dev)
    w.end_page()
w.close()

img = np.full((420, 900, 3), 255, np.uint8)
for x, label, color in ((50, "Collect data", (214, 234, 248)), (350, "Train the model", (209, 242, 235)), (650, "Measure results", (253, 235, 208))):
    cv2.rectangle(img, (x, 170), (x + 210, 270), color, -1)
    cv2.rectangle(img, (x, 170), (x + 210, 270), (60, 60, 60), 2)
doc = pymupdf.open()
pg = doc.new_page(width=900, height=420)
pg.insert_image(pg.rect, stream=cv2.imencode(".png", img)[1].tobytes())
pg.insert_text((250, 90), "How a project works", fontname="hebo", fontsize=38)
for x, label in ((50, "Collect data"), (350, "Train the model"), (650, "Measure results")):
    n = pymupdf.get_text_length(label, "helv", 22)
    pg.insert_text((x + 105 - n / 2, 227), label, fontname="helv", fontsize=22)
for x in (262, 562):
    pg.draw_line((x, 220), (x + 74, 220), width=3)
pg.get_pixmap(dpi=144).save(OUT / "diagram.png")
print(*sorted(f.name for f in OUT.iterdir()), sep="\n")
