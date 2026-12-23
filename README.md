<div align="center">

# translate-anything

**Neural translation for whole documents, without losing the formatting.**

A 991-page PDF in about 5 minutes, on Kaggle's free GPU. No LLM, no paid API.

[![ci](https://github.com/teuzowebdeveloper9/translate-anything/actions/workflows/ci.yml/badge.svg)](https://github.com/teuzowebdeveloper9/translate-anything/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.11%2B-3776AB)
![extensions](https://img.shields.io/badge/file%20extensions-34-0b7285)
![languages](https://img.shields.io/badge/language%20pairs-9-2b8a3e)
[![license](https://img.shields.io/badge/license-AGPL--3.0-c2571a)](LICENSE)

[Proof](#the-proof) · [Quick start](#quick-start) · [CLI](#cli) · [Formats](#formats) · [How it works](#how-it-works) · [Numbers](#numbers) · [Limitations](#limitations)

</div>

---

Translating the text of a document is the easy part. The hard part is giving back **the same document**: bold on the right word, links that still work, formulas untouched, tables in place, code without a single changed comma.

`translate-anything` treats that as an engineering problem. A dedicated translation model (OPUS-MT) does the one thing it is good at, and everything around it extracts, protects, verifies and rebuilds.

```bash
translate-anything translate book.pdf slides.pptx subtitles.srt ./docs -o translated/
```

## The proof

An excerpt from a real PDF, before and after. Italics, font size, indentation, alignment and the signature line are kept, and the text is still selectable and searchable.

| Original (English) | Translated (Portuguese) |
|:---:|:---:|
| ![Original excerpt in English, in italics](docs/pdf-original.png) | ![The same excerpt in Portuguese, with the same font and italics](docs/pdf-translated.png) |

Portuguese takes more room than English. The paragraph gained a line, and instead of overflowing its box the system tightened the leading. (The dash in the signature, which became a hyphen in this capture, has since been fixed.)

<details>
<summary>A document with colored headings, a list, a link, inline code and a diagram stored as an image</summary>

![PDF page and diagram, original on the left and translation on the right](docs/example.png)

Sources in [`examples/source`](examples/source), results in [`examples/pt`](examples/pt). The diagram is a PNG: its text was read with OCR, covered and rewritten.
</details>

The same goes for Markdown, with the syntax intact:

```diff
- Before writing code, **define how you will measure success** and read the [evaluation guide](https://example.com/eval).
+ Antes de escrever o código, **defina como você medirá o sucesso** e lerá o [guia de avaliação](https://example.com/eval).
```

## Quick start

**1. Install**

```bash
sudo apt install fonts-liberation     # fonts used to typeset PDFs
pipx install git+https://github.com/teuzowebdeveloper9/translate-anything
```

**2. Connect to Kaggle** (free)

Create a token at [kaggle.com/settings](https://www.kaggle.com/settings) and put it in a `.env` file in the folder where you run the command. [`.env.example`](.env.example) is the template:

```bash
curl -o .env https://raw.githubusercontent.com/teuzowebdeveloper9/translate-anything/main/.env.example
```

```ini
KAGGLE_API_TOKEN=your-token
```

A legacy `KAGGLE_USERNAME` + `KAGGLE_KEY` pair works too. The lookup order is environment variables, then `.env`, then `~/.kaggle/`. The account needs a verified phone number to use GPUs and internet access in notebooks.

```bash
translate-anything doctor      # confirms the credential and where it came from
```

**3. Translate**

```bash
translate-anything translate article.pdf       # writes article.pt.pdf next to the original
```

The first run takes a few extra minutes: the model is converted once in your account and reused afterwards.

## CLI

| Command | What it does |
|---|---|
| `translate` | translates files and whole folders in a single batch |
| `inspect` | shows what would be translated, **without uploading anything** |
| `formats` · `languages` | lists formats and language pairs |
| `doctor` | checks credential, GPU quota and fonts |
| `clean` | deletes from your Kaggle account what the tool created |

```bash
# a whole folder, keeping its subfolder structure
translate-anything translate ./docs -o ./docs-pt

# just a few pages, to judge the result before the whole book
translate-anything translate book.pdf --pages 1-10,42

# another language pair
translate-anything translate manual.docx -s en -t es

# run the model on your own CPU (good for small or confidential files)
translate-anything translate notes.md --backend local

# check the extracted segments
translate-anything inspect site.html --show 5
```

<details>
<summary>All <code>translate</code> options</summary>

| Option | Default | Effect |
|---|---|---|
| `-s`, `--source` / `-t`, `--target` | `en` / `pt` | languages |
| `-o`, `--output` | next to the original | file (single input) or folder |
| `--backend` | `kaggle` | `local` runs on this machine's CPU |
| `--pages` | all | PDF only |
| `--no-image-text` | off | leaves text inside PDF figures alone |
| `--force` | off | replaces existing outputs |
| `--no-report` | off | skips the `.report.md` file |
| `--compute-type` | `float16` | `int8_float16` uses less VRAM |
| `--batch-size` / `--beam-size` | 32 / 4 | the batch adapts to the available VRAM |
| `--benchmark` | off | measures FP16 against INT8 on your document |
| `--max-sessions` | 5 | chained sessions for long jobs |

</details>

Every translation comes with a `.report.md` listing what stayed in the original language and why.

## Formats

| Type | Extensions | What is kept |
|---|---|---|
| **PDF** | `.pdf` | position, styles, images, tables, formulas, links, bookmarks; OCR on scanned pages |
| **Word** | `.docx` `.docm` | styles, tables, headers, notes, comments, hyperlinks |
| **PowerPoint** | `.pptx` `.pptm` | layout, speaker notes, charts, SmartArt |
| **Excel** | `.xlsx` `.xlsm` | formulas, tables and any text used by formulas stay untouched |
| **OpenDocument** | `.odt` `.odp` `.ods` | styles and structure |
| **E-book** | `.epub` | chapters, table of contents, metadata, images (no DRM) |
| **Web** | `.html` `.htm` `.xhtml` | tags, attributes, scripts; translates `alt`, `title` and metadata; honors `translate="no"` |
| **Markdown** | `.md` `.markdown` | code blocks, tables, links, math, admonitions, front matter |
| **Jupyter** | `.ipynb` | only text cells change |
| **Subtitles** | `.srt` `.vtt` | timings; joins sentences split across cues, translates them whole and redistributes them |
| **Localization** | `.json` `.yaml` `.yml` `.po` `.pot` `.xlf` `.xliff` `.properties` | keys, comments and placeholders (`{name}`, `%s`, `${x}`); existing PO and XLIFF translations are left alone |
| **Data and text** | `.csv` `.tsv` `.txt` | delimiters, identifiers, line breaks |
| **Images** | `.png` `.jpg` `.jpeg` `.webp` | OCR and rewriting over the original background |

Got a `.doc`, `.ppt`, `.xls`, `.rtf` or `.mobi`? Convert it to the modern equivalent first.

**Languages:** English → Portuguese (BR), Spanish, French, Italian and German; and Portuguese, Spanish, French and German → English. English → Portuguese is the most tested pair and the only one with a technical glossary. The others have only had a smoke test.

## How it works

```mermaid
flowchart LR
    subgraph L["Your machine"]
        A[CLI] --> B["Private dataset<br/>files with neutral names"]
        H["Translated document<br/>+ report"]
    end
    subgraph K["Kaggle · 2× T4"]
        C["Extraction<br/>one adapter per format"] --> D["Segmentation<br/>and protection"]
        D --> E["OPUS-MT<br/>CTranslate2 FP16"]
        E --> F{"Verification"}
        F -- "failed" --> D
        F -- "ok" --> G["Style projection<br/>and rebuild"]
        E <--> S[("SQLite<br/>cache")]
    end
    B --> C
    G --> H
```

Every format becomes the same representation: paragraphs made of styled runs. The engine does not know whether it is translating a PDF or a subtitle file, so each improvement benefits all of them.

### 1. Extraction

Each format implements two methods, `extract` and `rebuild`. In structured formats only text nodes are touched; the rest of the file is carried over.

PDF is the hard case, because it stores no paragraphs, only letters at coordinates. Spacing is not enough to find where a paragraph ends: in a book index it is the same as in body text. The criterion used here is a different one: **would the next word have fit on the previous line?** If it would and was not placed there, a new paragraph started.

### 2. Protection

URLs, code, formulas, placeholders and characters outside the model's vocabulary become markers (`XQ1`, `XQ2`...) that it copies unchanged. Text is split into sentences with PySBD, within the token limit.

### 3. Verified translation

A translation model fails silently, so every sentence is checked:

| Check | Catches |
|---|---|
| every marker present exactly once | lost code or formulas |
| same numbers on both sides | `1,000` becoming `100` (`1.000` is accepted) |
| length ratio | truncated or invented sentences |
| repeated sequences | a model stuck in a loop |
| glossary | *prompt* translated as "alert" |

Sentences that fail are redone under tighter constraints. If the protected content still does not survive, the segment **stays in the original language and goes into the report**. Untranslated text is visible; corrupted text is not.

### 4. Style projection

Word order changes between languages: in *"a **temperature sensor**"*, the bold has to move to *"um **sensor de temperatura**"*. The position is searched for in three steps:

1. the span appears unchanged in the translation (names, numbers, "Table 3-2");
2. the span, translated on its own, appears in the sentence;
3. the model's own cross-attention points to the words.

### 5. PDF reconstruction

Only the glyphs of the text are erased. Images, backgrounds and drawings stay. The translation is typeset in the same area: leading is tightened first, the font shrinks only if needed, and **text is never cut**. Formulas are vector clips of the original page. Finally, each page is rendered and compared with the original to find overlaps, text off the page or changes where there should be none.

### 6. Execution

- **The model is converted once**, in a CPU-only notebook that uses no GPU quota.
- **All files go in the same batch**, to fill the GPU and reuse repeated sentences.
- **The batch size grows** while there is spare VRAM and halves if memory runs out.
- **Every translated chunk is saved.** The job stops by itself before the Kaggle session limit and continues in the next session.

## Design decisions

| Decision | Why |
|---|---|
| Dedicated NMT instead of an LLM | no cost, reproducible output, thousands of tokens per second on a free GPU and no unrequested "improvements" to the text. The price is less fluency in idiomatic passages |
| CTranslate2 FP16 | INT8 was 52% faster but changed 16 of 84 sentences in the sample. Translation takes seconds, so it is not worth it |
| PDF figures are all or nothing | a chart with half its labels replaced is more confusing than one in English |
| Model revision pinned by commit | the same command gives the same result tomorrow |
| Editing Office XML directly | high-level libraries can drop what they do not understand |

## Numbers

Measured on Kaggle (2× T4) with a 991-page technical book, 161 of whose pages contain images:

| Metric | Value |
|---|---|
| Words | 167k |
| Total processing time | **5 min 26 s** |
| Translation only | 55 s (about 6,700 tokens/s) |
| Sentences redone by verification | 1,013 of 13,637 translated |
| Segments kept in the original for safety | 1 |
| Links lost | 0 (if alignment fails, the link goes to the proportional position) |
| Pages with overlapping or cut text | 0 (automated check) |
| Peak memory | 1.3 GB of RAM · 761 MB of VRAM per GPU |

Including Kaggle's queue, setup and transfers, the wait was about 7 minutes. The free quota on the account used is 30 GPU hours per week.

There is no quality score here (BLEU, COMET), because no reference translation of that book exists. On FLORES-101, the [model card](https://huggingface.co/Helsinki-NLP/opus-mt-tc-big-en-pt) reports BLEU 50.4 for English → Portuguese.

## Privacy

- Your files go to a **private** dataset in **your** Kaggle account, under neutral names (`f0.bin`). The original file name never leaves your machine.
- The credential goes only to the official Kaggle library, `.env` is git-ignored, and every upload goes through a check that blocks files that look like keys.
- Files **stay** in your Kaggle account until you run `translate-anything clean`.
- For confidential material, use `--backend local`.

## Customizing

**Terminology:** edit [`glossaries/en-pt.json`](translate_anything/glossaries/en-pt.json), or create a `source-target.json` file for another pair.

```json
"benchmark": {"use": "benchmark", "plural": "benchmarks", "accept": ["benchmark"]}
```

**New format:** implement `extract` and `rebuild` in `translate_anything/formats/` and register the extension in `formats/__init__.py`. Segmentation, protection, verification, caching and styles come for free.

**New language:** add an OPUS-MT model to `LANGUAGE_PAIRS` in `config.py`.

```
translate_anything/
├── cli.py            commands
├── pipeline.py       batch: extract, translate, rebuild, report
├── core/             segmentation, translation, verification, cache
├── formats/          one adapter per format
│   └── pdf/          parser, layout, OCR, typesetting, validation
├── kaggle/           upload, notebooks, monitoring, resuming
└── glossaries/       terminology per language pair
```

```bash
git clone https://github.com/teuzowebdeveloper9/translate-anything && cd translate-anything
pip install -e '.[dev]' && pytest
```

The tests need no GPU and no model. The first run downloads the Noto fonts.

## Limitations

- **This is machine translation.** Idioms sometimes come out literally (*vanilla decoder* once became "decodificador de baunilha", as in the flavor). Review before publishing.
- **Fonts in PDFs:** text in Times, Arial and Courier (or Liberation) keeps its look. Other fonts are replaced by the closest match (serif, sans or monospaced), because PDFs usually embed only the letters they use and the accented ones would be missing.
- **Code and monospaced text** in PDFs stay in the original language, on purpose.
- **Dense figures** and handwritten, rotated or photo-overlaid text are not translated. In the book above, most figures stayed in English.
- **Titles of cited papers** that are quoted and linked stay in the original language.
- **PowerPoint and Excel:** translated text may outgrow its box or column. Check the visual result.
- ICU plurals in JSON and YAML are kept and listed in the report, untranslated.

## Copyright

Translate what is yours, what is in the public domain or licensed for it, or for personal study where your country's law allows it. A translation of a protected work is a derivative work: do not redistribute it without permission.

## License

[AGPL-3.0](LICENSE), like PyMuPDF. The OPUS-MT models come from the University of Helsinki, under CC-BY 4.0 or Apache 2.0 depending on the pair (`translate-anything languages`).
