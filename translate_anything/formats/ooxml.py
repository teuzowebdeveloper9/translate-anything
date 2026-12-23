"""Microsoft Office: DOCX, PPTX e XLSX, direto no XML para não perder nada que não seja texto."""
from __future__ import annotations

import copy
import re

from lxml import etree

from translate_anything.formats.base import Done, Handler, keep_edges, open_zip, rewrite_zip, run, translatable
from translate_anything.formats.markup import dump_xml, xml_parser

SPACE = "{http://www.w3.org/XML/1998/namespace}space"
FLOATING = {"proofErr", "bookmarkStart", "bookmarkEnd", "lastRenderedPageBreak", "commentRangeStart", "commentRangeEnd", "rPh", "phoneticPr"}
WRAPPERS = {"hyperlink", "ins", "smartTag"}


def tag(el) -> str:
    return etree.QName(el).localname if isinstance(el.tag, str) else "#"


class RunRewriter:
    """Parágrafos no modelo do Office: uma lista plana de runs `r` com propriedades `rPr` e texto `t`."""

    def __init__(self, h: Handler) -> None:
        self.h = h
        self.refs: list[tuple] = []  # (run original, invólucros)
        self.plan: list[tuple] = []  # (âncora, elementos a remover, pid, texto)

    @staticmethod
    def _plain(r) -> bool:
        kids = [tag(c) for c in r]
        return "t" in kids and all(k in ("rPr", "t", "lastRenderedPageBreak") for k in kids)

    def _wrapped(self, el) -> bool:
        return tag(el) in WRAPPERS and len(el) > 0 and all(
            tag(c) in FLOATING or (tag(c) == "r" and self._plain(c)) for c in el) and any(tag(c) == "r" for c in el)

    def scan(self, p, loc: int) -> None:
        cur: list = []  # (run do Office, invólucro ou None)
        top: list = []

        def flush() -> None:
            nonlocal cur, top
            runs = []
            for r, wrap in cur:
                text = "".join(t.text or "" for t in r if tag(t) == "t")
                if not text:
                    continue
                props = next((c for c in r if tag(c) == "rPr"), None)
                key = (etree.tostring(props, method="c14n") if props is not None else b"", id(wrap) if wrap is not None else 0)
                i = next((i for i, ref in enumerate(self.refs) if ref[2] == key), None) if wrap is not None or len(self.refs) < 5000 else None
                if i is None:
                    self.refs.append((r, wrap, key))
                    i = len(self.refs) - 1
                link = wrap is not None and tag(wrap) == "hyperlink" or (props is not None and any(tag(c) == "hlinkClick" for c in props))
                sup = props is not None and any(tag(c) == "vertAlign" and "superscript" in c.attrib.values() for c in props)
                runs.append(run(text, str(i), link=link, note=sup, emphasis=props is not None and any(tag(c) in ("b", "i", "u", "color", "highlight") for c in props) or bool(
                    props is not None and (props.get("b") == "1" or props.get("i") == "1"))))
            text = "".join(r.text for r in runs)
            if translatable(text):
                self.plan.append((top, self.h.add(runs, loc), text))
            cur, top = [], []

        for c in list(p):
            k = tag(c)
            if k == "r" and self._plain(c):
                cur.append((c, None))
                top.append(c)
            elif self._wrapped(c):
                cur += [(r, c) for r in c if tag(r) == "r"]
                top.append(c)
            elif k in FLOATING:
                continue
            else:
                flush()
                if k in ("hyperlink", "ins", "smartTag", "sdt", "sdtContent", "fldSimple"):
                    self.scan(c, loc)
        flush()

    def apply(self, done: Done) -> None:
        for top, pid, text in self.plan:
            runs = keep_edges(text, done.get(pid, []))
            if not runs:
                continue
            parent, at = top[0].getparent(), top[0].getparent().index(top[0])
            new, last = [], (None, None)
            for r in runs:
                src, wrap, _ = self.refs[int(r.style.ref or 0)]
                node = etree.Element(src.tag, src.attrib, nsmap=src.nsmap)
                for c in src:
                    if tag(c) == "rPr":
                        node.append(copy.deepcopy(c))
                t0 = next(c for c in src if tag(c) == "t")
                t = etree.SubElement(node, t0.tag)
                t.text = r.text
                if "drawingml" not in t0.tag:
                    t.set(SPACE, "preserve")
                if wrap is None:
                    new.append(node)
                    last = (None, None)
                elif last[0] is wrap:
                    last[1].append(node)
                else:
                    shell = etree.Element(wrap.tag, wrap.attrib, nsmap=wrap.nsmap)
                    shell.append(node)
                    new.append(shell)
                    last = (wrap, shell)
            for old in top:
                parent.remove(old)
            for i, n in enumerate(new):
                parent.insert(at + i, n)


class OoxmlHandler(Handler):
    def parts(self, names: list[str]) -> list[tuple[str, int]]:
        raise NotImplementedError

    def paragraph_elements(self, root):
        return [e for e in root.iter() if tag(e) == "p" and re.search(r"wordprocessingml|drawingml/2006/main|ooxml/(wordprocessingml|drawingml)", str(e.tag))]

    def extract(self):
        self.trees, self.rw = {}, RunRewriter(self)
        with open_zip(self.path) as z:
            for name, loc in self.parts(z.namelist()):
                root = etree.fromstring(z.read(name), xml_parser())
                self.trees[name] = root
                for p in self.paragraph_elements(root):
                    self.rw.scan(p, loc)
        return self.paragraphs

    def language(self, name: str, data: bytes) -> bytes:
        """Idioma do corretor ortográfico acompanha a tradução."""
        if name.endswith(".xml"):
            data = re.sub(rb'(<w:lang\b[^>]*?w:val=")[^"]*', rb"\g<1>" + self.locale.encode(), data)
            data = re.sub(rb'(<a:(?:rPr|endParaRPr|defRPr)\b[^>]*?\blang=")[^"]*', rb"\g<1>" + self.locale.encode(), data)
        return data

    def rebuild(self, done, out):
        self.rw.apply(done)
        rewrite_zip(self.path, out, {n: dump_xml(r) for n, r in self.trees.items()}, self.language)


class DocxHandler(OoxmlHandler):
    label = "Word"

    def parts(self, names):
        return [(n, 1) for n in names if re.fullmatch(
            r"word/(document|header\d*|footer\d*|footnotes|endnotes|comments|charts/chart\d+|diagrams/data\d+)\.xml", n)]


class PptxHandler(OoxmlHandler):
    label = "PowerPoint"
    unit = "slide"

    def parts(self, names):
        out = []
        for n in names:
            if m := re.fullmatch(r"ppt/(?:slides/slide|notesSlides/notesSlide|charts/chart|diagrams/data)(\d+)\.xml", n):
                out.append((n, int(m[1])))
        return sorted(out, key=lambda x: (x[1], x[0]))


class XlsxHandler(OoxmlHandler):
    label = "Excel"
    unit = "planilha"

    def parts(self, names):
        return [(n, 1) for n in names if re.fullmatch(r"xl/(sharedStrings|worksheets/sheet\d+|drawings/drawing\d+|charts/chart\d+)\.xml", n)]

    def extract(self):
        with open_zip(self.path) as z:
            tables = [etree.fromstring(z.read(n), xml_parser()) for n in z.namelist() if re.fullmatch(r"xl/tables/table\d+\.xml", n)]
            formulas = b" ".join(z.read(n) for n in z.namelist() if re.fullmatch(r"xl/worksheets/sheet\d+\.xml", n))
        # o Excel considera corrompida a tabela cujo cabeçalho difere do nome da coluna
        self.frozen = {e.get("name") for t in tables for e in t.iter() if tag(e) == "tableColumn"}
        # textos comparados em fórmulas, listas de validação e critérios não podem mudar
        for f in re.findall(rb"<(?:x14ac:)?(?:f|formula1|formula2|formula)\b[^>]*>([^<]*)<", formulas):
            for s in re.findall(r'"([^"]+)"', f.decode("utf-8", "replace").replace("&quot;", '"')):
                self.frozen |= {s, *(q.strip() for q in s.split(","))}
        return super().extract()

    def paragraph_elements(self, root):
        out = []
        for e in root.iter():
            if tag(e) in ("si", "is"):
                text = "".join(t.text or "" for t in e.iter() if tag(t) == "t" and tag(t.getparent()) != "rPh")
                if text in self.frozen:
                    self.issues.append({"type": "celula_preservada", "page": 1, "texto": text, "motivo": "usada em tabela ou fórmula"})
                    continue
                direct = [t for t in e if tag(t) == "t"]
                if direct and len(direct) == 1:  # texto simples: trata como um run sem propriedades
                    self.simple.append((direct[0], self.add_text(direct[0].text or "", 1))) if translatable(direct[0].text or "") else None
                else:
                    out.append(e)
            elif tag(e) == "p" and "drawingml" in str(e.tag):
                out.append(e)
        return out

    @property
    def simple(self) -> list:
        if not hasattr(self, "_simple"):
            self._simple = []
        return self._simple

    def rebuild(self, done, out):
        for t, pid in self.simple:
            runs = keep_edges(t.text, done.get(pid, []))
            if runs:
                t.text = "".join(r.text for r in runs)
                t.set(SPACE, "preserve")
        super().rebuild(done, out)
