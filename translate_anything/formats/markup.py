"""HTML, XHTML, EPUB, XLIFF e OpenDocument (ODT, ODP, ODS)."""
from __future__ import annotations

import copy
import posixpath
import re

from lxml import etree, html

from translate_anything.formats.base import Done, Handler, open_zip, read_text, rewrite_zip, translatable
from translate_anything.formats.inline import InlineRewriter, Rules, local

HTML_RULES = Rules(
    inline={"a", "abbr", "acronym", "b", "bdi", "bdo", "big", "cite", "del", "dfn", "em", "font", "i", "ins", "label", "mark",
            "q", "s", "small", "span", "strike", "strong", "sub", "sup", "time", "tt", "u"},
    opaque={"img", "code", "kbd", "samp", "var", "svg", "math", "input", "wbr", "picture", "audio", "video", "object", "canvas"},
    skip={"script", "style", "pre", "textarea", "template", "noscript", "head"},
    link={"a"}, note={"sup"})
ATTRIBUTES = ("alt", "title", "placeholder", "aria-label")
ODF_RULES = Rules(inline={"span", "a"}, opaque={"s", "note", "frame", "bookmark", "bookmark-start", "bookmark-end", "annotation",
                                               "annotation-end", "page-number", "soft-page-break", "sequence", "reference-mark"},
                  skip={"tracked-changes"}, link={"a"}, preserve_space=True)
XLIFF_RULES = Rules(inline={"g", "mrk", "pc"}, opaque={"x", "bx", "ex", "ph", "bpt", "ept", "it", "sc", "ec"}, skip=set(), preserve_space=True)


def xml_parser() -> etree.XMLParser:
    """Sem entidades externas nem rede: os arquivos de entrada não são confiáveis."""
    return etree.XMLParser(resolve_entities=False, no_network=True, load_dtd=False, huge_tree=False, recover=False)


def dump_xml(root) -> bytes:
    tree = root.getroottree()
    return etree.tostring(tree, xml_declaration=True, encoding="UTF-8", standalone=tree.docinfo.standalone)


class AttributeSlots:
    """Textos que ficam em atributos (alt, title...) ou em nós simples."""

    def __init__(self, h: Handler) -> None:
        self.h, self.slots = h, []

    def attributes(self, root, loc: int) -> None:
        for el in root.iter(etree.Element):
            for a in ATTRIBUTES:
                v = el.get(a)
                if v and translatable(v):
                    self.slots.append((el, a, self.h.add_text(v, loc)))
            if local(el) == "meta" and (el.get("name") or el.get("property") or "").lower() in (
                    "description", "og:title", "og:description", "twitter:title", "twitter:description") and translatable(el.get("content") or ""):
                self.slots.append((el, "content", self.h.add_text(el.get("content"), loc)))

    def node(self, el, loc: int) -> None:
        if el is not None and el.text and translatable(el.text):
            self.slots.append((el, None, self.h.add_text(el.text, loc)))

    def apply(self, done: Done) -> None:
        for el, attr, pid in self.slots:
            text = "".join(r.text for r in done.get(pid, []))
            if text.strip():
                if attr:
                    el.set(attr, text)
                else:
                    el.text = text


def scan_html(h: Handler, root, loc: int, rw: InlineRewriter, slots: AttributeSlots) -> None:
    for t in root.iter():
        if local(t) == "title" and t.getparent() is not None and local(t.getparent()) == "head":
            slots.node(t, loc)
    slots.attributes(root, loc)
    bodies = [e for e in root.iter() if local(e) == "body"] or [root]
    for b in bodies:
        rw.scan(b, loc)


class HtmlHandler(Handler):
    label = "HTML"

    def extract(self):
        text, _, _ = read_text(self.path)
        self.fragment = not re.search(r"<(?:html|body|!doctype)", text[:5000], re.I)
        text = re.sub(r"^\s*<\?xml[^>]*\?>", "", text)
        parser = html.HTMLParser(no_network=True)
        self.root = html.fragment_fromstring(text, create_parent="div", parser=parser) if self.fragment else html.document_fromstring(text, parser=parser)
        self.rw, self.slots = InlineRewriter(self, HTML_RULES), AttributeSlots(self)
        scan_html(self, self.root, 1, self.rw, self.slots)
        return self.paragraphs

    def rebuild(self, done, out):
        self.slots.apply(done)
        self.rw.apply(done)
        if self.fragment:
            s = html.tostring(self.root, encoding="unicode")
            s = s[s.index(">") + 1:s.rindex("</div>")]
        else:
            if self.root.get("lang"):
                self.root.set("lang", self.locale)
            for m in self.root.iter("meta"):
                if m.get("charset"):
                    m.set("charset", "utf-8")
                elif (m.get("http-equiv") or "").lower() == "content-type":
                    m.set("content", "text/html; charset=utf-8")
            s = html.tostring(self.root, encoding="unicode", doctype=self.root.getroottree().docinfo.doctype or None)
        out.write_text(s, encoding="utf-8")


class EpubHandler(Handler):
    label = "EPUB"
    unit = "capítulo"

    def extract(self):
        self.trees = {}
        self.rw, self.slots = InlineRewriter(self, HTML_RULES), AttributeSlots(self)
        with open_zip(self.path) as z:
            names = set(z.namelist())
            if "META-INF/encryption.xml" in names and b"http://www.idpf.org/2008/embedding" not in z.read("META-INF/encryption.xml"):
                raise ValueError("EPUB protegido por DRM")
            box = etree.fromstring(z.read("META-INF/container.xml"), xml_parser())
            opf_name = next(e.get("full-path") for e in box.iter() if local(e) == "rootfile")
            opf = etree.fromstring(z.read(opf_name), xml_parser())
            self.trees[opf_name] = opf
            base = posixpath.dirname(opf_name)
            items = {e.get("id"): e for e in opf.iter() if local(e) == "item"}
            order = [e.get("idref") for e in opf.iter() if local(e) == "itemref"]
            order += [i for i in items if i not in order]
            for loc, i in enumerate(order, 1):
                it = items.get(i)
                if it is None:
                    continue
                name = posixpath.normpath(posixpath.join(base, it.get("href", "").split("#")[0].replace("%20", " ")))
                if name not in names or it.get("media-type") not in ("application/xhtml+xml", "application/x-dtbncx+xml"):
                    continue
                try:
                    root = etree.fromstring(z.read(name), xml_parser())
                except etree.XMLSyntaxError:  # entidades HTML (&nbsp;) sem DTD
                    text = z.read(name).decode("utf-8", "replace")
                    text = re.sub(r"&(?!(?:amp|lt|gt|quot|apos|#\w+);)(\w+);", lambda m: html.fromstring(f"<p>&{m[1]};</p>").text or "", text)
                    root = etree.fromstring(text.encode(), etree.XMLParser(resolve_entities=False, no_network=True, recover=True))
                    self.issues.append({"type": "xhtml_reparado", "page": loc, "arquivo": name})
                self.trees[name] = root
                if local(root) == "ncx":
                    for t in root.iter():
                        if local(t) == "text":
                            self.slots.node(t, loc)
                else:
                    scan_html(self, root, loc, self.rw, self.slots)
            for e in opf.iter():
                if local(e) in ("title", "description"):
                    self.slots.node(e, 1)
                elif local(e) == "language":
                    e.text = self.locale
        return self.paragraphs

    def rebuild(self, done, out):
        self.slots.apply(done)
        self.rw.apply(done)
        for root in self.trees.values():
            for a in ("lang", "{http://www.w3.org/XML/1998/namespace}lang"):
                if root.get(a):
                    root.set(a, self.locale)
        rewrite_zip(self.path, out, {n: dump_xml(r) for n, r in self.trees.items()})


class OdfHandler(Handler):
    label = "OpenDocument"

    def extract(self):
        self.trees, self.rw = {}, InlineRewriter(self, ODF_RULES)
        with open_zip(self.path) as z:
            for name in ("content.xml", "styles.xml"):
                root = etree.fromstring(z.read(name), xml_parser())
                self.trees[name] = root
                loc = 1
                for el in root.iter():
                    tag = local(el)
                    if tag in ("table", "page") and name == "content.xml":
                        loc += 1
                    if tag in ("p", "h") and "text:1.0" in str(el.tag) and not any(local(a) == "tracked-changes" for a in el.iterancestors()):
                        self.rw.scan(el, max(1, loc - 1))
        return self.paragraphs

    def rebuild(self, done, out):
        self.rw.apply(done)
        rewrite_zip(self.path, out, {n: dump_xml(r) for n, r in self.trees.items()})


class XliffHandler(Handler):
    label = "XLIFF"

    def extract(self):
        self.root = etree.fromstring(self.path.read_bytes(), xml_parser())
        self.rw = InlineRewriter(self, XLIFF_RULES)
        for src in [e for e in self.root.iter() if local(e) == "source"]:
            unit = src.getparent()
            if unit.get("translate") == "no" or (unit.getparent() is not None and unit.getparent().get("translate") == "no"):
                continue
            tgt = next((c for c in unit if local(c) == "target"), None)
            if tgt is not None and "".join(tgt.itertext()).strip():
                continue  # respeita o que já foi traduzido por alguém
            if tgt is not None:
                unit.remove(tgt)
            tgt = copy.deepcopy(src)
            ns = etree.QName(src).namespace
            tgt.tag = f"{{{ns}}}target" if ns else "target"
            src.addnext(tgt)
            if local(self.root) == "xliff" and (self.root.get("version") or "").startswith("1"):
                tgt.set("state", "needs-review-translation")
            self.rw.scan(tgt, 1)
        return self.paragraphs

    def rebuild(self, done, out):
        self.rw.apply(done)
        for f in self.root.iter():
            if local(f) == "file" and (self.root.get("version") or "").startswith("1"):
                f.set("target-language", self.locale)
        if (self.root.get("version") or "").startswith("2"):
            self.root.set("trgLang", self.locale)
        out.write_bytes(dump_xml(self.root))
