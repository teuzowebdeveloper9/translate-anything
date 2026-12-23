"""Arquivos de localização e dados: JSON, YAML, PO/POT e .properties."""
from __future__ import annotations

import json
import re

from translate_anything.formats.base import Handler, keep_edges, read_text, translatable, write_text
from translate_anything.formats.text import is_token

SKIP_KEYS = {"id", "ids", "uuid", "url", "uri", "href", "src", "type", "slug", "class", "classname", "icon", "color", "version", "locale",
             "lang", "language", "code", "path", "file", "key", "email", "format", "$schema", "$ref", "image"}
ICU = re.compile(r"\{\s*\w+\s*,\s*(?:plural|select|selectordinal)\s*,")


class TreeHandler(Handler):
    """Percorre dicionários e listas; só valores que parecem linguagem natural são traduzidos."""

    unit = "item"

    def walk(self, node, key: str = "") -> None:
        items = node.items() if isinstance(node, dict) else enumerate(node) if isinstance(node, list) else ()
        for k, v in items:
            name = k if isinstance(k, str) else key
            if isinstance(v, (dict, list)):
                self.walk(v, name)
            elif isinstance(v, str) and translatable(v) and not is_token(v) and name.lower() not in SKIP_KEYS:
                if ICU.search(v):
                    self.issues.append({"type": "icu_preservado", "page": len(self.slots) + 1, "chave": str(k), "texto": v[:160]})
                    continue
                self.slots.append((node, k, self.add_text(v, len(self.slots) + 1)))

    def fill(self, done) -> None:
        for node, k, pid in self.slots:
            runs = keep_edges(str(node[k]), done.get(pid, []))
            if runs:
                node[k] = type(node[k])("".join(r.text for r in runs))


class JsonHandler(TreeHandler):
    label = "JSON"

    def extract(self):
        text, self.enc, self.eol = read_text(self.path)
        self.data, self.slots = json.loads(text), []
        m = re.search(r"^[\[{]\s*\n([ \t]+)", text)
        self.indent = (m[1] if "\t" in m[1] else len(m[1])) if m else None
        self.tail = "\n" if text.endswith("\n") else ""
        self.walk(self.data)
        return self.paragraphs

    def rebuild(self, done, out):
        self.fill(done)
        write_text(out, json.dumps(self.data, ensure_ascii=False, indent=self.indent) + self.tail, self.enc, self.eol)


class YamlHandler(TreeHandler):
    label = "YAML"

    def extract(self):
        from ruamel.yaml import YAML

        self.yaml = YAML()  # round-trip: mantém comentários, aspas e ordem; não instancia objetos
        self.yaml.preserve_quotes = True
        self.yaml.width = 4096
        text, self.enc, self.eol = read_text(self.path)
        self.docs, self.slots = list(self.yaml.load_all(text)), []
        for d in self.docs:
            self.walk(d)
        return self.paragraphs

    def rebuild(self, done, out):
        import io

        self.fill(done)
        buf = io.StringIO()
        self.yaml.dump_all(self.docs, buf)
        write_text(out, buf.getvalue(), self.enc, self.eol)


class PoHandler(Handler):
    label = "gettext"
    unit = "entrada"

    def extract(self):
        import polib

        self.po, self.slots = polib.pofile(str(self.path)), []
        for i, e in enumerate(self.po, 1):
            if e.obsolete or not translatable(e.msgid):
                continue
            if e.msgid_plural:
                if not any(e.msgstr_plural.values()):
                    self.slots.append((e, 0, self.add_text(e.msgid, i)))
                    self.slots.append((e, 1, self.add_text(e.msgid_plural, i)))
            elif not e.msgstr:  # não mexe no que já foi traduzido por alguém
                self.slots.append((e, None, self.add_text(e.msgid, i)))
        return self.paragraphs

    def rebuild(self, done, out):
        for e, n, pid in self.slots:
            src = e.msgid_plural if n else e.msgid
            text = "".join(r.text for r in keep_edges(src, done.get(pid, [])))
            if not text:
                continue
            if n is None:
                e.msgstr = text
            else:
                e.msgstr_plural[n] = text
            if "fuzzy" not in e.flags:
                e.flags.append("fuzzy")  # sinaliza tradução automática à espera de revisão
        self.po.metadata["Language"] = self.locale.replace("-", "_")
        self.po.metadata.setdefault("Content-Type", "text/plain; charset=UTF-8")
        self.po.metadata.setdefault("Plural-Forms", "nplurals=2; plural=(n > 1);" if self.cfg.target in ("pt", "fr") else "nplurals=2; plural=(n != 1);")
        self.po.save(str(out))


class PropertiesHandler(Handler):
    label = "Java properties"
    unit = "linha"

    def extract(self):
        text, self.enc, self.eol = read_text(self.path)
        self.lines, self.slots = text.split("\n"), []
        for i, ln in enumerate(self.lines):
            m = re.match(r"^(\s*[^#!\s][^=:]*?\s*[=:]\s*)(.+)$", ln)
            if not m or ln.endswith("\\") or (i and self.lines[i - 1].endswith("\\")):
                continue
            value = re.sub(r"\\u([0-9a-fA-F]{4})", lambda q: chr(int(q[1], 16)), m[2])
            if translatable(value) and not is_token(value):
                self.slots.append((i, m[1], value, self.add_text(value, i + 1)))
        return self.paragraphs

    def rebuild(self, done, out):
        for i, head, value, pid in self.slots:
            runs = keep_edges(value, done.get(pid, []))
            if runs:
                self.lines[i] = head + "".join(r.text for r in runs)
        write_text(out, "\n".join(self.lines), self.enc, self.eol)
