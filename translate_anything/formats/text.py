"""Plain text, subtitles (SRT, VTT) and tables (CSV, TSV)."""
from __future__ import annotations

import csv
import io
import re
import textwrap

from translate_anything.formats.base import Handler, keep_edges, read_text, translatable, write_text


class TxtHandler(Handler):
    label = "Text"

    def extract(self):
        text, self.enc, self.eol = read_text(self.path)
        self.parts: list[tuple] = []  # (literal,) or (pid, original, width, indent)
        for block in re.split(r"(\n[ \t]*(?:\n[ \t]*)+)", text):
            lines = block.split("\n")
            longest = max(map(len, lines))
            wrapped = len(lines) > 1 and longest >= 50 and all(len(q) > 0.6 * longest for q in lines[:-1]) \
                and not any(re.match(r"\s*(?:[-*•]|\d+[.)])\s", q) for q in lines[1:])
            if not translatable(block):
                self.parts.append((block,))
            elif wrapped:  # hard-wrapped paragraph: join, translate and wrap again at the same width
                indent = re.match(r"\s*", lines[0])[0], re.match(r"\s*", lines[1])[0]
                joined = " ".join(q.strip() for q in lines)
                self.parts.append((self.add_text(joined), joined, longest, indent))
            else:
                for i, q in enumerate(lines):
                    if i:
                        self.parts.append(("\n",))
                    self.parts.append((self.add_text(q), q, 0, None) if translatable(q) else (q,))
        return self.paragraphs

    def rebuild(self, done, out):
        buf = []
        for p in self.parts:
            if len(p) == 1:
                buf.append(p[0])
                continue
            pid, original, width, indent = p
            new = "".join(r.text for r in keep_edges(original, done.get(pid, []))) or original
            if width:
                new = textwrap.fill(new, width, initial_indent=indent[0], subsequent_indent=indent[1], break_long_words=False, break_on_hyphens=False)
            buf.append(new)
        write_text(out, "".join(buf), self.enc, self.eol)


TIMING = re.compile(r"^\s*(?:\d+:)?\d{1,2}:\d{2}[.,]\d{3}\s*-->\s*(?:\d+:)?\d{1,2}:\d{2}[.,]\d{3}")
CUE_TAG = re.compile(r"<[^>]+>|\{[^}]*\}")


class SubtitleHandler(Handler):
    """Subtitles: joins a sentence spread over several cues, translates it whole and redistributes it."""

    label = "Subtitles"
    unit = "cue"
    MAX_JOIN = 4
    WIDTH = 42

    def extract(self):
        text, self.enc, self.eol = read_text(self.path)
        self.blocks = re.split(r"(\n[ \t]*\n+)", text)
        cues = []
        for i, b in enumerate(self.blocks):
            lines = b.split("\n")
            t = next((k for k, q in enumerate(lines) if TIMING.match(q)), None)
            if t is None or not any(q.strip() for q in lines[t + 1:]):
                continue
            body = [q for q in lines[t + 1:] if q.strip()]
            dialogue = len(body) > 1 and all(re.match(r"\s*[-–]", q) for q in body)
            cues.append({"block": i, "head": lines[:t + 1], "body": body, "dialogue": dialogue,
                         "text": re.sub(r"\s+", " ", CUE_TAG.sub("", " ".join(body))).strip(),
                         "wrap": self._wrap(body)})
        self.groups = []
        cur: list[dict] = []
        for c in cues:
            if c["dialogue"]:
                if cur:
                    self.groups.append((cur, self._join(cur)))
                    cur = []
                self.groups.append(([c], [self.add_text(CUE_TAG.sub("", q), len(self.groups) + 1) for q in c["body"]]))
                continue
            cur.append(c)
            if re.search(r"[.!?…:♪\])\"”]\s*$", c["text"]) or len(cur) >= self.MAX_JOIN:
                self.groups.append((cur, self._join(cur)))
                cur = []
        if cur:
            self.groups.append((cur, self._join(cur)))
        return self.paragraphs

    @staticmethod
    def _wrap(body: list[str]) -> tuple[str, str]:
        """Italics/voice tags wrapping the whole cue are restored at the end."""
        s = "\n".join(body).strip()
        m = re.match(r"^((?:<[^/][^>]*>|\{[^}]*\})+)", s)
        e = re.search(r"((?:</[^>]+>)+)$", s)
        return (m[1] if m else "", e[1] if e else "")

    def _join(self, cues: list[dict]) -> str:
        return self.add_text(" ".join(c["text"] for c in cues), len(self.groups) + 1)

    def rebuild(self, done, out):
        text_of = lambda pid: "".join(r.text for r in done.get(pid, [])).strip()  # noqa: E731
        for cues, pid in self.groups:
            if isinstance(pid, list):
                c = cues[0]
                self._put(c, [text_of(q) or o for q, o in zip(pid, c["body"])])
                continue
            words = text_of(pid).split()
            if not words:
                continue
            total = sum(len(c["text"]) for c in cues) or 1
            chars, k, acc = sum(map(len, words)), 0, 0
            for j, c in enumerate(cues):
                acc += len(c["text"])
                goal, take, size = chars * acc / total, [], sum(map(len, words[:k]))
                left = len(cues) - j - 1
                while k < len(words) - left and (not take or j == len(cues) - 1 or size + len(words[k]) / 2 <= goal):
                    take.append(words[k])
                    size += len(words[k])
                    k += 1
                line = " ".join(take)
                width = max(self.WIDTH, len(line) // 2 + 6)
                self._put(c, textwrap.wrap(line, width) or [""])
        write_text(out, "".join(self.blocks), self.enc, self.eol)

    def _put(self, c: dict, lines: list[str]) -> None:
        a, b = c["wrap"]
        if a and not lines[0].startswith(a):
            lines[0] = a + lines[0]
        if b:
            lines[-1] += b
        end = "\n" if self.blocks[c["block"]].endswith("\n") else ""
        self.blocks[c["block"]] = "\n".join(c["head"] + lines) + end


class CsvHandler(Handler):
    label = "CSV"
    unit = "line"

    def extract(self):
        text, self.enc, self.eol = read_text(self.path)
        self.delimiter = "\t"
        if self.ext != ".tsv":
            try:
                self.delimiter = csv.Sniffer().sniff(text[:20000], ",;\t|").delimiter
            except csv.Error:
                self.delimiter = ","
        csv.field_size_limit(10_000_000)
        self.rows = list(csv.reader(io.StringIO(text, newline=""), delimiter=self.delimiter))
        head = self.rows[0] if len(self.rows) > 1 else []
        first = 1 if head and all(re.fullmatch(r"[a-z][a-z0-9_.-]*|", c.strip()) for c in head) else 0  # header used as keys
        self.cells = [(i, j, self.add_text(v, i + 1)) for i, row in enumerate(self.rows) for j, v in enumerate(row)
                      if i >= first and translatable(v) and not is_token(v)]
        return self.paragraphs

    def rebuild(self, done, out):
        for i, j, pid in self.cells:
            runs = keep_edges(self.rows[i][j], done.get(pid, []))
            if runs:
                self.rows[i][j] = "".join(r.text for r in runs)
        buf = io.StringIO()
        csv.writer(buf, delimiter=self.delimiter, lineterminator="\n").writerows(self.rows)
        write_text(out, buf.getvalue(), self.enc, self.eol)


def is_token(v: str) -> bool:
    """Identifiers, URLs, paths, colors, dates and the like are not natural language."""
    v = v.strip()
    return bool(re.fullmatch(r"\S*[_/@\\#=]\S*|\S*\d\S*|[a-z]+(?:[A-Z][a-z]*)+|\w+(?:[.:-]\w+)*\.\w+|[a-z]+(?:-[a-z]+){1,}|true|false|null|yes|no", v))
