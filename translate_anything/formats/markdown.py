"""Markdown (CommonMark + GFM) e notebooks Jupyter."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass

from translate_anything.formats.base import Done, Handler, keep_edges, opaque, read_text, run, translatable, write_text
from translate_anything.schemas import Run

INLINE = re.compile(r"""
    (?P<code>(?P<tick>`+)(?!`).+?(?<!`)(?P=tick)(?!`))
  | (?P<math>\$\$.+?\$\$|\$(?!\s)[^$\n]+?(?<!\s)\$(?!\d))
  | (?P<image>!\[[^\]]*\](?:\([^()\s]*(?:\([^()]*\)[^()\s]*)*(?:\s+"[^"]*")?\)|\[[^\]]*\]))
  | (?P<note>\[\^[^\]]+\])
  | \[(?P<text>(?:!\[[^\]]*\]\([^)]*\)|\\.|[^\[\]\\])+)\](?P<dest>\([^()\s]*(?:\([^()]*\)[^()\s]*)*(?:\s+"[^"]*")?\)|\[[^\]]*\])
  | (?P<auto><(?:https?|mailto):[^>\s]+>)
  | (?P<html></?[A-Za-z][^<>]*>|<!--.*?-->)
  | (?P<strong>\*\*(?=\S)(?P<s1>.+?)(?<=\S)\*\*(?!\*)|(?<!\w)__(?=\S)(?P<s2>.+?)(?<=\S)__(?!\w))
  | (?P<strike>~~(?=\S)(?P<k1>.+?)(?<=\S)~~)
  | (?P<em>(?<![\w*])\*(?=[^\s*])(?P<e1>.+?)(?<=[^\s*])\*(?![\w*])|(?<!\w)_(?=[^\s_])(?P<e2>.+?)(?<=[^\s_])_(?!\w))
""", re.X | re.S)
PREFIX = re.compile(r"^(\s*(?:(?:>\s?)+)?\s*(?:(?:[-*+]|\d{1,9}[.)])\s+(?:\[[ xX]\]\s+)?)?(?:\#{1,6}\s+)?(?:\[\^[^\]]+\]:\s+)?)")
FENCE = re.compile(r"^\s*(?:>\s?)*(?:[-*+]\s+|\d+[.)]\s+)?(`{3,}|~{3,})")
RAW = re.compile(r"^\s*(?:</?[A-Za-z!?]|\[[^\]^][^\]]*\]:\s|\{%|:::|<!--)")
RULE = re.compile(r"^\s*(?:(?:[-*_]\s*){3,}|=+|-+)\s*$")
TABLE_RULE = re.compile(r"^\s*\|?\s*:?-+:?\s*(?:\|\s*:?-+:?\s*)*\|?\s*$")


@dataclass
class Piece:
    """Texto literal ou trecho traduzível."""

    text: str
    pid: str | None = None
    cell: bool = False


class MarkdownText:
    """Traduz um texto Markdown; reutilizado pelas células de notebooks."""

    def __init__(self, h: Handler, text: str, loc: int = 1) -> None:
        self.h, self.loc = h, loc
        self.chains: list[tuple[tuple[str, str], ...]] = [()]
        self.opaques: list[tuple[str, tuple]] = []
        self.pieces: list[Piece] = []
        self._blocks(text.split("\n"))

    # ----------------------------------------------------------------- blocos
    def _blocks(self, lines: list[str]) -> None:
        i, n = 0, len(lines)
        if n and lines[0].strip() == "---":  # front matter
            end = next((k for k in range(1, n) if lines[k].strip() in ("---", "...")), None)
            if end:
                self._raw("\n".join(lines[:end + 1]) + "\n")
                i = end + 1
        blank = True
        while i < n:
            ln = lines[i]
            nl = "\n" if i < n - 1 else ""
            if m := FENCE.match(ln):
                j = i + 1
                close = re.compile(rf"^\s*(?:>\s?)*{re.escape(m[1][0])}{{{len(m[1])},}}\s*$")
                while j < n and not close.match(lines[j]):
                    j += 1
                j = min(j + 1, n)
                self._raw("\n".join(lines[i:j]) + ("\n" if j < n else ""))
                i, blank = j, False
                continue
            if ln.strip().startswith("$$") and not ln.strip().endswith("$$", 2):
                j = i + 1
                while j < n and "$$" not in lines[j]:
                    j += 1
                j = min(j + 1, n)
                self._raw("\n".join(lines[i:j]) + ("\n" if j < n else ""))
                i = j
                continue
            if not ln.strip() or RAW.match(ln) or RULE.match(ln) or (blank and re.match(r"^(?: {4}|\t)", ln) and not re.match(r"^\s+(?:[-*+]|\d+[.)])\s", ln)):
                self._raw(ln + nl)
                blank = not ln.strip()
                i += 1
                continue
            if "|" in ln and i + 1 < n and TABLE_RULE.match(lines[i + 1]) and "-" in lines[i + 1]:
                while i < n and "|" in lines[i]:
                    if TABLE_RULE.match(lines[i]):
                        self._raw(lines[i])
                    else:
                        self._row(lines[i])
                    self._raw("\n" if i < n - 1 else "")
                    i += 1
                blank = False
                continue
            head = PREFIX.match(ln)[1]
            body = ln[len(head):]
            i += 1
            if re.fullmatch(r"\s*\[![A-Za-z]+\][+-]?\s*", body):  # > [!NOTE]
                self._raw(ln + nl)
                continue
            heading = "#" in head
            hard = bool(re.search(r"(?: {2,}|\\)$", ln))
            while not heading and not hard and i < n and lines[i].strip() and not FENCE.match(lines[i]) and not RULE.match(lines[i]) \
                    and not RAW.match(lines[i]) and not TABLE_RULE.match(lines[i]):
                nxt = PREFIX.match(lines[i])[1]
                if re.search(r"[-*+#\d\[]", nxt) or (">" in nxt) != (">" in head):
                    break
                body += " " + lines[i][len(nxt):].strip()
                hard = bool(re.search(r"(?: {2,}|\\)$", lines[i]))
                i += 1
            self._raw(head)
            tail = re.search(r"(?: {2,}|\\)$|\s+#+\s*$", body)
            core = body[:tail.start()] if tail else body
            self._span(core)
            self._raw((tail[0] if tail else "") + ("\n" if i < n else ""))
            blank = False

    def _row(self, line: str) -> None:
        parts, depth = [""], False
        k = 0
        while k < len(line):
            c = line[k]
            if c == "\\" and k + 1 < len(line):
                parts[-1] += line[k:k + 2]
                k += 2
                continue
            if c == "`":
                depth = not depth
            if c == "|" and not depth:
                parts.append("")
            else:
                parts[-1] += c
            k += 1
        for j, cell in enumerate(parts):
            if j:
                self._raw("|")
            self._span(cell, cell=True)

    def _raw(self, text: str) -> None:
        self.pieces.append(Piece(text))

    # ----------------------------------------------------------------- inline
    def _span(self, text: str, cell: bool = False) -> None:
        runs: list[Run] = []
        self._inline(text, (), runs)
        if translatable("".join(r.text for r in runs)):
            self.pieces.append(Piece(text, self.h.add(runs, self.loc), cell))
        else:
            self._raw(text)

    def _inline(self, text: str, chain: tuple, out: list[Run]) -> None:
        def plain(t: str) -> None:
            if t:
                if chain not in self.chains:
                    self.chains.append(chain)
                out.append(run(t, str(self.chains.index(chain)), link=any(o == "[" for o, _ in chain), emphasis=bool(chain)))

        pos = 0
        for m in INLINE.finditer(text):
            if m.start() and text[m.start() - 1] == "\\":
                continue
            plain(text[pos:m.start()])
            pos = m.end()
            if m["text"] is not None:
                self._inline(m["text"], (*chain, ("[", "]" + m["dest"])), out)
            elif m["strong"]:
                self._inline(m["s1"] or m["s2"], (*chain, (m["strong"][:2],) * 2), out)
            elif m["strike"]:
                self._inline(m["k1"], (*chain, ("~~", "~~")), out)
            elif m["em"]:
                self._inline(m["e1"] or m["e2"], (*chain, (m["em"][0],) * 2), out)
            else:
                self.opaques.append((m[0], chain))
                out.append(opaque(str(len(self.opaques) - 1)))
        plain(text[pos:])

    # ----------------------------------------------------------------- escrita
    def render(self, done: Done) -> str:
        return "".join(p.text if p.pid is None else self._emit(keep_edges(p.text, done.get(p.pid, [])) or None, p) for p in self.pieces)

    def _emit(self, runs: list[Run] | None, piece: Piece) -> str:
        if not runs:
            return piece.text
        out, open_ = "", ()
        items = []
        for r in runs:
            items.append(self.opaques[int(r.atom.text)] if r.atom else (r.text, self.chains[int(r.style.ref or 0)]))
        merged: list[list] = []
        for text, chain in items:
            if merged and merged[-1][1] == chain:
                merged[-1][0] += text
            else:
                merged.append([text, chain])
        for text, chain in merged:
            k = 0
            while k < min(len(open_), len(chain)) and open_[k] == chain[k]:
                k += 1
            gap = ""
            if len(open_) > k:  # marcadores precisam encostar no texto
                gap = out[len(out.rstrip()):]
                out = out.rstrip() + "".join(c for _, c in reversed(open_[k:])) + gap
            if len(chain) > k:
                lead = text[:len(text) - len(text.lstrip())]
                out += lead + "".join(o for o, _ in chain[k:])
                text = text.lstrip()
            open_ = chain
            out += text
        gap = out[len(out.rstrip()):]
        out = out.rstrip() + "".join(c for _, c in reversed(open_)) + gap
        out = out.replace("\n", " ")
        return re.sub(r"(?<!\\)\|", r"\\|", out) if piece.cell and "|" not in re.sub(r"\\\||`[^`]*`", "", piece.text) and "|" in re.sub(r"\\\||`[^`]*`", "", out) else out


class MarkdownHandler(Handler):
    label = "Markdown"

    def extract(self):
        text, self.enc, self.eol = read_text(self.path)
        self.doc = MarkdownText(self, text)
        return self.paragraphs

    def rebuild(self, done, out):
        write_text(out, self.doc.render(done), self.enc, self.eol)


class NotebookHandler(Handler):
    label = "Jupyter"
    unit = "célula"

    def extract(self):
        text, _, _ = read_text(self.path)
        self.nb = json.loads(text)
        m = re.search(r"\n( +)\"", text)
        self.indent = len(m[1]) if m else 1
        self.cells = []
        for i, c in enumerate(self.nb.get("cells", []), 1):
            if c.get("cell_type") == "markdown":
                src = c["source"] if isinstance(c["source"], str) else "".join(c["source"])
                self.cells.append((c, MarkdownText(self, src, i)))
        return self.paragraphs

    def rebuild(self, done, out):
        for c, md in self.cells:
            new = md.render(done)
            c["source"] = new if isinstance(c["source"], str) else new.splitlines(keepends=True)
        out.write_text(json.dumps(self.nb, ensure_ascii=False, indent=self.indent) + "\n", encoding="utf-8")
