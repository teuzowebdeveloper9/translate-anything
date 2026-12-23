"""Rewrites text with nested markup in XML/HTML trees.

A container (paragraph, cell, item) becomes a sequence of `parts`: translatable segments and barriers.
Each segment is a list of runs whose `ref` points to the chain of inline elements around it, so bold,
links and the like can move within the sentence without losing any tag.
"""
from __future__ import annotations

import copy
import re
from dataclasses import dataclass, field

from lxml import etree

from translate_anything.formats.base import Done, Handler, keep_edges, opaque, run, translatable
from translate_anything.schemas import Run


@dataclass
class Rules:
    inline: set[str]
    opaque: set[str]
    skip: set[str]
    link: set[str] = field(default_factory=set)
    note: set[str] = field(default_factory=set)
    preserve_space: bool = False


@dataclass
class Segment:
    pid: str | None
    runs: list[Run]
    text: str


def local(el) -> str:
    return etree.QName(el).localname.lower() if isinstance(el.tag, str) else "#"


class InlineRewriter:
    def __init__(self, handler: Handler, rules: Rules) -> None:
        self.h, self.rules = handler, rules
        self.chains: list[tuple] = [()]
        self.opaques: list = []
        self.plan: list[tuple] = []  # (container, parts)

    # ---------------------------------------------------------------- reading
    def _is_inline(self, el) -> bool:
        """Truly inline: neither it nor its descendants contain blocks."""
        name = local(el)
        if name in self.rules.opaque or name == "#":
            return True
        return name in self.rules.inline and all(self._is_inline(c) for c in el)

    def _ref(self, chain: tuple) -> str:
        if chain not in self.chains:
            self.chains.append(chain)
        return str(self.chains.index(chain))

    def _runs(self, el, chain: tuple, out: list[Run]) -> None:
        name = local(el)
        if name in self.rules.opaque or name == "#":
            self.opaques.append((el, chain))
            out.append(opaque(str(len(self.opaques) - 1)))
            return
        inner = (*chain, el)
        self._text(el.text, inner, out)
        for c in el:
            self._runs(c, inner, out)
            self._text(c.tail, inner, out)

    def _text(self, text: str | None, chain: tuple, out: list[Run]) -> None:
        if not text:
            return
        if not self.rules.preserve_space:
            text = re.sub(r"[ \t\r\n]+", " ", text)
        names = {local(e) for e in chain}
        out.append(run(text, self._ref(chain), link=bool(names & self.rules.link), note=bool(names & self.rules.note), emphasis=bool(chain)))

    def scan(self, el, loc: int) -> None:
        """Walks a block element and schedules its translatable segments."""
        if not isinstance(el.tag, str) or local(el) in self.rules.skip or el.get("translate") == "no" \
                or "notranslate" in (el.get("class") or "").split():
            return
        parts: list = []
        cur: list[Run] = []

        def flush() -> None:
            nonlocal cur
            if cur:
                text = "".join(r.text for r in cur)
                pid = self.h.add(cur, loc) if translatable(text) else None
                parts.append(Segment(pid, cur, text))
                cur = []

        self._text(el.text, (), cur)
        for c in el:
            if self._is_inline(c):
                self._runs(c, (), cur)
            else:
                flush()
                parts.append(c)
                self.scan(c, loc)
            self._text(c.tail, (), cur)
        flush()
        if any(isinstance(p, Segment) and p.pid for p in parts):
            self.plan.append((el, parts))

    # ----------------------------------------------------------------- writing
    def apply(self, done: Done) -> None:
        for el, parts in self.plan:
            for c in list(el):
                el.remove(c)
            el.text = None
            for p in parts:
                if isinstance(p, Segment):
                    self._emit(el, keep_edges(p.text, done.get(p.pid) or p.runs) if p.pid else p.runs)
                else:
                    p.tail = None
                    el.append(p)

    def _emit(self, parent, runs: list[Run]) -> None:
        stack: list[tuple] = [(None, parent)]  # (source element, open clone)
        used: set[int] = set()

        def put(text: str) -> None:
            node = stack[-1][1]
            if len(node):
                node[-1].tail = (node[-1].tail or "") + text
            else:
                node.text = (node.text or "") + text

        for r in runs:
            if r.atom:
                src, chain = self.opaques[int(r.atom.text)]
                node = copy.deepcopy(src)
                node.tail = None
                self._open(stack, chain, used)
                stack[-1][1].append(node)
                continue
            self._open(stack, self.chains[int(r.style.ref or 0)], used)
            put(r.text)

    def _open(self, stack: list[tuple], chain: tuple, used: set[int]) -> None:
        k = 0
        while k < len(chain) and k + 1 < len(stack) and stack[k + 1][0] is chain[k]:
            k += 1
        del stack[k + 1:]
        for src in chain[k:]:
            clone = copy.deepcopy(src)  # keeps namespace prefixes, unlike SubElement
            for c in list(clone):
                clone.remove(c)
            clone.text = clone.tail = None
            if id(src) in used:
                clone.attrib.pop("id", None)  # an id must not repeat if the span was split
            stack[-1][1].append(clone)
            used.add(id(src))
            stack.append((src, clone))
