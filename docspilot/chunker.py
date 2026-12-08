"""Heading-aware chunking.

The page is split into sections at headings. Each section's blocks (paragraphs, lists, code fences)
are packed into chunks of about ``target_tokens``; code fences are never split unless a single fence
is larger than ``max_tokens``. Each chunk remembers its heading path and the anchor of its section,
so citations can deep-link to ``page#section``.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

_HEADING = re.compile(r"^(#{1,6})\s+(.*?)(?:\s+\{#([^}\s]+)\})?\s*$")


def estimate_tokens(text: str) -> int:
    # ~4 characters per token for English prose and code; good enough for packing decisions
    return max(1, len(text) // 4)


@dataclass
class Chunk:
    ord: int
    heading: str  # "Page title > Section > Subsection"
    anchor: str | None
    text: str

    @property
    def text_hash(self) -> str:
        return hashlib.sha256(f"{self.heading}\n{self.text}".encode()).hexdigest()

    @property
    def tokens(self) -> int:
        return estimate_tokens(self.text)

    def contextual_text(self) -> str:
        """Text used for embedding and keyword search: heading path gives the chunk its context."""
        return f"{self.heading}\n\n{self.text}"


@dataclass
class _Section:
    path: list[str]
    anchor: str | None
    blocks: list[str]


def _split_blocks(lines: list[str]) -> list[str]:
    blocks, current, in_code = [], [], False
    for line in lines:
        if line.strip().startswith("```"):
            if in_code:
                current.append(line)
                blocks.append("\n".join(current))
                current, in_code = [], False
                continue
            if current:
                blocks.append("\n".join(current))
            current, in_code = [line], True
            continue
        if in_code:
            current.append(line)
        elif not line.strip():
            if current:
                blocks.append("\n".join(current))
                current = []
        else:
            current.append(line)
    if current:
        blocks.append("\n".join(current))
    return [b for b in blocks if b.strip()]


def _sections(markdown: str, title: str) -> list[_Section]:
    sections: list[_Section] = []
    stack: list[tuple[int, str]] = []
    current = _Section(path=[], anchor=None, blocks=[])
    lines: list[str] = []
    in_code = False

    def close() -> None:
        current.blocks = _split_blocks(lines)
        if current.blocks:
            sections.append(current)

    for line in markdown.splitlines():
        if line.strip().startswith("```"):
            in_code = not in_code
        m = None if in_code else _HEADING.match(line)
        if m:
            close()
            level, text, anchor = len(m.group(1)), m.group(2).strip(), m.group(3)
            stack = [(lvl, t) for lvl, t in stack if lvl < level]
            stack.append((level, text))
            path = [t for lvl, t in stack if not (lvl == 1 and t == title)]
            current = _Section(path=path, anchor=anchor, blocks=[])
            lines = []
        else:
            lines.append(line)
    close()
    return sections


def _split_oversized(block: str, max_tokens: int) -> list[str]:
    if estimate_tokens(block) <= max_tokens:
        return [block]
    is_code = block.startswith("```")
    body = block.split("\n")
    if is_code:
        body = body[1:-1] if body[-1].strip().startswith("```") else body[1:]
    pieces, current = [], []
    for line in body:
        if current and estimate_tokens("\n".join([*current, line])) > max_tokens:
            pieces.append("\n".join(current))
            current = []
        current.append(line)
    if current:
        pieces.append("\n".join(current))
    return [f"```\n{p}\n```" for p in pieces] if is_code else pieces


def chunk_markdown(
    markdown: str,
    title: str,
    target_tokens: int = 350,
    max_tokens: int = 500,
    overlap_tokens: int = 60,
) -> list[Chunk]:
    chunks: list[Chunk] = []
    for section in _sections(markdown, title):
        heading = " > ".join([title, *section.path]) if section.path else title
        blocks = [p for b in section.blocks for p in _split_oversized(b, max_tokens)]
        current: list[str] = []
        current_tokens = 0
        for block in blocks:
            bt = estimate_tokens(block)
            if current and current_tokens + bt > target_tokens:
                chunks.append(Chunk(len(chunks), heading, section.anchor, "\n\n".join(current)))
                # carry the last block over as overlap when it is short (keeps context across the cut)
                tail = current[-1]
                if estimate_tokens(tail) <= overlap_tokens and not tail.startswith("```"):
                    current, current_tokens = [tail], estimate_tokens(tail)
                else:
                    current, current_tokens = [], 0
            current.append(block)
            current_tokens += bt
        if current:
            text = "\n\n".join(current)
            # merge a tiny trailing piece into the previous chunk of the same section
            if (
                chunks
                and chunks[-1].heading == heading
                and estimate_tokens(text) < 40
                and chunks[-1].tokens + estimate_tokens(text) <= max_tokens
            ):
                chunks[-1].text += "\n\n" + text
            else:
                chunks.append(Chunk(len(chunks), heading, section.anchor, text))
    return chunks
