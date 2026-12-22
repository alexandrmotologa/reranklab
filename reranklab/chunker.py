"""Markdown and plain-text section-aware document chunker."""

from __future__ import annotations

import re
from dataclasses import dataclass

_HEADING_RE = re.compile(r"^(#{1,4})\s+(.+?)\s*$")
_FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class RawSectionChunk:
    section_path: str
    raw_text: str


def split_document(doc_title: str, content: str, max_chunk_chars: int = 560) -> list[RawSectionChunk]:
    """Split Markdown or TXT documents into section-tagged chunks preserving hierarchy."""
    lines = content.replace("\r\n", "\n").splitlines()
    heading_stack: list[tuple[int, str]] = []
    sections: list[tuple[str, list[str]]] = []
    current_lines: list[str] = []
    in_fence = False
    fence_char = ""
    fence_len = 0

    def flush_section() -> None:
        nonlocal current_lines
        body = "\n".join(current_lines).strip()
        if body:
            path = " > ".join(title for _, title in heading_stack) or doc_title
            sections.append((path, [p.strip() for p in re.split(r"\n{2,}", body) if p.strip()]))
        current_lines = []

    for line in lines:
        fence_match = _FENCE_RE.match(line)
        if fence_match:
            marker = fence_match.group(1)
            if not in_fence:
                in_fence = True
                fence_char = marker[0]
                fence_len = len(marker)
            elif marker[0] == fence_char and len(marker) >= fence_len:
                in_fence = False
                fence_char = ""
                fence_len = 0
            current_lines.append(line)
            continue

        match = None if in_fence else _HEADING_RE.match(line)
        if match:
            flush_section()
            level = len(match.group(1))
            title = match.group(2).strip()
            heading_stack = [(lvl, t) for lvl, t in heading_stack if lvl < level]
            heading_stack.append((level, title))
        else:
            current_lines.append(line)
    flush_section()

    chunks: list[RawSectionChunk] = []
    for section_path, paragraphs in sections:
        buffer = ""
        for para in paragraphs:
            if len(para) > max_chunk_chars:
                if buffer:
                    chunks.append(RawSectionChunk(section_path=section_path, raw_text=buffer))
                    buffer = ""
                sentences = _SENTENCE_SPLIT_RE.split(para)
                sent_buf = ""
                for sent in sentences:
                    if not sent_buf:
                        sent_buf = sent
                    elif len(sent_buf) + 1 + len(sent) <= max_chunk_chars:
                        sent_buf = f"{sent_buf} {sent}"
                    else:
                        chunks.append(RawSectionChunk(section_path=section_path, raw_text=sent_buf))
                        sent_buf = sent
                if sent_buf:
                    chunks.append(RawSectionChunk(section_path=section_path, raw_text=sent_buf))
            elif not buffer:
                buffer = para
            elif len(buffer) + 2 + len(para) <= max_chunk_chars:
                buffer = f"{buffer}\n\n{para}"
            else:
                chunks.append(RawSectionChunk(section_path=section_path, raw_text=buffer))
                buffer = para
        if buffer:
            chunks.append(RawSectionChunk(section_path=section_path, raw_text=buffer))

    return chunks
