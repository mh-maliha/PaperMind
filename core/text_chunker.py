"""Split a processed document into retrieval chunks that keep page + section.

Chunks are built from whole sentences (never cut mid-sentence), stay inside
one section, and overlap by roughly `overlap` characters so answers that
straddle a boundary are still retrievable.
"""
from __future__ import annotations

from .schemas import Chunk, ProcessedDocument

SKIP_SECTIONS = {"references", "acknowledgements"}


def chunk_document(doc: ProcessedDocument, chunk_size: int = 1200, overlap: int = 200,
                   paper_id: int | None = None) -> list[Chunk]:
    chunks: list[Chunk] = []
    # group consecutive sentences by section occurrence
    groups: list[list] = []
    last_sec = None
    for s in doc.sentences:
        if s.section in SKIP_SECTIONS:
            last_sec = s.section
            continue
        if s.section != last_sec or not groups:
            groups.append([])
            last_sec = s.section
        groups[-1].append(s)

    for group in groups:
        i = 0
        while i < len(group):
            buf, size, j = [], 0, i
            while j < len(group) and (size + len(group[j].text) <= chunk_size or not buf):
                buf.append(group[j])
                size += len(group[j].text) + 1
                j += 1
            chunks.append(Chunk(
                text=" ".join(s.text for s in buf),
                page=buf[0].page,
                page_end=buf[-1].page,
                section=buf[0].section,
                chunk_index=len(chunks),
                paper_id=paper_id,
            ))
            if j >= len(group):
                break
            # step back to create overlap
            back, k = 0, j
            while k > i + 1 and back < overlap:
                k -= 1
                back += len(group[k].text)
            i = k if k > i else j
    return chunks
