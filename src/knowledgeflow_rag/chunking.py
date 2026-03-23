from __future__ import annotations

import re
from dataclasses import dataclass

from knowledgeflow_rag.document_loader import LoadedDocument
from knowledgeflow_rag.id_utils import make_chunk_id

_PARAGRAPH_SPLIT_RE = re.compile(r"\n\s*\n")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_WHITESPACE_RE = re.compile(r"\s+")


@dataclass(slots=True)
class DocumentChunk:
    chunk_id: str
    source: str
    page_number: int
    chunk_index: int
    text: str
    excerpt: str
    char_count: int


def normalize_inline_whitespace(text: str) -> str:
    return _WHITESPACE_RE.sub(" ", text).strip()


def split_paragraphs(text: str) -> list[str]:
    paragraphs = [part.strip() for part in _PARAGRAPH_SPLIT_RE.split(text)]
    return [paragraph for paragraph in paragraphs if paragraph]


def split_sentences(text: str) -> list[str]:
    sentences = [part.strip() for part in _SENTENCE_SPLIT_RE.split(text)]
    return [sentence for sentence in sentences if sentence]


def truncate_excerpt(text: str, limit: int = 240) -> str:
    compact = normalize_inline_whitespace(text)
    if len(compact) <= limit:
        return compact
    return compact[: limit - 3].rstrip() + "..."


def split_oversized_paragraph(paragraph: str, max_chars: int) -> list[str]:
    if len(paragraph) <= max_chars:
        return [paragraph]

    sentences = split_sentences(paragraph)
    if len(sentences) <= 1:
        return [
            paragraph[i : i + max_chars].strip()
            for i in range(0, len(paragraph), max_chars)
            if paragraph[i : i + max_chars].strip()
        ]

    parts: list[str] = []
    current: list[str] = []
    current_len = 0

    for sentence in sentences:
        sentence_len = len(sentence)
        projected = current_len + sentence_len + (1 if current else 0)

        if current and projected > max_chars:
            parts.append(" ".join(current).strip())
            current = [sentence]
            current_len = sentence_len
        else:
            current.append(sentence)
            current_len = projected

    if current:
        parts.append(" ".join(current).strip())

    final_parts: list[str] = []
    for part in parts:
        if len(part) <= max_chars:
            final_parts.append(part)
        else:
            final_parts.extend(
                piece.strip()
                for piece in (part[i : i + max_chars] for i in range(0, len(part), max_chars))
                if piece.strip()
            )

    return final_parts


def build_chunks_from_text(
    *,
    source: str,
    page_number: int,
    text: str,
    chunk_size: int = 900,
    chunk_overlap: int = 120,
    start_chunk_index: int = 0,
) -> list[DocumentChunk]:
    paragraphs = split_paragraphs(text)
    prepared_parts: list[str] = []

    for paragraph in paragraphs:
        prepared_parts.extend(split_oversized_paragraph(paragraph, max_chars=chunk_size))

    chunks: list[DocumentChunk] = []
    current_parts: list[str] = []
    current_len = 0
    chunk_index = start_chunk_index

    for part in prepared_parts:
        projected = current_len + len(part) + (2 if current_parts else 0)

        if current_parts and projected > chunk_size:
            chunk_text = "\n\n".join(current_parts).strip()
            chunk_id = make_chunk_id(source, page_number, chunk_index, chunk_text)
            chunks.append(
                DocumentChunk(
                    chunk_id=chunk_id,
                    source=source,
                    page_number=page_number,
                    chunk_index=chunk_index,
                    text=chunk_text,
                    excerpt=truncate_excerpt(chunk_text),
                    char_count=len(chunk_text),
                )
            )

            overlap_parts: list[str] = []
            overlap_len = 0
            for existing_part in reversed(current_parts):
                additional_len = len(existing_part) + (2 if overlap_parts else 0)
                if overlap_len + additional_len > chunk_overlap:
                    break
                overlap_parts.insert(0, existing_part)
                overlap_len += additional_len

            current_parts = overlap_parts.copy()
            current_len = len("\n\n".join(current_parts)) if current_parts else 0
            chunk_index += 1

        current_parts.append(part)
        current_len = len("\n\n".join(current_parts))

    if current_parts:
        chunk_text = "\n\n".join(current_parts).strip()
        chunk_id = make_chunk_id(source, page_number, chunk_index, chunk_text)
        chunks.append(
            DocumentChunk(
                chunk_id=chunk_id,
                source=source,
                page_number=page_number,
                chunk_index=chunk_index,
                text=chunk_text,
                excerpt=truncate_excerpt(chunk_text),
                char_count=len(chunk_text),
            )
        )

    return chunks


def chunk_document(
    document: LoadedDocument,
    *,
    chunk_size: int = 900,
    chunk_overlap: int = 120,
) -> list[DocumentChunk]:
    all_chunks: list[DocumentChunk] = []
    chunk_index = 0

    for page in document.pages:
        if not page.text.strip():
            continue

        page_chunks = build_chunks_from_text(
            source=document.source,
            page_number=page.page_number,
            text=page.text,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            start_chunk_index=chunk_index,
        )
        all_chunks.extend(page_chunks)
        chunk_index += len(page_chunks)

    return all_chunks
