from __future__ import annotations

import hashlib


def make_chunk_id(source: str, page_number: int, chunk_index: int, text: str) -> str:
    raw = f"{source}|{page_number}|{chunk_index}|{text}"
    digest = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]
    return f"{source}-p{page_number}-c{chunk_index}-{digest}"
