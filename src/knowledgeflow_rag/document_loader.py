from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader


@dataclass(slots=True)
class DocumentPage:
    source: str
    page_number: int
    text: str
    char_count: int


@dataclass(slots=True)
class LoadedDocument:
    source: str
    pages: list[DocumentPage]
    full_text: str
    page_count: int
    char_count: int


_WHITESPACE_RE = re.compile(r"[ \t]+")
_MULTIPLE_NEWLINES_RE = re.compile(r"\n{3,}")


def normalize_text(text: str) -> str:
    """
    Nettoyage léger :
    - normalise les retours chariot
    - supprime les espaces multiples horizontaux
    - supprime les espaces en fin de ligne
    - limite les sauts de ligne consécutifs à 2
    """
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _WHITESPACE_RE.sub(" ", text)
    text = "\n".join(line.strip() for line in text.splitlines())
    text = _MULTIPLE_NEWLINES_RE.sub("\n\n", text)
    return text.strip()


def extract_pdf_pages(pdf_path: Path) -> list[DocumentPage]:
    if not pdf_path.exists():
        msg = f"PDF not found: {pdf_path}"
        raise FileNotFoundError(msg)

    if pdf_path.suffix.lower() != ".pdf":
        msg = f"Unsupported file type for loader: {pdf_path.suffix}"
        raise ValueError(msg)

    reader = PdfReader(str(pdf_path))
    pages: list[DocumentPage] = []

    for index, page in enumerate(reader.pages, start=1):
        raw_text = page.extract_text() or ""
        cleaned_text = normalize_text(raw_text)

        pages.append(
            DocumentPage(
                source=pdf_path.name,
                page_number=index,
                text=cleaned_text,
                char_count=len(cleaned_text),
            )
        )

    return pages


def load_pdf(pdf_path: str | Path) -> LoadedDocument:
    path = Path(pdf_path)
    pages = extract_pdf_pages(path)
    full_text = "\n\n".join(page.text for page in pages if page.text).strip()

    return LoadedDocument(
        source=path.name,
        pages=pages,
        full_text=full_text,
        page_count=len(pages),
        char_count=len(full_text),
    )


def load_pdfs_from_directory(directory: str | Path) -> list[LoadedDocument]:
    base_path = Path(directory)

    if not base_path.exists():
        msg = f"Directory not found: {base_path}"
        raise FileNotFoundError(msg)

    pdf_paths = sorted(base_path.glob("*.pdf"))
    return [load_pdf(path) for path in pdf_paths]
