from knowledgeflow_rag.chunking import (
    build_chunks_from_text,
    split_oversized_paragraph,
    split_paragraphs,
    truncate_excerpt,
)
from knowledgeflow_rag.document_loader import DocumentPage, LoadedDocument


def test_split_paragraphs_preserves_meaningful_blocks() -> None:
    text = "Bloc 1\nligne\n\nBloc 2\n\n\nBloc 3"
    paragraphs = split_paragraphs(text)

    assert paragraphs == ["Bloc 1\nligne", "Bloc 2", "Bloc 3"]


def test_split_oversized_paragraph_splits_long_text() -> None:
    text = "Phrase une. Phrase deux. Phrase trois. Phrase quatre."
    parts = split_oversized_paragraph(text, max_chars=20)

    assert len(parts) >= 2
    assert all(part.strip() for part in parts)
    assert all(len(part) <= 20 for part in parts)


def test_truncate_excerpt_adds_ellipsis_when_needed() -> None:
    text = "a" * 300
    excerpt = truncate_excerpt(text, limit=50)

    assert len(excerpt) == 50
    assert excerpt.endswith("...")


def test_build_chunks_from_text_returns_metadata() -> None:
    text = (
        "Titre\n\n"
        "Paragraphe 1 avec un peu de contenu.\n\n"
        "Paragraphe 2 avec un peu de contenu.\n\n"
        "Paragraphe 3 avec un peu de contenu."
    )
    chunks = build_chunks_from_text(
        source="faq.pdf",
        page_number=1,
        text=text,
        chunk_size=80,
        chunk_overlap=20,
        start_chunk_index=0,
    )

    assert len(chunks) >= 2
    assert chunks[0].source == "faq.pdf"
    assert chunks[0].page_number == 1
    assert chunks[0].chunk_id
    assert chunks[0].excerpt
    assert chunks[0].char_count > 0


def test_chunk_indices_continue_across_pages() -> None:
    document = LoadedDocument(
        source="faq.pdf",
        pages=[
            DocumentPage(
                source="faq.pdf",
                page_number=1,
                text="Bloc 1\n\nBloc 2\n\nBloc 3",
                char_count=23,
            ),
            DocumentPage(
                source="faq.pdf",
                page_number=2,
                text="Bloc 4\n\nBloc 5\n\nBloc 6",
                char_count=23,
            ),
        ],
        full_text="",
        page_count=2,
        char_count=46,
    )

    from knowledgeflow_rag.chunking import chunk_document

    chunks = chunk_document(document, chunk_size=10, chunk_overlap=0)

    indices = [chunk.chunk_index for chunk in chunks]
    assert indices == list(range(len(chunks)))
