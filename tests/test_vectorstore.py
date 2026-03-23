from knowledgeflow_rag.chunking import DocumentChunk
from knowledgeflow_rag.vectorstore import chunk_to_metadata


def test_chunk_to_metadata_contains_expected_fields() -> None:
    chunk = DocumentChunk(
        chunk_id="chunk-1",
        source="faq.pdf",
        page_number=2,
        chunk_index=7,
        text="Contenu du chunk",
        excerpt="Contenu du chunk",
        char_count=17,
    )

    metadata = chunk_to_metadata(chunk)

    assert metadata == {
        "chunk_id": "chunk-1",
        "source": "faq.pdf",
        "page_number": 2,
        "chunk_index": 7,
        "excerpt": "Contenu du chunk",
    }
