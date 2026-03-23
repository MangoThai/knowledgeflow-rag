from knowledgeflow_rag.rag import build_citations, build_context
from knowledgeflow_rag.vectorstore import SearchResult


def test_build_context_includes_traceable_fields() -> None:
    results = [
        SearchResult(
            chunk_id="chunk-1",
            source="faq.pdf",
            page_number=1,
            chunk_index=0,
            text="Delivery takes 3 to 5 business days.",
            excerpt="Delivery takes 3 to 5 business days.",
            distance=0.12,
        )
    ]

    context = build_context(results)

    assert "[SOURCE] faq.pdf" in context
    assert "[PAGE] 1" in context
    assert "[CHUNK_ID] chunk-1" in context
    assert "Delivery takes 3 to 5 business days." in context


def test_build_citations_returns_structured_items() -> None:
    results = [
        SearchResult(
            chunk_id="chunk-1",
            source="faq.pdf",
            page_number=1,
            chunk_index=0,
            text="Delivery takes 3 to 5 business days.",
            excerpt="Delivery takes 3 to 5 business days.",
            distance=0.12,
        )
    ]

    citations = build_citations(results)

    assert len(citations) == 1
    assert citations[0].chunk_id == "chunk-1"
    assert citations[0].source == "faq.pdf"
    assert citations[0].page_number == 1
