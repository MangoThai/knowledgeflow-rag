from knowledgeflow_rag.document_loader import normalize_text


def test_normalize_text_collapses_spaces_and_limits_blank_lines() -> None:
    raw_text = "Bonjour   le  monde\r\n\r\n\r\nLigne 2 \t\t test\r\n   \r\nLigne 3"
    cleaned = normalize_text(raw_text)

    assert cleaned == "Bonjour le monde\n\nLigne 2 test\n\nLigne 3"
