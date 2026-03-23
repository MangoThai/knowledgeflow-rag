from __future__ import annotations

from dataclasses import dataclass

from knowledgeflow_rag.openai_client import build_openai_client
from knowledgeflow_rag.settings import Settings
from knowledgeflow_rag.vectorstore import SearchResult, search_chunks

RAG_SYSTEM_PROMPT = """You are a support-oriented document assistant for an SME.
Answer only from the provided context.
Rules:
- Be clear, concise, and practical.
- Do not invent facts.
- If the answer is not in the context, say you do not know.
- Prefer a support/help-center tone.
- When relevant, structure the answer in short bullet points.
- Do not mention information that is not grounded in the context.
"""

RAG_USER_PROMPT_TEMPLATE = """Answer the user question using only the context below.

User question:
{question}

Context:
{context}
"""


@dataclass(slots=True)
class RagCitation:
    chunk_id: str
    source: str
    page_number: int
    chunk_index: int
    excerpt: str


@dataclass(slots=True)
class RagAnswer:
    answer: str
    citations: list[RagCitation]
    retrieved_chunks: int


def build_context(results: list[SearchResult]) -> str:
    parts: list[str] = []

    for item in results:
        parts.append(
            "\n".join(
                [
                    f"[SOURCE] {item.source}",
                    f"[PAGE] {item.page_number}",
                    f"[CHUNK_INDEX] {item.chunk_index}",
                    f"[CHUNK_ID] {item.chunk_id}",
                    "[CONTENT]",
                    item.text,
                ]
            )
        )

    return "\n\n---\n\n".join(parts)


def build_citations(results: list[SearchResult]) -> list[RagCitation]:
    return [
        RagCitation(
            chunk_id=item.chunk_id,
            source=item.source,
            page_number=item.page_number,
            chunk_index=item.chunk_index,
            excerpt=item.excerpt,
        )
        for item in results
    ]


def generate_answer(
    *,
    question: str,
    settings: Settings,
    limit: int = 5,
) -> RagAnswer:
    results = search_chunks(
        query=question,
        settings=settings,
        limit=limit,
    )

    if not results:
        return RagAnswer(
            answer="I do not know based on the available documents.",
            citations=[],
            retrieved_chunks=0,
        )

    context = build_context(results)
    client = build_openai_client(settings)

    response = client.chat.completions.create(
        model=settings.openai_chat_model,
        temperature=0,
        messages=[
            {"role": "system", "content": RAG_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": RAG_USER_PROMPT_TEMPLATE.format(
                    question=question,
                    context=context,
                ),
            },
        ],
    )

    answer = (
        response.choices[0].message.content or "I do not know based on the available documents."
    )

    return RagAnswer(
        answer=answer.strip(),
        citations=build_citations(results),
        retrieved_chunks=len(results),
    )
