from __future__ import annotations

from openai import OpenAI

from knowledgeflow_rag.settings import Settings


def build_openai_client(settings: Settings) -> OpenAI:
    if not settings.openai_api_key:
        msg = "OPENAI_API_KEY is missing."
        raise ValueError(msg)

    return OpenAI(api_key=settings.openai_api_key)


def embed_texts(
    client: OpenAI,
    texts: list[str],
    model: str,
) -> list[list[float]]:
    if not texts:
        return []

    response = client.embeddings.create(
        model=model,
        input=texts,
    )
    return [item.embedding for item in response.data]


def embed_query(
    client: OpenAI,
    text: str,
    model: str,
) -> list[float]:
    embeddings = embed_texts(client=client, texts=[text], model=model)
    return embeddings[0]
