from __future__ import annotations

from dataclasses import dataclass

import chromadb
from chromadb.api.models.Collection import Collection

from knowledgeflow_rag.chunking import DocumentChunk
from knowledgeflow_rag.openai_client import embed_query, embed_texts
from knowledgeflow_rag.settings import Settings

COLLECTION_NAME = "knowledgeflow_chunks"


@dataclass(slots=True)
class SearchResult:
    chunk_id: str
    source: str
    page_number: int
    chunk_index: int
    text: str
    excerpt: str
    distance: float


def build_chroma_client(settings: Settings) -> chromadb.PersistentClient:
    return chromadb.PersistentClient(path=str(settings.chroma_dir))


def get_or_create_collection(
    settings: Settings,
    *,
    collection_name: str = COLLECTION_NAME,
) -> Collection:
    client = build_chroma_client(settings)
    return client.get_or_create_collection(name=collection_name)


def chunk_to_metadata(chunk: DocumentChunk) -> dict[str, str | int]:
    return {
        "chunk_id": chunk.chunk_id,
        "source": chunk.source,
        "page_number": chunk.page_number,
        "chunk_index": chunk.chunk_index,
        "excerpt": chunk.excerpt,
    }


def upsert_chunks(
    *,
    chunks: list[DocumentChunk],
    settings: Settings,
    collection_name: str = COLLECTION_NAME,
) -> int:
    if not chunks:
        return 0

    collection = get_or_create_collection(settings, collection_name=collection_name)
    from knowledgeflow_rag.openai_client import build_openai_client

    client = build_openai_client(settings)
    texts = [chunk.text for chunk in chunks]
    embeddings = embed_texts(
        client=client,
        texts=texts,
        model=settings.openai_embedding_model,
    )

    collection.upsert(
        ids=[chunk.chunk_id for chunk in chunks],
        documents=texts,
        metadatas=[chunk_to_metadata(chunk) for chunk in chunks],
        embeddings=embeddings,
    )
    return len(chunks)


def search_chunks(
    *,
    query: str,
    settings: Settings,
    limit: int = 5,
    collection_name: str = COLLECTION_NAME,
) -> list[SearchResult]:
    collection = get_or_create_collection(settings, collection_name=collection_name)

    from knowledgeflow_rag.openai_client import build_openai_client

    client = build_openai_client(settings)
    query_embedding = embed_query(
        client=client,
        text=query,
        model=settings.openai_embedding_model,
    )

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=limit,
    )

    ids = results.get("ids", [[]])[0]
    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    output: list[SearchResult] = []
    for chunk_id, document, metadata, distance in zip(
        ids, documents, metadatas, distances, strict=False
    ):
        if metadata is None:
            continue

        output.append(
            SearchResult(
                chunk_id=chunk_id,
                source=str(metadata["source"]),
                page_number=int(metadata["page_number"]),
                chunk_index=int(metadata["chunk_index"]),
                text=document,
                excerpt=str(metadata["excerpt"]),
                distance=float(distance),
            )
        )

    return output
