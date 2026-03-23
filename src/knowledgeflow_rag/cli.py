from __future__ import annotations

import argparse
import json

from knowledgeflow_rag.chunking import chunk_document
from knowledgeflow_rag.document_loader import load_pdf
from knowledgeflow_rag.rag import generate_answer
from knowledgeflow_rag.settings import get_settings
from knowledgeflow_rag.vectorstore import search_chunks, upsert_chunks


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="knowledgeflow-rag CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    inspect_parser = subparsers.add_parser("inspect-pdf", help="Inspect a PDF file")
    inspect_parser.add_argument("path", help="Path to the PDF file")

    chunk_parser = subparsers.add_parser("inspect-chunks", help="Inspect chunks from a PDF file")
    chunk_parser.add_argument("path", help="Path to the PDF file")
    chunk_parser.add_argument("--chunk-size", type=int, default=900)
    chunk_parser.add_argument("--chunk-overlap", type=int, default=120)

    index_parser = subparsers.add_parser("index-pdf", help="Index chunks from a PDF file")
    index_parser.add_argument("path", help="Path to the PDF file")
    index_parser.add_argument("--chunk-size", type=int, default=900)
    index_parser.add_argument("--chunk-overlap", type=int, default=120)

    search_parser = subparsers.add_parser("search", help="Semantic search in indexed chunks")
    search_parser.add_argument("query", help="User query")
    search_parser.add_argument("--limit", type=int, default=5)

    ask_parser = subparsers.add_parser("ask", help="Ask a question using the RAG pipeline")
    ask_parser.add_argument("question", help="User question")
    ask_parser.add_argument("--limit", type=int, default=5)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "inspect-pdf":
        document = load_pdf(args.path)
        payload = {
            "source": document.source,
            "page_count": document.page_count,
            "char_count": document.char_count,
            "pages": [
                {
                    "page_number": page.page_number,
                    "char_count": page.char_count,
                    "preview": page.text[:300],
                }
                for page in document.pages
            ],
        }
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return

    if args.command == "inspect-chunks":
        document = load_pdf(args.path)
        chunks = chunk_document(
            document,
            chunk_size=args.chunk_size,
            chunk_overlap=args.chunk_overlap,
        )
        payload = {
            "source": document.source,
            "chunk_count": len(chunks),
            "chunks": [
                {
                    "chunk_id": chunk.chunk_id,
                    "chunk_index": chunk.chunk_index,
                    "page_number": chunk.page_number,
                    "char_count": chunk.char_count,
                    "excerpt": chunk.excerpt,
                }
                for chunk in chunks
            ],
        }
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return

    if args.command == "index-pdf":
        settings = get_settings()
        document = load_pdf(args.path)
        chunks = chunk_document(
            document,
            chunk_size=args.chunk_size,
            chunk_overlap=args.chunk_overlap,
        )
        indexed_count = upsert_chunks(chunks=chunks, settings=settings)
        payload = {
            "source": document.source,
            "chunk_count": len(chunks),
            "indexed_count": indexed_count,
        }
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return

    if args.command == "search":
        settings = get_settings()
        results = search_chunks(
            query=args.query,
            settings=settings,
            limit=args.limit,
        )
        payload = {
            "query": args.query,
            "result_count": len(results),
            "results": [
                {
                    "chunk_id": item.chunk_id,
                    "source": item.source,
                    "page_number": item.page_number,
                    "chunk_index": item.chunk_index,
                    "distance": item.distance,
                    "excerpt": item.excerpt,
                }
                for item in results
            ],
        }
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return

    if args.command == "ask":
        settings = get_settings()
        result = generate_answer(
            question=args.question,
            settings=settings,
            limit=args.limit,
        )
        payload = {
            "question": args.question,
            "answer": result.answer,
            "retrieved_chunks": result.retrieved_chunks,
            "citations": [
                {
                    "chunk_id": item.chunk_id,
                    "source": item.source,
                    "page_number": item.page_number,
                    "chunk_index": item.chunk_index,
                    "excerpt": item.excerpt,
                }
                for item in result.citations
            ],
        }
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return


if __name__ == "__main__":
    main()
