from __future__ import annotations

import argparse
import json

from knowledgeflow_rag.chunking import chunk_document
from knowledgeflow_rag.document_loader import load_pdf


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="knowledgeflow-rag CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    inspect_parser = subparsers.add_parser("inspect-pdf", help="Inspect a PDF file")
    inspect_parser.add_argument("path", help="Path to the PDF file")

    chunk_parser = subparsers.add_parser("inspect-chunks", help="Inspect chunks from a PDF file")
    chunk_parser.add_argument("path", help="Path to the PDF file")
    chunk_parser.add_argument("--chunk-size", type=int, default=900)
    chunk_parser.add_argument("--chunk-overlap", type=int, default=120)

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


if __name__ == "__main__":
    main()
