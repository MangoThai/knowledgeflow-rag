# knowledgeflow-rag

Assistant RAG documentaire en Python pour PME, orienté support interne, support e-commerce, FAQ produits, procédures internes et help center.

## Stack

- Python 3.12
- FastAPI
- OpenAI API
- ChromaDB
- pypdf
- pytest
- ruff

## Démarrage rapide

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[dev]"
cp .env.example .env
uvicorn src.knowledgeflow_rag.main:app --reload