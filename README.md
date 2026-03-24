# knowledgeflow-rag

Assistant RAG documentaire en Python, orienté PME, support interne et e-commerce.

## Cas d’usage

- support client e-commerce
- FAQ produits
- documentation opérationnelle
- procédures internes
- help center
- assistant interne ops / support / sales

## Stack

- Python 3.12
- FastAPI
- OpenAI API
- ChromaDB
- pypdf
- pytest
- ruff
- Docker

## Fonctionnalités

- chargement de documents `.pdf` et `.txt`
- chunking propre orienté paragraphes
- indexation persistante avec ChromaDB
- recherche sémantique
- génération de réponse via OpenAI
- citations utiles :
  - source
  - page
  - chunk
  - extrait
- UI minimale pour démonstration client

## Structure

```text
knowledgeflow-rag/
├── .gitignore
├── .env.example
├── pyproject.toml
├── README.md
├── Dockerfile
├── docker-compose.yml
├── docs/
├── data/
├── src/knowledgeflow_rag/
│   ├── api_schemas.py
│   ├── chunking.py
│   ├── cli.py
│   ├── dependencies.py
│   ├── document_loader.py
│   ├── id_utils.py
│   ├── logging_config.py
│   ├── main.py
│   ├── openai_client.py
│   ├── rag.py
│   ├── settings.py
│   ├── vectorstore.py
│   └── static/index.html
└── tests/

Installation locale

python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[dev]"
cp .env.example .env

Varibales d'environnement

APP_NAME=knowledgeflow-rag
APP_ENV=dev
APP_HOST=0.0.0.0
APP_PORT=8000
LOG_LEVEL=INFO

OPENAI_API_KEY=your_openai_api_key_here
OPENAI_CHAT_MODEL=gpt-4.1-mini
OPENAI_EMBEDDING_MODEL=text-embedding-3-small

CHROMA_DIR=./data/chroma
DATA_DIR=./data

Lancer L'API

uvicorn knowledgeflow_rag.main:app --reload

Lancer l'UI

http://127.0.0.1:8000

Indexer un document 

knowledgeflow-rag index-pdf data/your-file.pdf

Poser une question

knowledgeflow-rag ask "What is the return policy?"

Docker 

docker compose build

Run

docker compose up

Application sera diponible sur : 

http://127.0.0.1:8000

Tests

pytest
ruff check .


Positionnement produit 

Ce projet vise un RAG :
simple à démontrer
crédible pour une PME
facile à étendre
orienté ROI métier
non ciblé juridique


---

## Validation

```bash
source .venv/bin/activate
pytest
ruff check .
docker compose build
docker compose up

puis ouvre :

http://127.0.0.1:8000

