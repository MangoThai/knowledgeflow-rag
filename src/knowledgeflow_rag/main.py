import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI
from fastapi.responses import FileResponse

from knowledgeflow_rag.api_schemas import AskRequest, AskResponse, CitationResponse, HealthResponse
from knowledgeflow_rag.dependencies import get_app_settings
from knowledgeflow_rag.logging_config import configure_logging
from knowledgeflow_rag.rag import generate_answer
from knowledgeflow_rag.settings import Settings

logger = logging.getLogger(__name__)
BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
INDEX_HTML = STATIC_DIR / "index.html"


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_app_settings()
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    settings.chroma_dir.mkdir(parents=True, exist_ok=True)
    configure_logging(settings.log_level)
    logger.info("Starting %s in %s mode", settings.app_name, settings.app_env)
    yield
    logger.info("Stopping %s", settings.app_name)


app = FastAPI(
    title="knowledgeflow-rag",
    version="0.1.0",
    lifespan=lifespan,
)

SettingsDep = Annotated[Settings, Depends(get_app_settings)]


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(INDEX_HTML)


@app.get("/health", response_model=HealthResponse)
def health(settings: SettingsDep) -> HealthResponse:
    return HealthResponse(status="ok", app=settings.app_name)


@app.post("/ask", response_model=AskResponse)
def ask(payload: AskRequest, settings: SettingsDep) -> AskResponse:
    result = generate_answer(
        question=payload.question,
        settings=settings,
        limit=payload.limit,
    )

    return AskResponse(
        answer=result.answer,
        citations=[
            CitationResponse(
                chunk_id=item.chunk_id,
                source=item.source,
                page_number=item.page_number,
                chunk_index=item.chunk_index,
                excerpt=item.excerpt,
            )
            for item in result.citations
        ],
        retrieved_chunks=result.retrieved_chunks,
    )
