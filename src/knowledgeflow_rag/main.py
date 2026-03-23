import logging
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI

from knowledgeflow_rag.api_schemas import HealthResponse
from knowledgeflow_rag.dependencies import get_app_settings
from knowledgeflow_rag.logging_config import configure_logging
from knowledgeflow_rag.settings import Settings

logger = logging.getLogger(__name__)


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


@app.get("/health", response_model=HealthResponse)
def health(settings: Settings = Depends(get_app_settings)) -> HealthResponse:
    return HealthResponse(status="ok", app=settings.app_name)
