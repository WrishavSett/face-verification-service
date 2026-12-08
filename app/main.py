"""FastAPI application entry point."""

from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.v1.routes import enroll, verify
from app.core.config import settings
from app.core.error_handlers import register_error_handlers
from app.core.logger import get_logger
from app.services.face_service import load_models
from app.utils.model_files import DETECTOR, RECOGNIZER

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the face models at startup and log service startup and shutdown.

    Loading the models here means the first request does not pay for it.

    Args:
        app: The FastAPI application.

    Yields:
        Control to the application while it serves requests.
    """
    logger.info("Loading face models '%s' and '%s'", DETECTOR.name, RECOGNIZER.name)
    load_models()
    logger.info("%s ready, similarity threshold %.2f", settings.PROJECT_NAME, settings.SIMILARITY_THRESHOLD)
    yield
    logger.info("%s shutting down", settings.PROJECT_NAME)


app = FastAPI(title=settings.PROJECT_NAME, lifespan=lifespan)

register_error_handlers(app)

app.include_router(verify.router, prefix=settings.API_V1_PREFIX)

app.include_router(enroll.router, prefix=settings.API_V1_PREFIX)


@app.get("/health")
async def health():
    """Report that the service is up, with its model and threshold.

    Returns:
        Service status, face model names and similarity threshold.
    """
    return {
        "status": "ok",
        "model": f"{DETECTOR.name} + {RECOGNIZER.name}",
        "threshold": settings.SIMILARITY_THRESHOLD,
    }