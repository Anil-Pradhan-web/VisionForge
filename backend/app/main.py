from __future__ import annotations

import logging
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from PIL import Image

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.core.database import AsyncSessionLocal, check_db_connection, dispose_engine, get_db, init_db
from app.core.exceptions import register_exception_handlers
from app.core.security import assert_inspection_access, get_current_user_read_or_cookie
from app.models.inspection import Inspection, InspectionStatus
from app.models.user import User, UserRole
from app.routers import analytics, auth, inspections, products, reports, system, vendors
from app.services.embedding_service import embedding_service
from app.shared.llm_client import shutdown_llm_client
from app.utils.file_utils import UploadValidationError, resolve_safe_subpath

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s — %(message)s",
)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logger = logging.getLogger(__name__)

settings = get_settings()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup / shutdown events."""
    settings.validate_security_settings()
    Image.MAX_IMAGE_PIXELS = settings.MAX_IMAGE_PIXELS
    logger.info("Starting %s v%s (env=%s)", settings.APP_NAME, settings.APP_VERSION, settings.ENVIRONMENT)

    # Ensure data directories exist
    for dir_path in [
        settings.UPLOAD_DIR,
        settings.GOLDEN_IMAGE_DIR,
        settings.FAISS_INDEX_DIR,
        settings.ROI_TEMPLATE_DIR,
        settings.YOLO_WEIGHTS_DIR,
        settings.REPORTS_DIR,
    ]:
        Path(dir_path).mkdir(parents=True, exist_ok=True)

    # Initialize database tables and seed demo users/vendors
    try:
        await init_db()
        logger.info("Database tables and seed data initialized successfully")
        if AsyncSessionLocal is not None:
            async with AsyncSessionLocal() as session:
                await session.execute(
                    update(Inspection)
                    .where(Inspection.status.in_([InspectionStatus.PROCESSING, InspectionStatus.PENDING]))
                    .values(
                        status=InspectionStatus.FAILED,
                        error_message="Pipeline execution interrupted by server restart or power loss",
                    )
                )
                await session.commit()
                logger.info("Reconciled any stale pending/processing inspections")
    except Exception as e:
        logger.warning("Database initialization deferred: %s", e)

    # Try to load existing FAISS index
    embedding_service.load_index(settings.FAISS_INDEX_PATH)

    yield

    # Shutdown
    try:
        await shutdown_llm_client()
    except Exception as exc:
        logger.debug("LLM client shutdown error: %s", exc)
    await dispose_engine()
    logger.info("Shutdown complete")


app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# ── Middleware ─────────────────────────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.middleware("http")
async def add_security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    return response


# ── Exception Handlers ────────────────────────────────────────────────────────
register_exception_handlers(app)

# ── Routers ───────────────────────────────────────────────────────────────────
API_PREFIX = "/api/v1"
app.include_router(auth.router, prefix=API_PREFIX)
app.include_router(products.router, prefix=API_PREFIX)
app.include_router(vendors.router, prefix=API_PREFIX)
app.include_router(inspections.router, prefix=API_PREFIX)
app.include_router(reports.router, prefix=API_PREFIX)
app.include_router(analytics.router, prefix=API_PREFIX)
app.include_router(system.router, prefix=API_PREFIX)


# ── Authenticated Static File Serving ─────────────────────────────────────────
upload_path = Path(settings.UPLOAD_DIR)
upload_path.mkdir(parents=True, exist_ok=True)

golden_path = Path(settings.GOLDEN_IMAGE_DIR)
golden_path.mkdir(parents=True, exist_ok=True)


@app.get("/static/uploads/{file_path:path}")
async def serve_upload_image(
    file_path: str,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user_read_or_cookie),
):
    try:
        target = resolve_safe_subpath(settings.UPLOAD_DIR, file_path)
    except UploadValidationError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc

    if current_user.role != UserRole.ADMIN:
        rel_parts = Path(file_path).parts
        if len(rel_parts) < 2:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Not authorized")
        try:
            inspection_id = uuid.UUID(rel_parts[0])
        except ValueError:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Image not found")
        res = await db.execute(select(Inspection).where(Inspection.id == inspection_id))
        inspection = res.scalar_one_or_none()
        if inspection is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Image not found")
        assert_inspection_access(inspection, current_user)

    if not target.is_file():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Image not found")
    return FileResponse(path=str(target))


@app.get("/static/golden/{file_path:path}")
async def serve_golden_image(
    file_path: str,
    _user: User = Depends(get_current_user_read_or_cookie),
):
    try:
        target = resolve_safe_subpath(settings.GOLDEN_IMAGE_DIR, file_path)
    except UploadValidationError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc

    if not target.is_file():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Image not found")
    return FileResponse(path=str(target))


# ── Health & Readiness Checks ─────────────────────────────────────────────────
@app.get("/health")
async def health_check():
    return {"status": "healthy", "app": settings.APP_NAME, "version": settings.APP_VERSION}


@app.get("/ready")
async def readiness_check():
    db_ok = await check_db_connection()
    weights_path = Path(settings.YOLO_WEIGHTS_DIR) / "component_detector.pt"
    faiss_vectors = embedding_service.index_size
    payload = {
        "status": "ready" if (db_ok and faiss_vectors > 0 and weights_path.is_file()) else ("degraded" if db_ok else "unhealthy"),
        "database": db_ok,
        "faiss_vectors": faiss_vectors,
        "embedding_provider": embedding_service.provider,
        "yolo_weights_present": weights_path.is_file(),
    }
    if not db_ok:
        return JSONResponse(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, content=payload)
    return payload


@app.get("/")
async def root():
    return {
        "name": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "docs": "/docs",
    }
