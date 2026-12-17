from __future__ import annotations

import asyncio
import uuid
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from PIL import Image
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.core.database import get_db
from app.core.security import get_current_user, require_roles
from app.models.product import GoldenReference
from app.models.user import UserRole
from app.schemas.product import GoldenReferenceCreate, GoldenReferenceResponse
from app.services.embedding_service import embedding_service
from app.utils.file_utils import (
    UploadValidationError,
    resolve_contained_path,
    resolve_safe_subpath,
    sanitize_slug,
    save_upload_file,
    validate_image_extension,
)

settings = get_settings()

router = APIRouter(prefix="/products", tags=["Products"])


@router.get("", response_model=list[GoldenReferenceResponse])
@router.get("/", response_model=list[GoldenReferenceResponse], include_in_schema=False)
async def list_golden_references(
    skip: int = 0,
    limit: int = 50,
    db: AsyncSession = Depends(get_db),
    _user=Depends(get_current_user),
):
    result = await db.execute(
        select(GoldenReference).offset(skip).limit(limit)
    )
    return result.scalars().all()


@router.get("/{reference_id}", response_model=GoldenReferenceResponse)
async def get_golden_reference(
    reference_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
    _user=Depends(get_current_user),
):
    result = await db.execute(
        select(GoldenReference).where(GoldenReference.id == reference_id)
    )
    ref = result.scalar_one_or_none()
    if ref is None:
        raise HTTPException(status_code=404, detail="Golden reference not found")
    return ref


@router.post("/upload", response_model=GoldenReferenceResponse, status_code=status.HTTP_201_CREATED)
async def upload_golden_reference(
    image: UploadFile = File(...),
    product_type: str = Form(...),
    part_name: str = Form(...),
    part_code: str = Form(...),
    view_angle: str = Form("front"),
    description: Optional[str] = Form(None),
    db: AsyncSession = Depends(get_db),
    _user=Depends(require_roles(UserRole.ADMIN)),
):
    """Upload and index a golden reference image into FAISS and database."""
    allowed_exts = {".jpg", ".jpeg", ".png", ".webp"}
    if not validate_image_extension(image.filename, allowed_exts):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported image file: {image.filename}. Allowed: {allowed_exts}",
        )

    try:
        clean_code = sanitize_slug(part_code, "part_code").upper()
        raw_product_type = (product_type or "").strip().lower()
        if "/" in raw_product_type or "\\" in raw_product_type or ".." in raw_product_type:
            raise UploadValidationError("Invalid product_type: path characters are not permitted", status_code=400)
        safe_product_slug = sanitize_slug(raw_product_type.replace(" ", "_"), "product_type")
    except UploadValidationError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc

    ref_id = uuid.uuid4()
    golden_dir = Path(settings.GOLDEN_IMAGE_DIR)
    golden_dir.mkdir(parents=True, exist_ok=True)

    saved_tmp: Path | None = None
    dest_path: Path | None = None
    try:
        saved_tmp = Path(
            await save_upload_file(
                image,
                str(golden_dir),
                max_bytes=settings.MAX_UPLOAD_SIZE_BYTES,
                allowed_extensions=allowed_exts,
                max_pixels=settings.MAX_IMAGE_PIXELS,
            )
        )
        dest_filename = f"{clean_code.lower().replace('-', '_')}_{ref_id.hex[:8]}{saved_tmp.suffix.lower()}"
        dest_path = resolve_safe_subpath(golden_dir, dest_filename)
        saved_tmp.replace(dest_path)
    except UploadValidationError as exc:
        for candidate in (saved_tmp, dest_path):
            if candidate is not None and candidate.exists():
                candidate.unlink()
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc

    # Compute embedding and insert into FAISS index
    try:
        with Image.open(dest_path) as opened_img:
            pil_img = opened_img.convert("RGB")
        embedding, provider = await asyncio.to_thread(embedding_service.generate_embedding_for_index, pil_img)
        embedding_service.add_to_index(embedding, str(ref_id), provider=provider)
        if provider == "gemini":
            try:
                await asyncio.to_thread(embedding_service.sync_clip_fallback_add, pil_img, str(ref_id))
            except Exception:
                pass
        embedding_service.save_index(settings.FAISS_INDEX_PATH)
    except Exception as exc:
        if dest_path is not None and dest_path.exists():
            dest_path.unlink()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to generate embedding or index image: {exc}",
        ) from exc

    # Check for matching ROI template
    template_name = f"{safe_product_slug}_{clean_code.lower().replace('-', '_')}.json"
    template_file = resolve_safe_subpath(settings.ROI_TEMPLATE_DIR, template_name)
    roi_path = str(template_file) if template_file.exists() else None

    ref = GoldenReference(
        id=ref_id,
        part_id=clean_code,
        part_name=part_name.strip(),
        image_path=str(dest_path),
        view_angle=view_angle,
        description=description or f"{product_type.capitalize()} standard reference",
        embedding_id=str(ref_id),
        roi_template_path=roi_path,
        meta={"product_type": product_type.strip().lower()},
    )
    db.add(ref)
    await db.commit()
    await db.refresh(ref)
    return ref


@router.post("", response_model=GoldenReferenceResponse, status_code=status.HTTP_201_CREATED)
@router.post("/", response_model=GoldenReferenceResponse, status_code=status.HTTP_201_CREATED, include_in_schema=False)
async def create_golden_reference(
    body: GoldenReferenceCreate,
    db: AsyncSession = Depends(get_db),
    _user=Depends(require_roles(UserRole.ADMIN)),
):
    try:
        safe_part_id = sanitize_slug(body.part_id, "part_id").upper()
        safe_img_path = resolve_contained_path(settings.GOLDEN_IMAGE_DIR, body.image_path)
        safe_roi_path = (
            resolve_contained_path(settings.ROI_TEMPLATE_DIR, body.roi_template_path)
            if body.roi_template_path
            else None
        )
    except UploadValidationError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc

    ref = GoldenReference(
        part_id=safe_part_id,
        part_name=body.part_name,
        view_angle=body.view_angle,
        description=body.description,
        image_path=str(safe_img_path),
        roi_template_path=str(safe_roi_path) if safe_roi_path is not None else None,
    )
    db.add(ref)
    await db.commit()
    await db.refresh(ref)
    return ref


@router.delete("/{reference_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_golden_reference(
    reference_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
    _user=Depends(require_roles(UserRole.ADMIN)),
):
    result = await db.execute(
        select(GoldenReference).where(GoldenReference.id == reference_id)
    )
    ref = result.scalar_one_or_none()
    if ref is None:
        raise HTTPException(status_code=404, detail="Golden reference not found")

    image_path = ref.image_path

    # Remove from FAISS index if present
    try:
        embedding_service.remove_from_index(str(reference_id))
        embedding_service.save_index(settings.FAISS_INDEX_PATH)
    except Exception:
        pass

    await db.delete(ref)
    await db.commit()

    if image_path:
        try:
            safe_img = resolve_contained_path(settings.GOLDEN_IMAGE_DIR, image_path)
            other_ref = await db.execute(
                select(GoldenReference.id).where(GoldenReference.image_path == image_path)
            )
            if other_ref.first() is None and safe_img.is_file():
                safe_img.unlink()
        except Exception:
            pass
