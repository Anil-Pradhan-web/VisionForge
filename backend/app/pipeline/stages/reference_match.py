# backend/app/pipeline/stages/reference_match.py
"""
Stage 3 — Reference Intelligence (Anil, W2 D2).

Embedding + vector search against the Golden Reference Repository:
  1. Generate a normalized embedding for the primary inspection image
     (Gemini 1-shot -> local OpenCLIP fallback — handled by embedding_service).
  2. Search the FAISS index for the most similar golden image.
  3. Select the best match above SIMILARITY_THRESHOLD (0.75).
  4. Load the golden reference from the DB and attach it to WorkingMemory.

Outcomes: passed (pairing locked in) | flagged (below threshold / not found
-> manual review) | failed (embedding generation broke).
"""
from __future__ import annotations

import asyncio
import logging
import uuid
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.core.database import AsyncSessionLocal
from app.models.product import GoldenReference
from app.pipeline.stages.roi_scheduler import infer_product_type
from app.pipeline.state import InspectionState
from app.services.embedding_service import EmbeddingDimensionMismatch, embedding_service
from app.shared.memory import PipelineStageName, StageResult
from app.utils.image_utils import load_pil_image

logger = logging.getLogger("app.pipeline.reference_match")


async def run_reference_match(
    state: InspectionState,
    db: AsyncSession | None = None,
) -> StageResult:
    """
    Stage 3 entrypoint. Uses the first inspection image (quality stage has
    already guaranteed all images are usable). On success, WorkingMemory holds
    golden_reference_id + golden_image_path + similarity_score for Stage 4.
    """
    inspection_id = state.memory.inspection_id
    paths = state.memory.image_paths
    if not paths:
        return await state.record_stage(
            StageResult(
                stage=PipelineStageName.REFERENCE_MATCH,
                status="failed",
                error="No inspection image available for reference matching",
            )
        )
    primary_path = paths[0]

    # 1. Generate the query embedding and search against the golden index
    # (with offline 512D OpenCLIP companion fallback when a Gemini index loses internet)
    used_offline_clip = False
    embedding_provider = getattr(embedding_service, "provider", None) or "clip"
    try:
        pil_img = await asyncio.to_thread(load_pil_image, primary_path)
        if hasattr(embedding_service, "generate_embedding_for_index") and getattr(embedding_service, "_provider", None):
            query_embedding, embedding_provider = await asyncio.to_thread(embedding_service.generate_embedding_for_index, pil_img)
        else:
            query_embedding = await asyncio.to_thread(embedding_service.generate_embedding, pil_img)
        candidates: list[tuple[str, float]] = await asyncio.to_thread(embedding_service.search, query_embedding, 5)
    except EmbeddingDimensionMismatch as exc:
        logger.error("Dimension mismatch during vector search: %s", exc)
        return await state.record_stage(
            StageResult(
                stage=PipelineStageName.REFERENCE_MATCH,
                status="flagged",
                data={"reason": "embedding_dimension_mismatch", "error": str(exc)},
                error="Embedding dimension mismatch against golden index — manual review required",
            )
        )
    except Exception as exc:
        # Attempt offline 512D OpenCLIP fallback if primary Gemini index failed due to connectivity/quota
        if (
            getattr(embedding_service, "_provider", None) == "gemini"
            and hasattr(embedding_service, "search_clip_fallback")
        ):
            try:
                fallback_svc = getattr(embedding_service, "_clip_fallback", None)
                if fallback_svc is None or fallback_svc.index_size == 0:
                    refs: list[tuple[str, str]] = []
                    if db is not None:
                        rows = (await db.execute(select(GoldenReference.image_path, GoldenReference.id))).all()
                        refs = [(r[0], str(r[1])) for r in rows if r[0]]
                    elif AsyncSessionLocal is not None:
                        async with AsyncSessionLocal() as session:
                            rows = (await session.execute(select(GoldenReference.image_path, GoldenReference.id))).all()
                            refs = [(r[0], str(r[1])) for r in rows if r[0]]
                    if refs:
                        rebuilt_count = await asyncio.to_thread(embedding_service.rebuild_clip_fallback, refs)
                        if rebuilt_count > 0:
                            try:
                                await asyncio.to_thread(embedding_service.save_index, settings.FAISS_INDEX_PATH)
                            except Exception:
                                pass
                pil_img_fb = await asyncio.to_thread(load_pil_image, primary_path)
                candidates = await asyncio.to_thread(embedding_service.search_clip_fallback, pil_img_fb, 5)
                if candidates:
                    used_offline_clip = True
                    embedding_provider = "clip_offline_fallback"
                    reasons = list(state.memory.offline_reasons)
                    reasons.append(f"stage3_reference_match: {exc}")
                    await state.memory.update(degraded_offline=True, offline_reasons=reasons)
                    logger.warning(
                        "Stage 3 offline OpenCLIP fallback active for inspection %s (primary failed: %s)",
                        inspection_id,
                        exc,
                    )
                else:
                    raise exc
            except Exception as fb_exc:
                logger.exception("Embedding generation failed (online & CLIP fallback) for inspection %s", inspection_id)
                return await state.record_stage(
                    StageResult(
                        stage=PipelineStageName.REFERENCE_MATCH,
                        status="failed",
                        error=f"Embedding generation failed: {fb_exc}",
                    )
                )
        else:
            logger.exception("Embedding generation failed for inspection %s", inspection_id)
            return await state.record_stage(
                StageResult(
                    stage=PipelineStageName.REFERENCE_MATCH,
                    status="failed",
                    error=f"Embedding generation failed: {exc}",
                )
            )

    if not candidates:
        return await state.record_stage(
            StageResult(
                stage=PipelineStageName.REFERENCE_MATCH,
                status="flagged",
                data={"reason": "no_golden_references_indexed"},
                error="Golden reference index is empty — upload golden images first",
            )
        )

    best_id, best_score = candidates[0]
    detail: dict[str, Any] = {
        "primary_image": primary_path,
        "best_score": round(best_score, 4),
        "threshold": settings.SIMILARITY_THRESHOLD,
        "embedding_provider": embedding_provider,
        "degraded_offline": used_offline_clip,
        "candidates": [
            {"reference_id": cid, "score": round(float(score), 4)} for cid, score in candidates
        ],
    }

    # 3. Threshold gate — below it we do NOT pair; manual review instead
    if best_score < settings.SIMILARITY_THRESHOLD:
        detail["reason"] = "below_similarity_threshold"
        logger.warning(
            "Stage 3 Reference Match flagged: best similarity %.4f < threshold %.2f (reference_id=%s)",
            best_score,
            settings.SIMILARITY_THRESHOLD,
            best_id,
        )
        return await state.record_stage(
            StageResult(
                stage=PipelineStageName.REFERENCE_MATCH,
                status="flagged",
                data=detail,
                error=(
                    f"Best golden match score {best_score:.3f} below threshold "
                    f"{settings.SIMILARITY_THRESHOLD} — marked for manual review"
                ),
            )
        )

    # 4. Resolve the golden reference record from the DB
    try:
        reference_id = uuid.UUID(best_id)
    except ValueError:
        return await state.record_stage(
            StageResult(
                stage=PipelineStageName.REFERENCE_MATCH,
                status="failed",
                data=detail,
                error=f"Malformed reference id in FAISS index: {best_id!r}",
            )
        )

    if db is not None:
        result = await db.execute(
            select(GoldenReference).where(GoldenReference.id == reference_id)
        )
        golden = result.scalar_one_or_none()
    else:
        async with AsyncSessionLocal() as session:
            result = await session.execute(
                select(GoldenReference).where(GoldenReference.id == reference_id)
            )
            golden = result.scalar_one_or_none()
    if golden is None:
        detail["reason"] = "golden_reference_missing"
        return await state.record_stage(
            StageResult(
                stage=PipelineStageName.REFERENCE_MATCH,
                status="flagged",
                data=detail,
                error=f"Matched reference {reference_id} no longer exists in DB",
            )
        )

    # 5. Lock in the pairing
    golden_meta = golden.meta or {}
    matched_product_type = golden_meta.get("product_type") or infer_product_type(golden.part_id).value
    declared_product_type = state.memory.product_type

    category_mismatch = False
    if declared_product_type and declared_product_type.lower().strip() != matched_product_type.lower().strip():
        category_mismatch = True
        logger.warning(
            "Stage 3 Category Mismatch on inspection %s: declared product_type='%s' but visual embedding matched '%s' (part_id=%s, score=%.4f)",
            inspection_id,
            declared_product_type,
            matched_product_type,
            golden.part_id,
            best_score,
        )

    await state.memory.update(
        similarity_score=float(best_score),
        golden_reference_id=golden.id,
        golden_image_path=golden.image_path,
        part_code=golden.part_id,
        product_type=matched_product_type,
        declared_product_type=declared_product_type,
        hardware_category_mismatch=category_mismatch,
    )

    logger.info(
        "Stage 3 Reference Match locked in for inspection %s: matched part_id=%s ('%s'), similarity=%.4f (threshold=%.2f)",
        inspection_id,
        golden.part_id,
        golden.part_name,
        best_score,
        settings.SIMILARITY_THRESHOLD,
    )

    detail["matched_reference"] = {
        "id": str(golden.id),
        "part_id": golden.part_id,
        "part_name": golden.part_name,
        "view_angle": golden.view_angle,
        "image_path": golden.image_path,
    }
    if category_mismatch:
        detail["category_mismatch"] = {
            "declared_product_type": declared_product_type,
            "matched_product_type": matched_product_type,
            "warning": (
                f"Declared product type is '{declared_product_type}', but visual embedding "
                f"matched '{matched_product_type}' ({golden.part_name})."
            ),
        }
    return await state.record_stage(
        StageResult(
            stage=PipelineStageName.REFERENCE_MATCH,
            status="passed",
            data=detail,
        )
    )
