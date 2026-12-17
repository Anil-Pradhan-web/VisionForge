# backend/app/pipeline/stages/evidence_execution.py
"""

Per VisionForge.md Section 4 Stage 5 & Section 1:
  - Consumes Stage 4 ROIExecutionPlan and ROITemplate from WorkingMemory.
  - Crops paired Golden ROI and Inspection ROI images using exact bounding boxes.
  - Distributes only the cropped Golden ROI & Inspection ROI image pairs to specialized agents.
  - Executes batches in parallel respecting priority order (critical ROIs first).
  - Collects standardized AgentResult from each agent and stores findings into EvidenceStore
    via state.append_evidence().
  - Isolates errors per ROI/agent so failures do not abort the entire pipeline.
  - Records StageResult for Stage 5.
"""
from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

import cv2
import numpy as np
from PIL import Image

from app.pipeline.agents.base_agent import AgentResult, BaseAgent
from app.pipeline.agents.label_agent import LabelAgent
from app.pipeline.agents.ocr_agent import OCRAgent
from app.pipeline.agents.structural_agent import StructuralAgent
from app.pipeline.agents.vlm_agent import VLMAgent
from app.pipeline.state import InspectionState
from app.shared.evidence_store import AgentType
from app.shared.memory import PipelineStageName, StageResult
from app.utils.image_utils import (
    BoundingBox,
    BoundingBoxError,
    ImageProcessingError,
    ImageSource,
    NormalizedBoundingBox,
    crop_normalized_roi_pair,
    crop_roi_pair,
    cv_to_pil,
    get_image_size,
    load_pil_image,
    pil_to_cv,
)

logger = logging.getLogger("app.pipeline.evidence_execution")

DEFAULT_MAX_CONCURRENCY = 4


_DEFAULT_AGENT_REGISTRY: dict[AgentType, BaseAgent] | None = None
_GLOBAL_INFERENCE_SEMAPHORE: asyncio.Semaphore | None = None
_VLM_SEMAPHORE: asyncio.Semaphore | None = None


def get_default_agent_registry(refresh: bool = False) -> dict[AgentType, BaseAgent]:
    """Provide the default set of initialized specialized evidence agents (cached singleton)."""
    global _DEFAULT_AGENT_REGISTRY
    if _DEFAULT_AGENT_REGISTRY is None or refresh:
        _DEFAULT_AGENT_REGISTRY = {
            AgentType.OCR: OCRAgent(),
            AgentType.LABEL: LabelAgent(),
            AgentType.STRUCTURAL: StructuralAgent(),
            AgentType.VLM: VLMAgent(),
        }
    return _DEFAULT_AGENT_REGISTRY


def get_global_inference_semaphore(max_concurrency: int = DEFAULT_MAX_CONCURRENCY) -> asyncio.Semaphore:
    """Process-wide concurrency limiter for model inference across all inspections."""
    global _GLOBAL_INFERENCE_SEMAPHORE
    if _GLOBAL_INFERENCE_SEMAPHORE is None:
        _GLOBAL_INFERENCE_SEMAPHORE = asyncio.Semaphore(max_concurrency)
    return _GLOBAL_INFERENCE_SEMAPHORE


def get_vlm_semaphore(max_concurrency: int = 2) -> asyncio.Semaphore:
    """Dedicated semaphore for VLM API calls to prevent 429 rate limit storms."""
    global _VLM_SEMAPHORE
    if _VLM_SEMAPHORE is None:
        _VLM_SEMAPHORE = asyncio.Semaphore(max_concurrency)
    return _VLM_SEMAPHORE



def _parse_bbox(bbox_data: Any) -> tuple[float, float, float, float]:
    """Extract (x, y, width, height) from dict or model."""
    if isinstance(bbox_data, dict):
        return (
            float(bbox_data.get("x", 0)),
            float(bbox_data.get("y", 0)),
            float(bbox_data.get("width", 0)),
            float(bbox_data.get("height", 0)),
        )
    if hasattr(bbox_data, "x") and hasattr(bbox_data, "y"):
        return (
            float(bbox_data.x),
            float(bbox_data.y),
            float(bbox_data.width),
            float(bbox_data.height),
        )
    raise ValueError(f"Unrecognized bounding box format: {bbox_data}")


def _crop_roi_pair_safe(
    golden_img: Image.Image,
    inspection_img: Image.Image,
    bbox_data: Any,
    coordinate_system: str,
    ref_width: int = 0,
    ref_height: int = 0,
) -> tuple[Image.Image, Image.Image, list[float]]:
    """
    Safely crop paired ROIs from golden and inspection images,
    handling coordinate normalization and boundary clamping.
    """
    x, y, w, h = _parse_bbox(bbox_data)
    is_normalized = (
        coordinate_system.lower() == "normalized"
        or (x <= 1.0 and y <= 1.0 and w <= 1.0 and h <= 1.0 and (w < 1.0 or h < 1.0))
    )

    if is_normalized:
        # Clamp normalized coordinates to [0, 1]
        nx = max(0.0, min(1.0, x))
        ny = max(0.0, min(1.0, y))
        nw = max(0.001, min(1.0 - nx, w))
        nh = max(0.001, min(1.0 - ny, h))
        norm_bbox = NormalizedBoundingBox(x=nx, y=ny, width=nw, height=nh)
        pair = crop_normalized_roi_pair(golden_img, inspection_img, norm_bbox)
        return pair.golden, pair.inspection, [nx, ny, nw, nh]

    # If reference canvas dimensions are provided, normalize with respect to reference canvas
    if ref_width > 0 and ref_height > 0:
        nx = max(0.0, min(1.0, x / ref_width))
        ny = max(0.0, min(1.0, y / ref_height))
        nw = max(0.001, min(1.0 - nx, w / ref_width))
        nh = max(0.001, min(1.0 - ny, h / ref_height))
        norm_bbox = NormalizedBoundingBox(x=nx, y=ny, width=nw, height=nh)
        pair = crop_normalized_roi_pair(golden_img, inspection_img, norm_bbox)
        return pair.golden, pair.inspection, [nx, ny, nw, nh]

    # Pixel coordinates fallback (direct pixel indexing)
    gw_size = get_image_size(golden_img)
    iw_size = get_image_size(inspection_img)
    max_w = min(gw_size.width, iw_size.width)
    max_h = min(gw_size.height, iw_size.height)

    px = max(0, min(max_w - 1, int(round(x))))
    py = max(0, min(max_h - 1, int(round(y))))
    pw = max(1, min(max_w - px, int(round(w))))
    ph = max(1, min(max_h - py, int(round(h))))

    pixel_bbox = BoundingBox(x=px, y=py, width=pw, height=ph)
    pair = crop_roi_pair(golden_img, inspection_img, pixel_bbox)
    return pair.golden, pair.inspection, [float(px), float(py), float(pw), float(ph)]


def align_inspection_to_golden(
    golden_img: Image.Image,
    inspection_img: Image.Image,
) -> tuple[Image.Image, dict[str, Any]]:
    """
    Estimate a rigid/homography warp via ORB + RANSAC to compensate for shop-floor
    translation, slight rotation, or distance offsets before ROI cropping.
    Falls back cleanly to the original inspection image if insufficient features exist
    or the computed warp is geometric nonsense.
    """
    try:
        g_cv = pil_to_cv(golden_img)
        i_cv = pil_to_cv(inspection_img)
        gh, gw = g_cv.shape[:2]
        ih, iw = i_cv.shape[:2]
        if gh < 32 or gw < 32 or ih < 32 or iw < 32:
            return inspection_img, {"aligned": False, "reason": "image_too_small"}

        g_gray = cv2.cvtColor(g_cv, cv2.COLOR_BGR2GRAY) if g_cv.ndim == 3 else g_cv
        i_gray = cv2.cvtColor(i_cv, cv2.COLOR_BGR2GRAY) if i_cv.ndim == 3 else i_cv

        if float(np.std(g_gray)) < 2.0 or float(np.std(i_gray)) < 2.0:
            return inspection_img, {"aligned": False, "reason": "low_texture"}

        # Detect ORB features at capped working resolution (<= 1024px) to keep 4K fast
        g_scale = min(1.0, 1024.0 / max(gw, gh))
        i_scale = min(1.0, 1024.0 / max(iw, ih))
        g_work = cv2.resize(g_gray, (max(16, int(round(gw * g_scale))), max(16, int(round(gh * g_scale))))) if g_scale < 1.0 else g_gray
        i_work = cv2.resize(i_gray, (max(16, int(round(iw * i_scale))), max(16, int(round(ih * i_scale))))) if i_scale < 1.0 else i_gray

        orb = cv2.ORB_create(nfeatures=1200)
        kp1, des1 = orb.detectAndCompute(i_work, None)
        kp2, des2 = orb.detectAndCompute(g_work, None)
        if des1 is None or des2 is None or len(kp1) < 12 or len(kp2) < 12:
            return inspection_img, {"aligned": False, "reason": "insufficient_keypoints"}

        matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        raw_matches = matcher.knnMatch(des1, des2, k=2)
        good_matches = []
        for pair in raw_matches:
            if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance:
                good_matches.append(pair[0])

        if len(good_matches) < 12:
            return inspection_img, {"aligned": False, "reason": "insufficient_good_matches"}

        src_pts = np.float32([kp1[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
        dst_pts = np.float32([kp2[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)
        H_work, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
        if H_work is None or mask is None:
            return inspection_img, {"aligned": False, "reason": "homography_not_found"}

        inliers = int(mask.sum())
        if inliers < 10 or (inliers / len(good_matches)) < 0.25:
            return inspection_img, {"aligned": False, "reason": "low_inlier_ratio", "inliers": inliers}

        # Rescale homography from working resolution back to full golden canvas coordinates
        s_src = np.diag([i_scale, i_scale, 1.0])
        s_dst_inv = np.diag([1.0 / g_scale, 1.0 / g_scale, 1.0])
        H_full = s_dst_inv @ H_work @ s_src

        det = float(np.linalg.det(H_full[:2, :2]))
        if not np.isfinite(det) or det < 0.35 or det > 2.8:
            return inspection_img, {"aligned": False, "reason": "degenerate_determinant", "det": round(det, 3)}

        # Validate warped corners remain plausible within canvas bounds
        corners = np.float32([[0, 0], [iw, 0], [iw, ih], [0, ih]]).reshape(-1, 1, 2)
        warped_corners = cv2.perspectiveTransform(corners, H_full).reshape(-1, 2)
        if (
            np.any(warped_corners[:, 0] < -0.5 * gw)
            or np.any(warped_corners[:, 0] > 1.5 * gw)
            or np.any(warped_corners[:, 1] < -0.5 * gh)
            or np.any(warped_corners[:, 1] > 1.5 * gh)
        ):
            return inspection_img, {"aligned": False, "reason": "extreme_perspective_warp"}

        # Skip unnecessary interpolation if already aligned within ~1.5 pixels when sizes match
        if (gw, gh) == (iw, ih) and np.allclose(H_full, np.eye(3), atol=1.5):
            return inspection_img, {"aligned": False, "reason": "already_aligned", "inliers": inliers}

        warped_cv = cv2.warpPerspective(
            i_cv,
            H_full,
            (gw, gh),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        return cv_to_pil(warped_cv), {
            "aligned": True,
            "inliers": inliers,
            "good_matches": len(good_matches),
        }
    except Exception as exc:
        logger.debug("Homography alignment skipped (%s)", exc)
        return inspection_img, {"aligned": False, "reason": f"error: {exc}"}


def _resolve_agent_type(raw_val: Any) -> AgentType:
    if isinstance(raw_val, AgentType):
        return raw_val
    if hasattr(raw_val, "value"):
        raw_val = raw_val.value
    raw_str = str(raw_val).lower().strip()
    if "." in raw_str:
        raw_str = raw_str.split(".")[-1]

    mapping = {
        "text": AgentType.OCR,
        "ocr": AgentType.OCR,
        "label": AgentType.LABEL,
        "structural": AgentType.STRUCTURAL,
        "vlm": AgentType.VLM,
        "visual": AgentType.VLM,
    }
    return mapping.get(raw_str, AgentType.STRUCTURAL)


async def _execute_single_roi(
    roi_id: str,
    region_info: dict[str, Any],
    golden_img: Image.Image,
    inspection_img: Image.Image,
    coordinate_system: str,
    agent_registry: dict[AgentType, BaseAgent],
    state: InspectionState,
    semaphore: asyncio.Semaphore,
    ref_width: int = 0,
    ref_height: int = 0,
) -> dict[str, Any]:
    """Execute a single ROI crop analysis with error isolation."""
    raw_agent = region_info.get("agent") or region_info.get("type") or "structural"
    agent_type = _resolve_agent_type(raw_agent)


    bbox_data = region_info.get("bbox")
    roi_type = region_info.get("type")

    async with semaphore:
        start_time = time.perf_counter()
        # 1. Crop ROI pair
        try:
            golden_crop, inspection_crop, final_bbox = _crop_roi_pair_safe(
                golden_img=golden_img,
                inspection_img=inspection_img,
                bbox_data=bbox_data,
                coordinate_system=coordinate_system,
                ref_width=ref_width,
                ref_height=ref_height,
            )
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - start_time) * 1000
            logger.error("Failed to crop ROI pair for roi_id=%s: %s", roi_id, exc)
            ev = await state.append_evidence(
                agent_type=agent_type,
                roi_id=roi_id,
                confidence=0.0,
                evidence={"error": str(exc), "stage": "cropping"},
                explanation=f"Failed to crop ROI pair: {exc}",
                processing_time_ms=round(elapsed_ms, 2),
                failed=True,
                failure_reason=str(exc),
            )
            return {
                "roi_id": roi_id,
                "agent_type": agent_type.value,
                "has_defect": True,
                "failed": True,
                "evidence_id": ev.evidence_id,
            }

        # 2. Select Agent from Registry
        agent = agent_registry.get(agent_type)
        if agent is None:
            elapsed_ms = (time.perf_counter() - start_time) * 1000
            msg = f"No agent registered for type '{agent_type.value}'"
            logger.warning("Stage 5 skipping roi_id=%s: %s", roi_id, msg)
            ev = await state.append_evidence(
                agent_type=agent_type,
                roi_id=roi_id,
                confidence=0.0,
                evidence={"error": msg, "stage": "dispatch"},
                explanation=msg,
                processing_time_ms=round(elapsed_ms, 2),
                bounding_box=final_bbox,
                failed=True,
                failure_reason=msg,
            )
            return {
                "roi_id": roi_id,
                "agent_type": agent_type.value,
                "has_defect": False,
                "failed": True,
                "evidence_id": ev.evidence_id,
            }

        # 3. Run Agent
        insp_id = getattr(getattr(state, "memory", None), "inspection_id", None)
        agent_input_data = {
            **region_info,
            "roi_id": roi_id,
            "roi_type": roi_type,
            "bbox": final_bbox,
            "inspection_id": str(insp_id) if insp_id is not None else None,
            "enable_offline_fallback": True,
        }
        result: AgentResult = await agent.run(
            golden_roi=golden_crop,
            inspection_roi=inspection_crop,
            roi_data=agent_input_data,
        )

        # 4. Track offline fallback if used & save to EvidenceStore via InspectionState
        if isinstance(result.evidence, dict) and result.evidence.get("offline_cv_fallback"):
            reasons = list(state.memory.offline_reasons)
            reason_tag = f"vlm_offline_cv_fallback:{roi_id}"
            if reason_tag not in reasons:
                reasons.append(reason_tag)
            await state.memory.update(degraded_offline=True, offline_reasons=reasons)

        ev = await state.append_evidence(
            agent_type=result.agent_type,
            roi_id=result.roi_id,
            confidence=result.confidence,
            evidence={
                **result.evidence,
                "detector_name": result.detector_name,
                "has_defect": result.has_defect,
                "roi_type": result.roi_type or str(roi_type),
                "priority": region_info.get("priority"),
                "critical": region_info.get("critical", region_info.get("priority") == "critical"),
                "severity": region_info.get("severity", "critical" if region_info.get("priority") == "critical" else "normal"),
            },
            explanation=result.explanation,
            processing_time_ms=result.processing_time_ms,
            bounding_box=final_bbox,
            failed=result.failed,
            failure_reason=result.failure_reason,
        )

        return {
            "roi_id": roi_id,
            "agent_type": result.agent_type.value,
            "has_defect": result.has_defect,
            "confidence": result.confidence,
            "failed": result.failed,
            "evidence_id": ev.evidence_id,
        }


async def run_evidence_execution(
    state: InspectionState,
    agent_registry: dict[AgentType, BaseAgent] | None = None,
    max_concurrency: int = DEFAULT_MAX_CONCURRENCY,
    golden_image: ImageSource | None = None,
    inspection_image: ImageSource | None = None,
) -> StageResult:
    """
    Stage 5 entrypoint — Evidence Execution Orchestrator.

    Consumes Stage 4 execution plan, crops paired ROIs from golden & inspection images,
    dispatches each to its specialized agent in parallel priority batches,
    and records all findings into the Evidence Store.
    """
    stage_start = time.perf_counter()

    # 1. Quality gate check
    if state.memory.quality_passed is False:
        detail = {"reason": "quality_check_failed"}
        return await state.record_stage(
            StageResult(
                stage=PipelineStageName.EVIDENCE_EXECUTION,
                status="failed",
                data=detail,
                error="Quality check failed in Stage 1; Evidence execution skipped",
            )
        )

    # 2. Verify ROI Template & Execution Plan in Memory
    roi_template_data = state.memory.roi_template
    roi_batches = state.memory.roi_execution_plan

    if not roi_template_data:
        err = "No roi_template found in WorkingMemory; run Stage 4 (ROI Scheduler) first"
        logger.error(err)
        return await state.record_stage(
            StageResult(
                stage=PipelineStageName.EVIDENCE_EXECUTION,
                status="failed",
                data={"error_type": "MissingROITemplate"},
                error=err,
            )
        )

    # 3. Load Golden & Inspection Images off the event loop and run ORB homography alignment
    try:
        def _load_and_align_sync() -> tuple[Image.Image, Image.Image, dict[str, Any]]:
            if golden_image is not None:
                loaded_golden = load_pil_image(golden_image)
            elif state.memory.golden_image_path:
                loaded_golden = load_pil_image(state.memory.golden_image_path)
            else:
                raise ValueError("No golden image path or instance found in inspection state")

            if inspection_image is not None:
                loaded_inspection = load_pil_image(inspection_image)
            elif state.memory.image_paths:
                loaded_inspection = load_pil_image(state.memory.image_paths[0])
            else:
                raise ValueError("No inspection image path or instance found in inspection state")

            aligned_inspection, align_meta = align_inspection_to_golden(loaded_golden, loaded_inspection)
            return loaded_golden, aligned_inspection, align_meta

        pil_golden, pil_inspection, alignment_meta = await asyncio.to_thread(_load_and_align_sync)
    except Exception as exc:
        logger.error("Failed loading Golden or Inspection image for Stage 5: %s", exc)
        return await state.record_stage(
            StageResult(
                stage=PipelineStageName.EVIDENCE_EXECUTION,
                status="failed",
                data={"error_type": type(exc).__name__},
                error=f"Could not load images for ROI cropping: {exc}",
            )
        )

    # 4. Setup Agents and Region Index
    registry = agent_registry if agent_registry is not None else get_default_agent_registry()
    regions_list = roi_template_data.get("regions") or []
    regions_by_id: dict[str, dict[str, Any]] = {
        str(r.get("id")): r for r in regions_list if isinstance(r, dict) and "id" in r
    }
    coord_system = str(roi_template_data.get("coordinate_system") or roi_template_data.get("coordinateSystem") or "pixel")
    ref_width = int(roi_template_data.get("reference_image_width") or roi_template_data.get("referenceImageWidth") or 0)
    ref_height = int(roi_template_data.get("reference_image_height") or roi_template_data.get("referenceImageHeight") or 0)

    semaphore = get_global_inference_semaphore(max_concurrency)

    async def _gather_isolated(
        task_specs: list[tuple[str, AgentType, Any]],
    ) -> list[dict[str, Any]]:
        if not task_specs:
            return []
        raw_results = await asyncio.gather(*(spec[2] for spec in task_specs), return_exceptions=True)
        isolated: list[dict[str, Any]] = []
        for (r_id, a_type, _), item in zip(task_specs, raw_results):
            if isinstance(item, Exception):
                logger.error("Unhandled agent task exception on roi_id=%s (%s): %s", r_id, a_type.value, item)
                ev = await state.append_evidence(
                    agent_type=a_type,
                    roi_id=r_id,
                    confidence=0.0,
                    evidence={"error": str(item), "stage": "execution_isolation"},
                    explanation=f"Isolated agent execution failure: {item}",
                    processing_time_ms=0.0,
                    failed=True,
                    failure_reason=str(item),
                )
                isolated.append(
                    {
                        "roi_id": r_id,
                        "agent_type": a_type.value,
                        "has_defect": False,
                        "failed": True,
                        "evidence_id": ev.evidence_id,
                    }
                )
            else:
                isolated.append(item)
        return isolated

    # 5. Execute ROIs by Batch (or directly from regions if no batches)
    executed_results: list[dict[str, Any]] = []

    if roi_batches:
        # Grouped execution ordered by Stage 4 scheduler priority
        for batch in roi_batches:
            batch_roi_ids = batch.get("roi_ids") or []
            task_specs = []
            for roi_id in batch_roi_ids:
                region_info = regions_by_id.get(roi_id)
                if not region_info:
                    logger.warning("ROI id '%s' in batch not found in template regions", roi_id)
                    continue
                raw_agent = region_info.get("agent") or region_info.get("type") or "structural"
                a_type = _resolve_agent_type(raw_agent)
                task_specs.append(
                    (
                        roi_id,
                        a_type,
                        _execute_single_roi(
                            roi_id=roi_id,
                            region_info=region_info,
                            golden_img=pil_golden,
                            inspection_img=pil_inspection,
                            coordinate_system=coord_system,
                            agent_registry=registry,
                            state=state,
                            semaphore=semaphore,
                            ref_width=ref_width,
                            ref_height=ref_height,
                        ),
                    )
                )
            executed_results.extend(await _gather_isolated(task_specs))
    else:
        # Fallback to direct region execution
        task_specs = [
            (
                str(r.get("id")),
                _resolve_agent_type(r.get("agent") or r.get("type") or "structural"),
                _execute_single_roi(
                    roi_id=str(r.get("id")),
                    region_info=r,
                    golden_img=pil_golden,
                    inspection_img=pil_inspection,
                    coordinate_system=coord_system,
                    agent_registry=registry,
                    state=state,
                    semaphore=semaphore,
                    ref_width=ref_width,
                    ref_height=ref_height,
                ),
            )
            for r in regions_list
        ]
        executed_results = await _gather_isolated(task_specs)

    # 6. VLM Validation Pass — run VLM on structural ROIs to validate YOLO findings
    vlm_agent = registry.get(AgentType.VLM)
    if vlm_agent is not None:
        structural_roi_ids = [
            str(r.get("id"))
            for r in regions_list
            if isinstance(r, dict)
            and r.get("agent") in ("structural", "yolo")
            and "id" in r
        ]
        if structural_roi_ids:
            vlm_sem = get_vlm_semaphore(2)
            vlm_task_specs = []
            for idx, roi_id in enumerate(structural_roi_ids):
                region_info = regions_by_id.get(roi_id)
                if not region_info:
                    continue
                # Explicit 50/50 Round-Robin Load Balancing: Groq primary on even, Gemini on odd
                pref_provider = "groq" if idx % 2 == 0 else "gemini"
                # Enable offline fallback for live resilience against cloud rate limits
                vlm_region = {
                    **region_info,
                    "agent": "vlm",
                    "preferred_provider": pref_provider,
                    "enable_offline_fallback": True,
                }

                vlm_task_specs.append(
                    (
                        roi_id,
                        AgentType.VLM,
                        _execute_single_roi(
                            roi_id=roi_id,
                            region_info=vlm_region,
                            golden_img=pil_golden,
                            inspection_img=pil_inspection,
                            coordinate_system=coord_system,
                            agent_registry=registry,
                            state=state,
                            semaphore=vlm_sem,
                            ref_width=ref_width,
                            ref_height=ref_height,
                        ),
                    )
                )

            if vlm_task_specs:
                vlm_results = await _gather_isolated(vlm_task_specs)
                executed_results.extend(vlm_results)
                logger.info(
                    "VLM validation pass completed on %d targeted structural ROIs (throttled)",
                    len(vlm_results),
                )

    total_time_ms = round((time.perf_counter() - stage_start) * 1000, 2)
    defects_count = sum(1 for r in executed_results if r.get("has_defect"))
    failures_count = sum(1 for r in executed_results if r.get("failed"))

    summary_data = {
        "total_rois_executed": len(executed_results),
        "defects_detected": defects_count,
        "agent_failures": failures_count,
        "execution_time_ms": total_time_ms,
        "alignment": alignment_meta,
        "results": executed_results,
    }

    logger.info(
        "Stage 5 Evidence Execution completed: %d ROIs analyzed, %d defects detected, %d failures in %.1fms",
        len(executed_results),
        defects_count,
        failures_count,
        total_time_ms,
    )

    return await state.record_stage(
        StageResult(
            stage=PipelineStageName.EVIDENCE_EXECUTION,
            status="passed",
            data=summary_data,
        )
    )
