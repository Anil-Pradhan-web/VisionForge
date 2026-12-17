# backend/app/routers/reports.py
"""
Reports Router — Inspection Reports API & PDF Downloads (Disha, W4 D3).

Endpoints:
  GET  /api/v1/reports               - List/filter inspection audit reports
  GET  /api/v1/reports/{id}          - Fetch detailed report JSON
  GET  /api/v1/reports/{id}/pdf      - Download generated PDF audit report
  DELETE /api/v1/reports/{id}        - Delete an inspection report
"""

from __future__ import annotations

import asyncio
import os
import shutil
from pathlib import Path
from typing import Optional
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status as http_status
from fastapi.responses import FileResponse
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.core.config import get_settings
from app.core.database import get_db
from app.core.security import assert_inspection_access, get_current_user, require_roles
from app.models.evidence import Evidence
from app.models.inspection import Inspection, InspectionStatus
from app.models.product import GoldenReference
from app.models.user import User, UserRole
from app.models.vendor import Vendor
from app.utils.file_utils import UploadValidationError, resolve_contained_path, sanitize_slug
from app.schemas.report import (
    AgentEvidenceItem,
    BoundingBox,
    PolicyActionEnum,
    ReportListResponse,
    ReportResponse,
    VerdictEnum,
)
from app.services.reporting_service import build_report_telemetry, reporting_service

router = APIRouter(prefix="/reports", tags=["reports"])


def _map_inspection_to_report_response(
    inspection: Inspection,
    vendor_name: str,
    part_code: str,
    golden_img: str,
    evidence_records: list[Evidence],
) -> ReportResponse:
    """Helper to transform Inspection ORM model into ReportResponse schema."""
    evidence_items: list[AgentEvidenceItem] = []
    for ev in evidence_records:
        bbox_data = ev.bounding_box or {}
        bboxes: list[BoundingBox] = []
        if isinstance(bbox_data, dict) and "x" in bbox_data:
            bboxes.append(
                BoundingBox(
                    x=float(bbox_data.get("x", 0)),
                    y=float(bbox_data.get("y", 0)),
                    width=float(bbox_data.get("w", bbox_data.get("width", 0))),
                    height=float(bbox_data.get("h", bbox_data.get("height", 0))),
                    label=bbox_data.get("label"),
                )
            )

        evidence_items.append(
            AgentEvidenceItem(
                agent_name=ev.agent_type.value if hasattr(ev.agent_type, "value") else str(ev.agent_type),
                confidence=float(ev.confidence),
                roi=ev.roi_id,
                explanation=ev.explanation or ev.evidence_summary,
                processing_time_ms=float(ev.processing_time_ms),
                bounding_boxes=bboxes,
                expected_component_count=ev.expected_count,
                detected_component_count=ev.detected_count,
            )
        )

    # Convert verdict and policy action without defaulting unknown values to ACCEPT
    v_val = inspection.verdict.value if hasattr(inspection.verdict, "value") else str(inspection.verdict)
    if v_val not in [e.value for e in VerdictEnum]:
        v_val = VerdictEnum.REVIEW.value
    verdict_enum = VerdictEnum(v_val)

    p_val = (
        inspection.policy_action.value
        if inspection.policy_action and hasattr(inspection.policy_action, "value")
        else (inspection.policy_action or PolicyActionEnum.VENDOR_VERIFICATION.value)
    )
    if p_val not in [e.value for e in PolicyActionEnum]:
        p_val = PolicyActionEnum.VENDOR_VERIFICATION.value
    policy_enum = PolicyActionEnum(p_val)

    golden = inspection.golden_reference
    wm = inspection.working_memory or {}

    # Extract part_code with working_memory fallback
    resolved_part_code = (
        getattr(golden, "part_id", None)
        or getattr(golden, "part_code", None)
        or (part_code if part_code and part_code != "N/A" else None)
        or wm.get("part_code")
        or wm.get("part_id")
        or (wm.get("matched_reference") or {}).get("part_id")
        or (wm.get("roi_template") or {}).get("part_code")
        or "GEN-PART"
    )

    product_type = (
        (golden.meta or {}).get("product_type")
        if (golden and golden.meta)
        else wm.get("product_type")
        if isinstance(wm, dict)
        else getattr(inspection, "product_type", None)
    )
    if not product_type:
        p_upper = str(resolved_part_code).upper()
        if "BAT" in p_upper:
            product_type = "battery"
        elif "RAM" in p_upper:
            product_type = "ram"
        elif "MTH" in p_upper:
            product_type = "motherboard"
        else:
            product_type = "hardware"

    part_name = (
        getattr(golden, "part_name", None)
        or wm.get("part_name")
        or (wm.get("matched_reference") or {}).get("part_name")
    )
    if not part_name or part_name == "N/A":
        pt_lower = str(product_type).lower()
        if pt_lower == "battery" or "BAT" in str(resolved_part_code).upper():
            part_name = "Smart Lithium Battery Pack 48V"
        elif pt_lower == "ram" or "RAM" in str(resolved_part_code).upper():
            part_name = "ECC DDR4 Server Module 16GB"
        elif pt_lower == "motherboard" or "MTH" in str(resolved_part_code).upper():
            part_name = "Industrial ATX Motherboard V1"
        else:
            part_name = f"{resolved_part_code} Component"

    return ReportResponse(
        id=inspection.id,
        case_id=inspection.case_number,
        inspection_id=inspection.id,
        vendor_id=inspection.vendor_id,
        vendor_name=vendor_name,
        location=inspection.location,
        part_id=resolved_part_code,
        part_name=part_name,
        product_type=product_type,
        golden_image_path=golden_img,
        inspection_image_paths=inspection.image_paths or [],
        authenticity_score=float(inspection.authenticity_score) if inspection.authenticity_score is not None else 0.0,
        authenticity_flagged=bool(inspection.authenticity_flagged),
        fraud_score=float((inspection.fraud_probability or 0.0) * 100.0),
        confidence_score=float((inspection.judge_confidence or 0.0) * 100.0),
        fraud_category=inspection.fraud_category,
        verdict=verdict_enum,
        root_cause_explanation=inspection.root_cause or "No root cause explanation provided.",
        policy_action=policy_enum,
        evidence=evidence_items,
        reviewer_id=inspection.reviewed_by,
        reviewer_comment=inspection.reviewer_comment,
        is_overridden=inspection.review_decision.value == "overridden" if inspection.review_decision else False,
        report_pdf_path=inspection.report_path,
        created_at=inspection.created_at,
        updated_at=inspection.updated_at,
    )


@router.get("", response_model=ReportListResponse)
@router.get("/", response_model=ReportListResponse, include_in_schema=False)
async def list_reports(
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
    vendor_id: Optional[UUID] = None,
    verdict: Optional[str] = None,
    policy_action: Optional[str] = None,
    page: int = 1,
    page_size: int = 20,
    limit: Optional[int] = None,
) -> ReportListResponse:
    """List inspection reports with optional filtering."""
    if limit is not None and limit > 0:
        page_size = limit

    if page < 1 or page_size < 1 or page_size > 100:
        raise HTTPException(http_status.HTTP_400_BAD_REQUEST, "Invalid pagination parameters")

    filters = []
    if current_user.role != UserRole.ADMIN:
        filters.append(Inspection.created_by == current_user.id)
    if vendor_id:
        filters.append(Inspection.vendor_id == vendor_id)
    if verdict:
        filters.append(Inspection.verdict == verdict)
    if policy_action:
        filters.append(Inspection.policy_action == policy_action)

    count_query = select(func.count(Inspection.id))
    if filters:
        count_query = count_query.where(*filters)
    total_result = await db.execute(count_query)
    total = int(total_result.scalar_one() or 0)

    query = (
        select(Inspection)
        .options(
            selectinload(Inspection.vendor),
            selectinload(Inspection.golden_reference),
            selectinload(Inspection.evidence_records),
        )
        .order_by(Inspection.created_at.desc())
        .offset((page - 1) * page_size)
        .limit(page_size)
    )
    if filters:
        query = query.where(*filters)

    result = await db.execute(query)
    paged_inspections = result.scalars().all()

    items: list[ReportResponse] = []
    for insp in paged_inspections:
        v_name = insp.vendor.name if insp.vendor else "Unknown Vendor"
        wm = insp.working_memory or {}
        part_code = (
            getattr(insp.golden_reference, "part_id", None)
            or getattr(insp.golden_reference, "part_code", None)
            or wm.get("part_code")
            or wm.get("part_id")
            or (wm.get("matched_reference") or {}).get("part_id")
            or (wm.get("roi_template") or {}).get("part_code")
            or "GEN-PART"
        )
        golden_img = insp.golden_reference.image_path if insp.golden_reference else (wm.get("golden_image_path") or "")
        ev_records = insp.evidence_records or []
        items.append(
            _map_inspection_to_report_response(
                insp, v_name, part_code, golden_img, ev_records
            )
        )

    return ReportListResponse(total=total, items=items)


@router.get("/{inspection_id}", response_model=ReportResponse)
async def get_report(
    inspection_id: UUID,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> ReportResponse:
    """Fetch structured JSON report for a specific inspection."""
    query = (
        select(Inspection)
        .options(
            selectinload(Inspection.vendor),
            selectinload(Inspection.golden_reference),
            selectinload(Inspection.evidence_records),
        )
        .where(Inspection.id == inspection_id)
    )
    result = await db.execute(query)
    inspection = result.scalar_one_or_none()

    if inspection is None:
        raise HTTPException(http_status.HTTP_404_NOT_FOUND, "Inspection report not found")
    assert_inspection_access(inspection, current_user)

    v_name = inspection.vendor.name if inspection.vendor else "Unknown Vendor"
    part_code = (
        getattr(inspection.golden_reference, "part_id", None)
        or getattr(inspection.golden_reference, "part_code", None)
        or "N/A"
    ) if inspection.golden_reference else "N/A"
    golden_img = inspection.golden_reference.image_path if inspection.golden_reference else ""
    ev_records = inspection.evidence_records or []

    return _map_inspection_to_report_response(
        inspection, v_name, part_code, golden_img, ev_records
    )


@router.get("/{inspection_id}/pdf")
async def download_report_pdf(
    inspection_id: UUID,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> FileResponse:
    """Download PDF audit report for an inspection (generates if missing)."""
    query = (
        select(Inspection)
        .options(
            selectinload(Inspection.vendor),
            selectinload(Inspection.golden_reference),
            selectinload(Inspection.evidence_records),
        )
        .where(Inspection.id == inspection_id)
    )
    result = await db.execute(query)
    inspection = result.scalar_one_or_none()

    if inspection is None:
        raise HTTPException(http_status.HTTP_404_NOT_FOUND, "Inspection not found")
    assert_inspection_access(inspection, current_user)

    pdf_path = inspection.report_path
    safe_pdf: Path | None = None
    if pdf_path:
        try:
            candidate_pdf = resolve_contained_path(reporting_service.reports_dir, pdf_path)
            if candidate_pdf.is_file():
                safe_pdf = candidate_pdf
        except UploadValidationError as exc:
            raise HTTPException(http_status.HTTP_400_BAD_REQUEST, exc.detail) from exc

    if safe_pdf is None:
        # Generate on the fly with comprehensive telemetry from working_memory
        v_name = inspection.vendor.name if inspection.vendor else "Unknown Vendor"
        part_code = (
            getattr(inspection.golden_reference, "part_id", None)
            or getattr(inspection.golden_reference, "part_code", None)
            or "GEN-PART"
        ) if inspection.golden_reference else "GEN-PART"
        prod_type = "Electronics"
        if inspection.golden_reference:
            if hasattr(inspection.golden_reference, "product_type"):
                prod_type = getattr(inspection.golden_reference, "product_type") or "Electronics"
            elif inspection.golden_reference.meta and isinstance(inspection.golden_reference.meta, dict):
                prod_type = inspection.golden_reference.meta.get("product_type", "Electronics")

        ev_items = [
            {
                "agent_type": ev.agent_type.value if hasattr(ev.agent_type, "value") else str(ev.agent_type),
                "roi_id": ev.roi_id,
                "confidence": ev.confidence,
                "has_defect": not ev.failed and ev.confidence < 0.70,
                "failed": ev.failed,
                "explanation": ev.explanation or ev.evidence_summary,
                "processing_time_ms": int(ev.processing_time_ms) if ev.processing_time_ms else 35,
                "component_findings": ev.component_findings,
            }
            for ev in (inspection.evidence_records or [])
        ]

        # Extract telemetry from working_memory via shared helper
        mem = inspection.working_memory or {}
        stage_history = mem.get("stage_history", []) if isinstance(mem, dict) else []
        quality_metrics, authenticity_details, detected_issues, recommendations = build_report_telemetry(
            stage_history,
            quality_passed=inspection.quality_passed,
            authenticity_score=inspection.authenticity_score,
        )
        if not detected_issues and isinstance(mem, dict):
            fused = mem.get("fused_evidence", {}) or {}
            detected_issues = fused.get("detected_issues", []) or []

        pdf_path = await asyncio.to_thread(
            reporting_service.generate_pdf_report,
            case_number=inspection.case_number,
            inspection_id=inspection.id,
            vendor_name=v_name,
            location=inspection.location,
            part_code=part_code,
            product_type=prod_type,
            verdict=inspection.verdict.value if hasattr(inspection.verdict, "value") else str(inspection.verdict),
            policy_action=inspection.policy_action.value if inspection.policy_action and hasattr(inspection.policy_action, "value") else str(inspection.policy_action or "vendor_verification"),
            fraud_score=float((inspection.fraud_probability or 0.0) * 100.0),
            confidence=float((inspection.judge_confidence or 0.0) * 100.0),
            fraud_category=inspection.fraud_category or "clean",
            root_cause=inspection.root_cause or "No root cause explanation recorded.",
            authenticity_score=inspection.authenticity_score,
            reference_similarity=inspection.reference_similarity,
            evidence_items=ev_items,
            created_at=inspection.created_at,
            quality_metrics=quality_metrics,
            authenticity_details=authenticity_details,
            detected_issues=detected_issues,
            recommendations=recommendations,
            review_decision=inspection.review_decision.value if inspection.review_decision and hasattr(inspection.review_decision, "value") else str(inspection.review_decision or "pending"),
            reviewer_comment=inspection.reviewer_comment,
            reviewed_at=inspection.reviewed_at,
        )
        inspection.report_path = pdf_path
        await db.commit()

    try:
        safe_pdf = resolve_contained_path(reporting_service.reports_dir, pdf_path)
        safe_case = sanitize_slug(inspection.case_number, "case_number")
    except UploadValidationError as exc:
        raise HTTPException(http_status.HTTP_400_BAD_REQUEST, exc.detail) from exc

    return FileResponse(
        path=str(safe_pdf),
        media_type="application/pdf",
        filename=f"{safe_case}.pdf",
    )


@router.delete("/{inspection_id}", status_code=http_status.HTTP_204_NO_CONTENT)
async def delete_report(
    inspection_id: UUID,
    db: AsyncSession = Depends(get_db),
    _admin: User = Depends(require_roles(UserRole.ADMIN)),
) -> None:
    """Delete an inspection report, its associated evidence, and stored artifacts."""
    query = select(Inspection).where(Inspection.id == inspection_id)
    result = await db.execute(query)
    inspection = result.scalar_one_or_none()

    if inspection is None:
        raise HTTPException(http_status.HTTP_404_NOT_FOUND, "Inspection report not found")

    report_path = inspection.report_path
    await db.delete(inspection)
    await db.commit()

    if report_path:
        try:
            safe_pdf = resolve_contained_path(reporting_service.reports_dir, report_path)
            if safe_pdf.is_file():
                safe_pdf.unlink()
        except UploadValidationError:
            pass

    try:
        safe_upload_dir = resolve_contained_path(
            get_settings().UPLOAD_DIR,
            Path(get_settings().UPLOAD_DIR) / str(inspection_id),
        )
        if safe_upload_dir.is_dir():
            shutil.rmtree(safe_upload_dir, ignore_errors=True)
    except UploadValidationError:
        pass
