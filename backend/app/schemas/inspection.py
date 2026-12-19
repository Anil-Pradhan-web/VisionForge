from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, Optional, Union

from pydantic import AliasChoices, BaseModel, Field


# ── Evidence Schemas ──────────────────────────────────────────────────────────

class EvidenceResponse(BaseModel):
    id: uuid.UUID
    agent_type: str
    detector_name: str
    confidence: float
    roi_id: str
    roi_type: str
    bounding_box: Union[dict, list[Any], Any] = Field(default_factory=dict)
    detected_count: Optional[int] = None
    expected_count: Optional[int] = None
    component_findings: Optional[Union[dict, list[Any], Any]] = None
    evidence_summary: str
    explanation: str
    processing_time_ms: int
    failed: bool = False
    failure_reason: Optional[str] = None
    raw_output: Optional[Union[dict, list[Any], Any]] = None
    created_at: datetime

    model_config = {"from_attributes": True}


# ── Request Schemas ───────────────────────────────────────────────────────────

class InspectionReviewRequest(BaseModel):
    """Human-review submission.

    The console historically sent ``review_status`` / ``reviewer_notes``, while the
    service exposes ``review_decision`` / ``reviewer_comment``. Both spellings are
    accepted so the two contracts cannot drift apart silently.

    ``review_decision`` is optional because ``/approve`` and ``/override`` infer it
    from the route; ``/review`` requires it explicitly.
    """

    review_decision: Optional[str] = Field(
        default=None,
        validation_alias=AliasChoices("review_decision", "review_status"),
        description="approved or overridden",
    )
    reviewer_comment: Optional[str] = Field(
        default=None,
        validation_alias=AliasChoices("reviewer_comment", "reviewer_notes"),
    )
    overridden_verdict: Optional[str] = Field(
        default=None,
        description="verdict to apply when overriding: accept or reject",
    )

    @property
    def comment(self) -> Optional[str]:
        """Alias used by the routers."""
        return self.reviewer_comment


# ── Response Schemas ──────────────────────────────────────────────────────────

class InspectionResponse(BaseModel):
    id: uuid.UUID
    case_number: str
    vendor_id: uuid.UUID
    location: str
    status: str = "pending"
    product_type: Optional[str] = None
    vendor_name: Optional[str] = None
    golden_reference_id: Optional[uuid.UUID] = None
    image_paths: list[str] = Field(default_factory=list)
    image_count: int = 0
    quality_passed: bool = False
    quality_failure_reason: Optional[str] = None
    authenticity_score: Optional[float] = None
    authenticity_flagged: bool = False
    reference_similarity: Optional[float] = None
    fraud_probability: Optional[float] = None
    judge_confidence: Optional[float] = None
    fraud_category: Optional[str] = None
    root_cause: Optional[str] = None
    verdict: Optional[str] = "pending"
    policy_action: Optional[str] = None
    report_path: Optional[str] = None
    review_decision: Optional[str] = "pending"
    reviewer_comment: Optional[str] = None
    reviewed_at: Optional[datetime] = None
    working_memory: Optional[Union[dict, Any]] = None
    created_by: uuid.UUID
    created_at: datetime
    updated_at: datetime

    model_config = {"from_attributes": True}


class InspectionDetailResponse(InspectionResponse):
    evidence_records: list[EvidenceResponse] = []


class InspectionCreateResponse(BaseModel):
    """Returned immediately after upload — pipeline runs in background."""
    id: uuid.UUID
    case_number: str
    status: str
    message: str


class InspectionListResponse(BaseModel):
    items: list[InspectionResponse]
    page: int
    page_size: int
