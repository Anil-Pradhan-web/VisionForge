# backend/app/pipeline/stages/evidence_fusion.py
"""
Stage 6 — Evidence Fusion & Signal Weighting (Anil, W4 D1).

Aggregates and synthesizes evidence records collected from all Stage 5 agents
(OCR, Label, Structural+YOLO, VLM) as well as prior stage metrics (Authenticity,
Reference Match).

Key Responsibilities:
1. Deduplicate & group findings across ROIs and agents.
2. Signal weighting:
   - YOLO component mismatch (missing / extra counterfeit parts): High Weight (0.45)
   - OCR character diff on serial / part numbers: High Weight (0.40)
   - VLM visual anomaly flags & severity: Weight (0.35)
   - Label template correlation drops: Weight (0.30)
   - Structural SSIM pixel drift / difference heatmap: Weight (0.25)
3. Calculate composite fraud probability (0.0 - 1.0) and fraud score (0 - 100).
4. Classify primary fraud category.
5. Store fused payload into WorkingMemory and record StageResult.
"""

from __future__ import annotations

import logging
import math
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any

from app.pipeline.state import InspectionState
from app.shared.evidence_store import AgentType, EvidenceRecord
from app.shared.memory import PipelineStageName, StageResult

logger = logging.getLogger("app.pipeline.evidence_fusion")


def describe_issue(tag: str) -> str:
    """Converts a machine-style issue tag into plain, simple English."""
    if not tag:
        return "Unknown finding."
    text = str(tag)

    if text.startswith("missing_components:"):
        return f"{text.split(':', 1)[1]} component(s) are missing from the inspected board."
    if text.startswith("counterfeit_extra_components:"):
        return f"{text.split(':', 1)[1]} unexpected component(s) were found that should not be present."
    if text.startswith("component_count_mismatch:"):
        return f"{text.split(':', 1)[1]} component count mismatch(es) were detected against the golden reference."
    if text.startswith("severe_ssim_drift:"):
        return f"The board surface looks very different from the golden reference (similarity {text.split(':', 1)[1]})."
    if text.startswith("moderate_ssim_drift:"):
        return f"The board surface looks somewhat different from the golden reference (similarity {text.split(':', 1)[1]})."
    if text.startswith("minor_ssim_drift:"):
        return f"A minor surface texture difference was detected (similarity {text.split(':', 1)[1]})."
    if text == "structural_defect":
        return "A structural defect was found in the component layout."
    if text.startswith("tampered_serial_major:"):
        return f"The serial number seems to have been altered ({text.split(':', 1)[1].replace('_diffs', '')} character difference(s))."
    if text.startswith("tampered_serial_minor:"):
        return f"Small differences were found in the serial number ({text.split(':', 1)[1].replace('_diffs', '')} character difference(s))."
    if text == "ocr_unreadable_serial":
        return "The serial markings could not be confirmed by OCR and require visual inspection."
    if text == "tampered_serial_absence":
        return "The serial markings appear missing or completely illegible on the inspected board."
    if text.startswith("vlm_anomaly:"):
        parts = text.split(":", 2)
        defect_type = parts[1].replace("_", " ") if len(parts) > 1 else "visual"
        severity = parts[2] if len(parts) > 2 else "medium"
        return f"The vision analysis flagged a {defect_type} issue at {severity} severity."
    if text.startswith("label_mismatch_low_conf:"):
        return f"The QC label does not match the golden template (correlation {text.split(':', 1)[1]})."
    if text == "authenticity_flagged":
        return "The image authenticity check flagged the inspected photo."
    if text.startswith("low_reference_similarity:"):
        return f"Overall similarity to the reference is low ({text.split(':', 1)[1]})."
    if text.startswith("agent_failure:"):
        return f"One of the inspection modules failed to run ({text.split(':', 1)[1]})."
    return text.replace("_", " ").replace(":", ": ")


# Signal weights per agent type for anomaly contributions
AGENT_WEIGHTS: dict[AgentType, float] = {
    AgentType.STRUCTURAL: 0.45,
    AgentType.OCR: 0.40,
    AgentType.VLM: 0.35,
    AgentType.LABEL: 0.30,
}

VLM_SEVERITY_MULTIPLIER: dict[str, float] = {
    "critical": 1.0,
    "high": 0.85,
    "medium": 0.55,
    "low": 0.25,
}


def _finite_float(value: Any, default: float = 0.0) -> float:
    try:
        parsed = float(value)
        return parsed if math.isfinite(parsed) else default
    except (ValueError, TypeError):
        return default


def _extract_agent_anomaly_score(record: EvidenceRecord) -> tuple[float, str | None]:
    """
    Extracts an anomaly score (0.0 = clean, 1.0 = severe defect) and issue tag
    from a single EvidenceRecord.
    """
    if record.failed:
        # Agent execution failure is flagged as an operational risk
        return 0.20, f"agent_failure:{record.failure_reason or 'unknown'}"

    evidence_data = record.evidence or {}

    if record.agent_type == AgentType.STRUCTURAL:
        # 1. Check YOLO component count anomalies
        missing_list: list[Any] = []
        extra_list: list[Any] = []
        mismatched_list: list[Any] = []

        # Direct missing/extra component lists
        if "missing_components" in evidence_data and isinstance(evidence_data["missing_components"], list):
            missing_list.extend(evidence_data["missing_components"])
        if "extra_components" in evidence_data and isinstance(evidence_data["extra_components"], list):
            extra_list.extend(evidence_data["extra_components"])

        # Component findings (list of dicts from StructuralAgent or dict from legacy mocks)
        findings = evidence_data.get("component_findings")
        if isinstance(findings, list):
            for item in findings:
                if isinstance(item, dict):
                    status = item.get("status")
                    if status == "missing" or item.get("diff", 0) < 0:
                        missing_list.append(item)
                    elif status == "extra" or item.get("diff", 0) > 0:
                        extra_list.append(item)
                    elif status == "mismatch":
                        mismatched_list.append(item)
        elif isinstance(findings, dict):
            missing_list.extend(findings.get("missing", []))
            extra_list.extend(findings.get("extra", []))
            mismatched_list.extend(findings.get("mismatched", []))

        # Scale anomaly score by criticality if specified
        is_non_critical = (
            evidence_data.get("critical") is False
            or str(evidence_data.get("priority", "")).lower() in ("normal", "low")
            or str(evidence_data.get("severity", "")).lower() in ("low", "normal")
        )
        if is_non_critical:
            score_missing = 0.75
            score_extra = 0.70
            score_mismatched = 0.65
        else:
            score_missing = 0.95
            score_extra = 0.90
            score_mismatched = 0.85

        if missing_list:
            return score_missing, f"missing_components:{len(missing_list)}"
        if extra_list:
            return score_extra, f"counterfeit_extra_components:{len(extra_list)}"
        if mismatched_list:
            return score_mismatched, f"component_count_mismatch:{len(mismatched_list)}"

        # 2. Check SSIM score
        ssim_val = evidence_data.get("ssim_score")
        if ssim_val is None:
            ssim_val = evidence_data.get("ssim")
        if ssim_val is not None and isinstance(ssim_val, (int, float)) and math.isfinite(float(ssim_val)):
            ssim_f = float(ssim_val)
            if ssim_f < 0.70:
                return 0.80, f"severe_ssim_drift:{ssim_f:.2f}"
            if ssim_f < 0.80:
                return 0.50, f"moderate_ssim_drift:{ssim_f:.2f}"
            if ssim_f < 0.90:
                return 0.20, f"minor_ssim_drift:{ssim_f:.2f}"

        # 3. Check generic defect flag / match status
        match_status = evidence_data.get("match_status")
        defect_detected = evidence_data.get("defect_detected")
        match_flag = evidence_data.get("match", True)
        if match_status == "defect_detected" or defect_detected is True or match_flag is False:
            return 0.60, "structural_defect"

        return 0.0, None

    if record.agent_type == AgentType.OCR:
        inconclusive = evidence_data.get("inconclusive") or evidence_data.get("no_text_detected")
        if inconclusive:
            return 0.20, "ocr_unreadable_serial"

        has_defect = evidence_data.get("has_defect", False)
        match_status = evidence_data.get("match_status", "match")
        mismatches = evidence_data.get("mismatches", [])
        similarity = _finite_float(evidence_data.get("similarity", 1.0), 1.0)
        threshold = _finite_float(evidence_data.get("threshold", 0.85), 0.85)

        # Only flag tampering if OCR agent found a defect or similarity fell below threshold
        if has_defect or match_status == "mismatch" or similarity < threshold:
            if len(mismatches) > 0:
                if similarity < 0.5:
                    return 0.95, f"tampered_serial_major:{len(mismatches)}_diffs"
                return 0.75, f"tampered_serial_minor:{len(mismatches)}_diffs"
            # Text absent on one side
            return 0.65, "tampered_serial_absence"

        return 0.0, None

    if record.agent_type == AgentType.VLM:
        has_defect = evidence_data.get("has_defect")
        if has_defect is None:
            has_defect = evidence_data.get("anomaly_detected", False)
        if has_defect:
            severity = str(evidence_data.get("severity", "medium")).lower()
            mult = VLM_SEVERITY_MULTIPLIER.get(severity, 0.5)
            defect_type = evidence_data.get("defect_type", "visual_anomaly")
            # Missing/extra component findings from VLM are high confidence signals
            if defect_type in ("missing_component", "extra_component"):
                return min(1.0, 0.90 * mult + 0.25), f"vlm_anomaly:{defect_type}:{severity}"
            return min(1.0, 0.75 * mult + 0.25), f"vlm_anomaly:{defect_type}:{severity}"

        return 0.0, None

    if record.agent_type == AgentType.LABEL:
        match = evidence_data.get("match", True)
        match_score = evidence_data.get("match_score")
        confidence = _finite_float(evidence_data.get("confidence", record.confidence), 0.0)
        score_to_check = _finite_float(match_score, confidence) if match_score is not None else confidence
        score_to_check = max(0.0, min(1.0, score_to_check))
        if not match or score_to_check < 0.65:
            return 0.75, f"label_mismatch_low_conf:{score_to_check:.2f}"

        return 0.0, None

    return 0.0, None


def determine_primary_fraud_category(issues: list[str]) -> str:
    """Classifies primary fraud category from aggregated issue tags."""
    if not issues:
        return "clean"

    issue_str = " ".join(issues).lower()
    if "missing_components" in issue_str:
        return "missing_components"
    if "counterfeit_extra" in issue_str or "rework" in issue_str:
        return "counterfeit_rework"
    if "tampered_serial" in issue_str:
        return "tampered_serial"
    if "ocr_unreadable" in issue_str or "unreadable_serial" in issue_str:
        return "unreadable_serial"
    if "vlm_anomaly" in issue_str:
        return "visual_anomaly"
    if "label_mismatch" in issue_str:
        return "label_fraud"
    if "ssim" in issue_str or "structural" in issue_str:
        return "structural_defect"
    if "authenticity" in issue_str:
        return "tampered_image_authenticity"

    return "general_anomaly"


async def run_evidence_fusion(state: InspectionState) -> StageResult:
    """
    Stage 6 entrypoint. Consumes evidence records from EvidenceStore,
    fuses multi-agent signals, calculates fraud probability & score,
    and updates WorkingMemory.
    """
    started_at = datetime.now(timezone.utc)
    logger.info("Starting Stage 6 Evidence Fusion for inspection %s", state.memory.inspection_id)

    records: list[EvidenceRecord] = state.evidence.get_all_for_inspection(state.memory.inspection_id)

    # Group records by ROI
    roi_groups: dict[str, list[EvidenceRecord]] = defaultdict(list)
    agent_groups: dict[AgentType, list[EvidenceRecord]] = defaultdict(list)

    for r in records:
        roi_groups[r.roi_id].append(r)
        agent_groups[r.agent_type].append(r)

    # Calculate weighted anomaly scores (exclude failed records from denominator so they never dilute valid defect signals)
    weighted_scores: list[float] = []
    weights: list[float] = []
    valid_scores: list[float] = []
    failed_count = 0
    detected_issues: list[str] = []
    roi_summaries: list[dict[str, Any]] = []

    for roi_id, recs in roi_groups.items():
        roi_max_score = 0.0
        roi_issues: list[str] = []

        for r in recs:
            score, issue = _extract_agent_anomaly_score(r)
            score = max(0.0, min(1.0, _finite_float(score, 0.0)))
            if r.failed:
                failed_count += 1
            else:
                agent_weight = AGENT_WEIGHTS.get(r.agent_type, 0.30)
                weighted_scores.append(score * agent_weight)
                weights.append(agent_weight)
                valid_scores.append(score)

            if issue:
                detected_issues.append(issue)
                roi_issues.append(issue)
            roi_max_score = max(roi_max_score, score)

        roi_summaries.append({
            "roi_id": roi_id,
            "record_count": len(recs),
            "max_anomaly_score": round(roi_max_score, 3),
            "issues": roi_issues,
            "has_defect": roi_max_score >= 0.40,
        })

    # Prior stage influences: Authenticity & Reference Match
    authenticity_flagged = state.memory.authenticity_flagged
    authenticity_score = state.memory.authenticity_score
    if authenticity_flagged:
        weighted_scores.append(0.85 * 0.40)
        weights.append(0.40)
        detected_issues.append("authenticity_flagged")

    ref_sim = state.memory.similarity_score
    if ref_sim is not None and _finite_float(ref_sim, 1.0) < 0.70:
        weighted_scores.append(0.70 * 0.30)
        weights.append(0.30)
        detected_issues.append(f"low_reference_similarity:{float(ref_sim):.2f}")

    # Compute composite fraud probability (0.0 to 1.0) with Critical Anomaly Max-Pooling
    all_scores = valid_scores + ([0.20] * failed_count)
    critical_defect_scores = [s for s in valid_scores if s >= 0.75]
    max_critical_score = max(critical_defect_scores, default=0.0)
    total_weight = sum(weights)

    if weights and total_weight > 0:
        avg_weighted = sum(weighted_scores) / total_weight
        max_single_score = max(all_scores, default=0.0)
        blended_score = 0.65 * avg_weighted + 0.35 * max_single_score
        if max_critical_score >= 0.75:
            composite_prob = round(min(1.0, max(max_critical_score, blended_score)), 4)
        else:
            composite_prob = round(min(1.0, blended_score), 4)
    elif failed_count > 0:
        composite_prob = 0.35
    else:
        composite_prob = 0.0

    # Agent failures represent incomplete coverage and must prevent silent auto-approval
    incomplete_coverage = failed_count > 0
    if incomplete_coverage:
        composite_prob = round(max(composite_prob, 0.35), 4)

    fraud_score_pct = round(composite_prob * 100.0, 2)
    primary_category = determine_primary_fraud_category(detected_issues)

    # Composite confidence computed honestly over finite records (no fabricated 85% default when empty)
    finite_confs = [
        max(0.0, min(1.0, _finite_float(r.confidence, 0.0)))
        for r in records
    ]
    if finite_confs:
        avg_agent_conf = sum(finite_confs) / len(finite_confs)
        composite_conf = round(avg_agent_conf * 100.0, 2)
    else:
        composite_conf = 0.0

    fused_payload: dict[str, Any] = {
        "total_evidence_records": len(records),
        "total_rois_evaluated": len(roi_groups),
        "failed_agents_count": failed_count,
        "incomplete_coverage": incomplete_coverage,
        "roi_summaries": roi_summaries,
        "detected_issues": detected_issues,
        "detected_issue_descriptions": [describe_issue(i) for i in detected_issues],
        "fraud_score": fraud_score_pct,
        "fraud_probability": composite_prob,
        "confidence": composite_conf,
        "primary_category": primary_category,
        "authenticity_flagged": authenticity_flagged,
        "authenticity_score": authenticity_score,
        "reference_similarity": ref_sim,
    }

    await state.memory.update(
        fused_evidence=fused_payload,
        fraud_probability=composite_prob,
        fraud_category=primary_category,
    )

    stage_status = "flagged" if composite_prob >= 0.30 else "passed"
    completed_at = datetime.now(timezone.utc)

    logger.info(
        "Stage 6 Evidence Fusion completed: fraud_score=%.1f%%, category=%s, issues=%d",
        fraud_score_pct,
        primary_category,
        len(detected_issues),
    )

    return await state.record_stage(
        StageResult(
            stage=PipelineStageName.EVIDENCE_FUSION,
            status=stage_status,
            data=fused_payload,
            started_at=started_at,
            completed_at=completed_at,
        )
    )
