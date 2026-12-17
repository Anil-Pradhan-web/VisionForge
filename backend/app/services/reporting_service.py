# backend/app/services/reporting_service.py
"""
Reporting Service — Industrial Hardware Audit PDF Generation (Disha, W4 D2).

Generates professional, defense-grade PDF audit reports for hardware inspections
using ReportLab. Includes case metadata, color-coded verdict banners, preflight
quality & forensic authenticity matrices, AI root-cause forensic analyses,
discrete detected anomaly lists, mitigation recommendations, multi-agent evidence
breakdowns, and regulatory chain-of-custody sign-off blocks.
"""

from __future__ import annotations

import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import UUID
from xml.sax.saxutils import escape as _xml_escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import (
    HRFlowable,
    KeepTogether,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from app.core.config import settings
from app.utils.file_utils import resolve_safe_subpath, sanitize_slug

logger = logging.getLogger("app.services.reporting_service")


def _esc(value: Any) -> str:
    """Escape XML special characters so arbitrary OCR/judge text never breaks ReportLab Paragraph."""
    if value is None:
        return ""
    return _xml_escape(str(value))


def _esc_multiline(value: Any) -> str:
    return "<br/>".join(_esc(line) for line in str(value or "").splitlines()) or ""


def build_report_telemetry(
    stage_history: list[dict[str, Any]] | None,
    *,
    quality_passed: bool | None,
    authenticity_score: float | None,
) -> tuple[dict[str, Any], dict[str, Any], list[Any], list[Any]]:
    """Extract Stage 1/2/6/7 telemetry consistently from stored stage_history dicts."""
    history = stage_history or []

    quality_stage = next((s for s in history if s.get("stage") in ("quality_check", "Stage 1")), None)
    quality_data = quality_stage.get("data", {}) if isinstance(quality_stage, dict) else {}
    per_img = quality_data.get("per_image", []) if isinstance(quality_data, dict) else []
    first_qc = per_img[0] if isinstance(per_img, list) and per_img and isinstance(per_img[0], dict) else {}
    qc_metrics = first_qc.get("metrics") if isinstance(first_qc.get("metrics"), dict) else first_qc

    w = qc_metrics.get("width")
    h = qc_metrics.get("height")
    res_str = f"{w}x{h}" if w and h else None
    blur_val = qc_metrics.get("blur_variance")
    if blur_val is None:
        blur_val = qc_metrics.get("blur_score")

    brightness_val = qc_metrics.get("brightness")
    if brightness_val is not None:
        light_val: Any = brightness_val
    elif "lighting_passed" in first_qc:
        light_val = "Uniform" if first_qc.get("lighting_passed") else "Irregular"
    else:
        light_val = None

    quality_metrics: dict[str, Any] = {
        "passed": quality_passed,
        "resolution": res_str,
        "blur_variance": blur_val,
        "brightness": light_val if isinstance(light_val, (int, float)) else None,
        "lighting": light_val if isinstance(light_val, str) else None,
    }

    auth_stage = next((s for s in history if s.get("stage") in ("authenticity", "Stage 2")), None)
    auth_data = auth_stage.get("data", {}) if isinstance(auth_stage, dict) else {}
    per_img_auth = auth_data.get("per_image", []) if isinstance(auth_data, dict) else []
    first_auth = per_img_auth[0] if isinstance(per_img_auth, list) and per_img_auth and isinstance(per_img_auth[0], dict) else {}
    flags = first_auth.get("flags", []) if isinstance(first_auth.get("flags"), list) else []

    authenticity_details: dict[str, Any] = {
        "overall_authenticity_score": authenticity_score if authenticity_score is not None else auth_data.get("overall_authenticity_score"),
        "ela_anomaly": "ela_anomaly" in flags,
        "exif_inconsistent": "exif_missing" in flags or "exif_inconsistent" in flags,
        "screenshot_detected": "screenshot_detected" in flags,
        "copy_move_detected": "copy_move_detected" in flags,
    }

    fused_stage = next((s for s in history if s.get("stage") in ("evidence_fusion", "Stage 6")), None)
    fused_data = fused_stage.get("data", {}) if isinstance(fused_stage, dict) else {}
    judge_stage = next((s for s in history if s.get("stage") in ("judge", "Stage 7")), None)
    judge_data = judge_stage.get("data", {}) if isinstance(judge_stage, dict) else {}

    detected_issues = fused_data.get("detected_issues", []) if isinstance(fused_data, dict) else []
    if not detected_issues and isinstance(judge_data, dict):
        detected_issues = judge_data.get("detected_issues", []) or []
    recommendations = judge_data.get("recommendations", []) if isinstance(judge_data, dict) else []

    return quality_metrics, authenticity_details, list(detected_issues or []), list(recommendations or [])


class ReportingService:
    """Enterprise PDF report generator for VisionForge AI inspections."""

    def __init__(self, reports_dir: str | None = None) -> None:
        self.reports_dir = Path(reports_dir or settings.REPORTS_DIR)
        self.reports_dir.mkdir(parents=True, exist_ok=True)
        self._setup_styles()

    def _setup_styles(self) -> None:
        self.styles = getSampleStyleSheet()

        self.style_title = ParagraphStyle(
            "DocTitle",
            parent=self.styles["Normal"],
            fontName="Helvetica-Bold",
            fontSize=18,
            leading=22,
            textColor=colors.HexColor("#0f172a"),
        )
        self.style_subtitle = ParagraphStyle(
            "DocSubtitle",
            parent=self.styles["Normal"],
            fontName="Helvetica",
            fontSize=9,
            leading=13,
            textColor=colors.HexColor("#64748b"),
        )
        self.style_section_heading = ParagraphStyle(
            "SectionHeading",
            parent=self.styles["Normal"],
            fontName="Helvetica-Bold",
            fontSize=11,
            leading=15,
            textColor=colors.HexColor("#0f172a"),
            spaceBefore=8,
            spaceAfter=4,
        )
        self.style_body = ParagraphStyle(
            "Body",
            parent=self.styles["Normal"],
            fontName="Helvetica",
            fontSize=8.5,
            leading=12,
            textColor=colors.HexColor("#334155"),
        )
        self.style_body_bold = ParagraphStyle(
            "BodyBold",
            parent=self.styles["Normal"],
            fontName="Helvetica-Bold",
            fontSize=8.5,
            leading=12,
            textColor=colors.HexColor("#0f172a"),
        )
        self.style_callout = ParagraphStyle(
            "Callout",
            parent=self.styles["Normal"],
            fontName="Helvetica",
            fontSize=8.5,
            leading=12.5,
            textColor=colors.HexColor("#1e293b"),
        )
        self.style_table_header = ParagraphStyle(
            "TableHeader",
            parent=self.styles["Normal"],
            fontName="Helvetica-Bold",
            fontSize=8,
            leading=10,
            textColor=colors.white,
        )
        self.style_table_cell = ParagraphStyle(
            "TableCell",
            parent=self.styles["Normal"],
            fontName="Helvetica",
            fontSize=7.5,
            leading=10,
            textColor=colors.HexColor("#1e293b"),
        )
        self.style_table_cell_bold = ParagraphStyle(
            "TableCellBold",
            parent=self.styles["Normal"],
            fontName="Helvetica-Bold",
            fontSize=7.5,
            leading=10,
            textColor=colors.HexColor("#0f172a"),
        )
        self.style_badge_pass = ParagraphStyle(
            "BadgePass",
            parent=self.styles["Normal"],
            fontName="Helvetica-Bold",
            fontSize=7.5,
            leading=9,
            textColor=colors.HexColor("#15803d"),
        )
        self.style_badge_fail = ParagraphStyle(
            "BadgeFail",
            parent=self.styles["Normal"],
            fontName="Helvetica-Bold",
            fontSize=7.5,
            leading=9,
            textColor=colors.HexColor("#b91c1c"),
        )
        self.style_badge_warn = ParagraphStyle(
            "BadgeWarn",
            parent=self.styles["Normal"],
            fontName="Helvetica-Bold",
            fontSize=7.5,
            leading=9,
            textColor=colors.HexColor("#b45309"),
        )

    def generate_pdf_report(
        self,
        *,
        case_number: str,
        inspection_id: UUID,
        vendor_name: str,
        location: str,
        part_code: str,
        product_type: str = "PCB Component",
        verdict: str = "accept",
        policy_action: str = "accept",
        fraud_score: float = 0.0,
        confidence: float = 95.0,
        fraud_category: str = "clean",
        root_cause: str = "Component conforms to golden reference specifications.",
        authenticity_score: float | None = 0.95,
        reference_similarity: float | None = 0.98,
        evidence_items: list[dict[str, Any]] | None = None,
        created_at: datetime | None = None,
        quality_metrics: dict[str, Any] | None = None,
        authenticity_details: dict[str, Any] | None = None,
        detected_issues: list[str | dict[str, Any]] | None = None,
        recommendations: list[str] | None = None,
        review_decision: str | None = None,
        reviewer_comment: str | None = None,
        reviewed_at: datetime | None = None,
    ) -> str:
        """
        Builds a multi-page or single-page PDF document and saves it to disk.
        Returns the saved file path string.
        """
        safe_case = sanitize_slug(case_number, "case_number")
        output_path = resolve_safe_subpath(self.reports_dir, f"{safe_case}.pdf")

        doc = SimpleDocTemplate(
            str(output_path),
            pagesize=letter,
            leftMargin=36,
            rightMargin=36,
            topMargin=36,
            bottomMargin=36,
        )

        story: list[Any] = []

        # 1. Header Banner
        header_text = (
            "<b>VISIONFORGE AI</b> &nbsp;|&nbsp; "
            "<font color='#0284c7'>DEFENSE-GRADE HARDWARE AUDIT DOSSIER</font>"
        )
        story.append(Paragraph(header_text, self.style_title))
        timestamp_str = (created_at or datetime.now(timezone.utc)).strftime("%Y-%m-%d %H:%M:%S UTC")
        story.append(
            Paragraph(
                f"Inspection UUID: <b>{_esc(inspection_id)}</b> &nbsp;•&nbsp; Timestamp: <b>{_esc(timestamp_str)}</b>",
                self.style_subtitle,
            )
        )
        story.append(Spacer(1, 8))
        story.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor("#0284c7"), spaceAfter=10))

        # 2. Case Metadata Table
        sim_str = f"{reference_similarity * 100:.1f}%" if reference_similarity is not None else "N/A"
        meta_data = [
            [
                Paragraph("<b>Case Number:</b>", self.style_body),
                Paragraph(f"<b>{_esc(case_number)}</b>", self.style_body_bold),
                Paragraph("<b>Vendor / Supplier:</b>", self.style_body),
                Paragraph(_esc(vendor_name or "Unknown Vendor"), self.style_body),
            ],
            [
                Paragraph("<b>Part Code:</b>", self.style_body),
                Paragraph(_esc(part_code or "N/A"), self.style_body),
                Paragraph("<b>Audit Location:</b>", self.style_body),
                Paragraph(_esc(location or "N/A"), self.style_body),
            ],
            [
                Paragraph("<b>Product Type:</b>", self.style_body),
                Paragraph(_esc(str(product_type).upper()), self.style_body),
                Paragraph("<b>Golden Ref Match:</b>", self.style_body),
                Paragraph(_esc(sim_str), self.style_body),
            ],
        ]
        meta_table = Table(meta_data, colWidths=[110, 160, 110, 160])
        meta_table.setStyle(
            TableStyle([
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f8fafc")),
                ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#e2e8f0")),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ])
        )
        story.append(meta_table)
        story.append(Spacer(1, 10))

        # 3. Verdict & Policy Action Banner
        verdict_upper = str(verdict).upper()
        action_upper = str(policy_action).upper().replace("_", " ")

        if verdict_upper in ("REJECT", "QUARANTINE") or policy_action == "quarantine":
            banner_bg = colors.HexColor("#fee2e2")
            banner_border = colors.HexColor("#ef4444")
            banner_text_color = "#b91c1c"
            status_desc = "CRITICAL DEFECT DETECTED — BATCH QUARANTINED"
        elif verdict_upper in ("REVIEW", "VENDOR_VERIFICATION") or policy_action == "vendor_verification":
            banner_bg = colors.HexColor("#fef3c7")
            banner_border = colors.HexColor("#f59e0b")
            banner_text_color = "#b45309"
            status_desc = "ANOMALY FLAGGED — MANUAL QA REVIEW REQUIRED"
        elif policy_action == "retake":
            banner_bg = colors.HexColor("#e0f2fe")
            banner_border = colors.HexColor("#0284c7")
            banner_text_color = "#0369a1"
            status_desc = "OPTICAL QUALITY INSUFFICIENT — RETAKE REQUIRED"
        else:
            banner_bg = colors.HexColor("#dcfce7")
            banner_border = colors.HexColor("#10b981")
            banner_text_color = "#15803d"
            status_desc = "QUALITY SPECIFICATIONS VERIFIED — APPROVED"

        verdict_style = ParagraphStyle(
            "VerdictStyle",
            parent=self.styles["Normal"],
            fontName="Helvetica-Bold",
            fontSize=13,
            leading=16,
            textColor=colors.HexColor(banner_text_color),
            alignment=1,  # Centered
        )

        banner_content = [
            [
                Paragraph(
                    f"VERDICT: {_esc(verdict_upper)} &nbsp;&nbsp;|&nbsp;&nbsp; POLICY ACTION: {_esc(action_upper)}<br/>"
                    f"<font size=8.5><b>{_esc(status_desc)}</b></font><br/>"
                    f"<font size=8 color='#475569'>Composite Fraud Risk: <b>{fraud_score:.1f}%</b> &nbsp;•&nbsp; "
                    f"AI Confidence: <b>{confidence:.1f}%</b> &nbsp;•&nbsp; "
                    f"Classification Category: <b>{_esc(str(fraud_category).upper())}</b></font>",
                    verdict_style,
                )
            ]
        ]
        banner_table = Table(banner_content, colWidths=[540])
        banner_table.setStyle(
            TableStyle([
                ("BACKGROUND", (0, 0), (-1, -1), banner_bg),
                ("BOX", (0, 0), (-1, -1), 1.2, banner_border),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ])
        )
        story.append(banner_table)
        story.append(Spacer(1, 10))

        # 4. Stage 1 & 2: Preflight Quality & Forensic Authenticity Matrix
        story.append(Paragraph("STAGE 01 & 02: PREFLIGHT QUALITY & IMAGE FORENSICS MATRIX", self.style_section_heading))

        # Extract quality metrics without fabricating values
        qm = quality_metrics or {}
        blur_val = qm.get("blur_variance")
        if blur_val is None:
            blur_val = qm.get("sharpness")
        blur_str = f"{blur_val:.1f}" if isinstance(blur_val, (int, float)) else (_esc(blur_val) if blur_val else "N/A")
        res_str = _esc(qm.get("resolution") or "N/A")
        bright_val = qm.get("brightness")
        if isinstance(bright_val, (int, float)):
            light_str = f"Mean {bright_val:.1f}"
        else:
            light_str = _esc(qm.get("lighting") or "N/A")

        qc_passed_val = qm.get("passed")
        if qc_passed_val is True:
            qc_status = "PASSED"
            qc_color = "#15803d"
        elif qc_passed_val is False:
            qc_status = "FAILED"
            qc_color = "#b91c1c"
        else:
            qc_status = "N/A"
            qc_color = "#475569"

        # Extract authenticity metrics without fabricating scores
        auth_d = authenticity_details or {}
        auth_score_val = authenticity_score if authenticity_score is not None else auth_d.get("overall_authenticity_score")
        auth_pct = f"{float(auth_score_val) * 100:.1f}%" if isinstance(auth_score_val, (int, float)) else "N/A"
        has_auth_score = isinstance(auth_score_val, (int, float))
        ela_status = "ANOMALY FLAGGED" if auth_d.get("ela_anomaly") else ("CLEAN (Uniform Diff)" if has_auth_score else "NOT EXECUTED")
        exif_status = "MODIFIED / MISSING" if auth_d.get("exif_inconsistent") else ("EXIF VERIFIED" if has_auth_score else "NOT EXECUTED")
        screen_status = "SCREENSHOT DETECTED" if auth_d.get("screenshot_detected") else ("CLEAN (Optical Capture)" if has_auth_score else "NOT EXECUTED")
        copy_status = "CLONE BLOCKS FOUND" if auth_d.get("copy_move_detected") else ("CLEAN (No Splicing)" if has_auth_score else "NOT EXECUTED")

        matrix_rows = [
            [
                Paragraph("<b>Image Quality Gate:</b>", self.style_body),
                Paragraph(f"<font color='{qc_color}'><b>{qc_status}</b></font> ({res_str})", self.style_body),
                Paragraph("<b>Forensic Authenticity:</b>", self.style_body),
                Paragraph(f"<b>{_esc(auth_pct)}</b>", self.style_body),
            ],
            [
                Paragraph("<b>Sharpness / Blur:</b>", self.style_body),
                Paragraph(blur_str, self.style_body),
                Paragraph("<b>Error Level Analysis (ELA):</b>", self.style_body),
                Paragraph(ela_status, self.style_body),
            ],
            [
                Paragraph("<b>Lighting / Exposure:</b>", self.style_body),
                Paragraph(light_str, self.style_body),
                Paragraph("<b>EXIF Metadata Integrity:</b>", self.style_body),
                Paragraph(exif_status, self.style_body),
            ],
            [
                Paragraph("<b>Screenshot Check:</b>", self.style_body),
                Paragraph(screen_status, self.style_body),
                Paragraph("<b>Copy-Move Clone Stamp:</b>", self.style_body),
                Paragraph(copy_status, self.style_body),
            ],
        ]

        matrix_table = Table(matrix_rows, colWidths=[120, 150, 120, 150])
        matrix_table.setStyle(
            TableStyle([
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f8fafc")),
                ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#e2e8f0")),
                ("TOPPADDING", (0, 0), (-1, -1), 3.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ])
        )
        story.append(matrix_table)
        story.append(Spacer(1, 10))

        # 5. Root Cause Analysis & Justification
        story.append(Paragraph("STAGE 07: AI JUDGE FORENSIC ROOT-CAUSE ANALYSIS", self.style_section_heading))
        root_cause_table = Table(
            [[Paragraph(f"<b>Technical Root Cause & Findings:</b><br/>{_esc_multiline(root_cause)}", self.style_callout)]],
            colWidths=[540],
        )
        root_cause_table.setStyle(
            TableStyle([
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f1f5f9")),
                ("LINELEFT", (0, 0), (0, 0), 3, colors.HexColor("#0284c7")),
                ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
            ])
        )
        story.append(root_cause_table)
        story.append(Spacer(1, 8))

        # 5b. Discrete Detected Anomalies & Recommendations
        issues_list = detected_issues or []
        recs_list = recommendations or []

        if not recs_list:
            if verdict_upper in ("REJECT", "QUARANTINE"):
                recs_list = [
                    "Quarantine batch immediately from active production line",
                    "Initiate supplier counterfeit/rework root cause inquiry",
                    "Inspect serial marking and component pads under 20x optical magnification",
                ]
            elif verdict_upper in ("REVIEW", "VENDOR_VERIFICATION"):
                recs_list = [
                    "Perform manual optical inspection on target ROI regions",
                    "Verify component lot date code with authorized distributor registry",
                ]
            else:
                recs_list = ["Release batch for active production assembly and fulfillment"]

        sub_details_rows = []
        if issues_list:
            formatted_issues = "<br/>".join([
                f"• {_esc(i.get('description', i) if isinstance(i, dict) else i)}"
                for i in issues_list[:6]
            ])
            sub_details_rows.append([
                Paragraph("<b>Detected Anomaly Flags:</b>", self.style_body_bold),
                Paragraph(formatted_issues, self.style_body),
            ])

        formatted_recs = "<br/>".join([f"• {_esc(r)}" for r in recs_list[:6]])
        sub_details_rows.append([
            Paragraph("<b>Actionable Recommendations:</b>", self.style_body_bold),
            Paragraph(formatted_recs, self.style_body),
        ])

        sub_details_table = Table(sub_details_rows, colWidths=[140, 400])
        sub_details_table.setStyle(
            TableStyle([
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#fafafa")),
                ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#e2e8f0")),
                ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#e2e8f0")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ])
        )
        story.append(sub_details_table)
        story.append(Spacer(1, 10))

        # 6. Multi-Agent Evidence Table (Stage 5)
        story.append(Paragraph("STAGE 05: MULTI-AGENT EVIDENCE SWARM BREAKDOWN", self.style_section_heading))
        table_rows: list[list[Any]] = [
            [
                Paragraph("Agent", self.style_table_header),
                Paragraph("Target ROI", self.style_table_header),
                Paragraph("Status", self.style_table_header),
                Paragraph("Conf.", self.style_table_header),
                Paragraph("Latency", self.style_table_header),
                Paragraph("Technical Findings & Component Analysis", self.style_table_header),
            ]
        ]

        items = evidence_items or []
        if not items:
            table_rows.append([
                Paragraph("—", self.style_table_cell),
                Paragraph("—", self.style_table_cell),
                Paragraph("NONE", self.style_badge_warn),
                Paragraph("N/A", self.style_table_cell),
                Paragraph("—", self.style_table_cell),
                Paragraph(
                    "No multi-agent evidence records recorded (pipeline halted prior to execution or pending).",
                    self.style_table_cell,
                ),
            ])
        else:
            for item in items:
                agent = _esc(str(item.get("agent_type", item.get("agent_name", "agent"))).upper())
                roi = _esc(str(item.get("roi_id", item.get("roi", "Board ROI"))))
                is_failed = bool(item.get("failed", False))
                has_defect = bool(item.get("has_defect", False))

                if is_failed:
                    status_p = Paragraph("FAILED", self.style_badge_fail)
                elif has_defect:
                    status_p = Paragraph("DEFECT", self.style_badge_fail)
                else:
                    status_p = Paragraph("PASS", self.style_badge_pass)

                raw_conf = item.get("confidence", 0.0)
                conf_val = float(raw_conf) if raw_conf is not None else 0.0
                conf_str = f"{conf_val * 100:.0f}%" if conf_val <= 1.0 else f"{conf_val:.0f}%"
                latency_val = item.get("processing_time_ms", item.get("latency_ms", 0))
                latency_str = f"{int(latency_val)}ms" if latency_val is not None else "0ms"

                explanation_raw = str(item.get("explanation", item.get("evidence_summary", "No explanation recorded.")))
                comp_findings = item.get("component_findings")
                if isinstance(comp_findings, dict) and comp_findings:
                    counts_summary = ", ".join([f"{k}: {v}" for k, v in comp_findings.items()])
                    explanation_raw += f" [Counts: {counts_summary}]"
                elif isinstance(comp_findings, list) and comp_findings:
                    mismatches = [f"{c.get('class_name')}:{c.get('status')}" for c in comp_findings if isinstance(c, dict) and c.get("status") != "match"]
                    if mismatches:
                        explanation_raw += f" [Anomalies: {', '.join(mismatches[:3])}]"

                table_rows.append([
                    Paragraph(agent, self.style_table_cell_bold),
                    Paragraph(roi, self.style_table_cell),
                    status_p,
                    Paragraph(conf_str, self.style_table_cell),
                    Paragraph(latency_str, self.style_table_cell),
                    Paragraph(_esc(explanation_raw), self.style_table_cell),
                ])

        evidence_table = Table(table_rows, colWidths=[75, 80, 45, 40, 45, 255])
        evidence_table.setStyle(
            TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f172a")),
                ("ALIGN", (0, 0), (-1, -1), "LEFT"),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
                ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#e2e8f0")),
                ("TOPPADDING", (0, 0), (-1, -1), 3.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
            ])
        )
        story.append(evidence_table)
        story.append(Spacer(1, 10))

        # 7. Human Review Audit (if audited) & Regulatory Sign-Off Block
        signoff_elements = []

        if review_decision and str(review_decision).lower() != "pending":
            rev_date_str = reviewed_at.strftime("%Y-%m-%d %H:%M UTC") if reviewed_at else timestamp_str
            rev_rows = [
                [
                    Paragraph("<b>Human Review Decision:</b>", self.style_body),
                    Paragraph(f"<b>{_esc(str(review_decision).upper())}</b>", self.style_body_bold),
                    Paragraph("<b>Review Date:</b>", self.style_body),
                    Paragraph(_esc(rev_date_str), self.style_body),
                ],
                [
                    Paragraph("<b>Auditor Comments:</b>", self.style_body),
                    Paragraph(_esc(reviewer_comment or "Verified by QA Inspector."), self.style_body),
                    Paragraph("<b>Audit Status:</b>", self.style_body),
                    Paragraph("LOCKED & ARCHIVED", self.style_body),
                ],
            ]
            rev_table = Table(rev_rows, colWidths=[110, 160, 110, 160])
            rev_table.setStyle(
                TableStyle([
                    ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f1f5f9")),
                    ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                    ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#e2e8f0")),
                    ("TOPPADDING", (0, 0), (-1, -1), 3),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                    ("LEFTPADDING", (0, 0), (-1, -1), 6),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ])
            )
            signoff_elements.append(Paragraph("HUMAN AUDITOR REVIEW TRAIL", self.style_section_heading))
            signoff_elements.append(rev_table)
            signoff_elements.append(Spacer(1, 6))

        signoff_data = [
            [
                Paragraph("<b>Auditing Quality Inspector:</b>", self.style_body),
                Paragraph("__________________________", self.style_body),
                Paragraph("<b>Date Signed:</b>", self.style_body),
                Paragraph("____________________", self.style_body),
            ],
            [
                Paragraph("<b>Operations Lead Review:</b>", self.style_body),
                Paragraph("__________________________", self.style_body),
                Paragraph("<b>Action Applied:</b>", self.style_body),
                Paragraph(f"<b>[ {_esc(action_upper)} ]</b>", self.style_body_bold),
            ],
        ]
        signoff_table = Table(signoff_data, colWidths=[130, 150, 110, 150])
        signoff_table.setStyle(
            TableStyle([
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
            ])
        )
        signoff_elements.append(Paragraph("AUDIT VALIDATION & CHAIN OF CUSTODY SIGN-OFF", self.style_section_heading))
        signoff_elements.append(signoff_table)

        story.append(KeepTogether(signoff_elements))

        # Build document
        doc.build(story)
        logger.info("PDF inspection report generated: %s (case: %s)", output_path, case_number)
        return str(output_path)


reporting_service = ReportingService()
