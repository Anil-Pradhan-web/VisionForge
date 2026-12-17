# backend/tests/test_pipeline_e2e_contracts.py
"""End-to-end contracts for Checkpoints 2 & 3 (DB/Alembic, PDF, LangGraph, Offline, Alignment)."""
from __future__ import annotations

import os
import sqlite3
import uuid
from unittest.mock import AsyncMock, patch

import cv2
import httpx
import numpy as np
import pytest
from httpx import ASGITransport
from PIL import Image
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.core.database import Base
from app.core import database as db_module
from app.main import app
from app.models.inspection import (
    Inspection,
    InspectionStatus,
    InspectionVerdict,
    PolicyAction,
)
from app.models.product import GoldenReference
from app.models.user import User, UserRole
from app.models.vendor import Vendor
from app.pipeline.agents.structural_agent import StructuralAgent
from app.pipeline.stages.evidence_execution import align_inspection_to_golden
from app.pipeline.stages.evidence_fusion import run_evidence_fusion
from app.pipeline.stages.judge import JudgeVerdictResponse, run_judge
from app.pipeline.stages.policy_engine import run_policy_engine
from app.pipeline.stages.reference_match import run_reference_match
from app.pipeline.state import InspectionState
from app.pipeline.workflow import PipelineGraphState, pipeline_graph, run_inspection_pipeline
from app.services.embedding_service import EmbeddingService
from app.services.reporting_service import ReportingService, build_report_telemetry, reporting_service
from app.shared.evidence_store import AgentType, EvidenceStore
from app.shared.llm_client import (
    LLMCapability,
    LLMClient,
    LLMClientConfig,
    LLMClientError,
    LLMMessage,
    LLMProvider,
    LLMRequest,
    LLMTask,
    ModelRoute,
    ModelRouting,
    ProviderConfig,
    TaskRouting,
)
from app.shared.memory import PipelineStageName, StageResult, WorkingMemory


def _unit_vec(seed: int, dim: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    vec = rng.normal(size=dim).astype(np.float32)
    return vec / np.linalg.norm(vec)


# ── Checkpoint 2: Alembic, SQLite pragmas, /ready, PDF safety & decoupling ──

def test_alembic_upgrade_and_sqlite_pragmas(tmp_path):
    from alembic import command
    from alembic.config import Config

    db_file = tmp_path / "alembic_test.db"
    sync_url = f"sqlite:///{db_file.as_posix()}"
    backend_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

    cfg = Config(os.path.join(backend_dir, "alembic.ini"))
    cfg.set_main_option("script_location", os.path.join(backend_dir, "migrations"))

    # Use sync sqlite for Alembic upgrade checks against 001 -> 002
    from app.core.config import get_settings

    settings = get_settings()
    orig_url = settings.DATABASE_URL
    settings.DATABASE_URL = f"sqlite+aiosqlite:///{db_file.as_posix()}"
    try:
        command.upgrade(cfg, "001_initial_tables")
        eng = create_engine(sync_url)
        cols_001 = {c["name"] for c in inspect(eng).get_columns("inspections")}
        vendor_cols_001 = {c["name"] for c in inspect(eng).get_columns("vendors")}
        assert "status" not in cols_001
        assert "error_message" not in cols_001
        assert "is_active" not in vendor_cols_001
        eng.dispose()

        command.upgrade(cfg, "head")
        eng = create_engine(sync_url)
        cols_002 = {c["name"] for c in inspect(eng).get_columns("inspections")}
        vendor_cols_002 = {c["name"] for c in inspect(eng).get_columns("vendors")}
        assert "status" in cols_002
        assert "error_message" in cols_002
        assert "is_active" in vendor_cols_002
        eng.dispose()

        command.downgrade(cfg, "001_initial_tables")
        eng = create_engine(sync_url)
        cols_down = {c["name"] for c in inspect(eng).get_columns("inspections")}
        assert "status" not in cols_down
        eng.dispose()
    finally:
        settings.DATABASE_URL = orig_url

    # Verify WAL, busy_timeout & foreign_keys pragma helper directly
    conn = sqlite3.connect(str(db_file))
    from app.core.database import _configure_sqlite_pragmas

    _configure_sqlite_pragmas(conn, None)
    cur = conn.cursor()
    cur.execute("PRAGMA journal_mode")
    assert cur.fetchone()[0].lower() == "wal"
    cur.execute("PRAGMA busy_timeout")
    assert int(cur.fetchone()[0]) >= 5000
    cur.execute("PRAGMA foreign_keys")
    assert int(cur.fetchone()[0]) == 1
    cur.close()
    conn.close()


@pytest.mark.asyncio
async def test_readiness_endpoint_reports_503_when_db_down(monkeypatch):
    transport = ASGITransport(app=app)
    with patch("app.main.check_db_connection", new=AsyncMock(return_value=False)):
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.get("/ready")
            assert resp.status_code == 503
            assert resp.json()["database"] is False

    with patch("app.main.check_db_connection", new=AsyncMock(return_value=True)):
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.get("/ready")
            assert resp.status_code == 200
            assert resp.json()["database"] is True


def test_reporting_xml_escape_and_no_synthetic_pass_rows(tmp_path):
    svc = ReportingService(reports_dir=str(tmp_path))
    pdf_path = svc.generate_pdf_report(
        case_number="CASE-XML-001",
        inspection_id=uuid.uuid4(),
        vendor_name="Acme & Sons <QA>",
        location="Bay <1> & North",
        part_code="IC-5V<3A",
        product_type="pcb",
        verdict="review",
        policy_action="vendor_verification",
        fraud_score=42.0,
        confidence=0.0,
        fraud_category="unreadable_&_low",
        root_cause="Voltage check: V < 5.0V & R > 10Ω <script>alert(1)</script>",
        authenticity_score=None,
        reference_similarity=None,
        evidence_items=[],
        quality_metrics={"passed": False, "resolution": "640x480", "blur_variance": 25.0, "brightness": 12.5},
        authenticity_details={},
        detected_issues=["OCR <bad> & mismatch"],
        recommendations=["Check R1 & C2 < 10mm"],
        review_decision="overridden",
        reviewer_comment="Note: <tag> & special chars",
    )
    assert os.path.isfile(pdf_path)
    with open(pdf_path, "rb") as fh:
        raw = fh.read()
    assert raw.startswith(b"%PDF-")

    qm, _, _, _ = build_report_telemetry(
        [
            {
                "stage": "quality_check",
                "data": {"per_image": [{"passed": True, "metrics": {"width": 3840, "height": 2160, "blur_variance": 420.5, "brightness": 128.0}}]},
            }
        ],
        quality_passed=True,
        authenticity_score=0.98,
    )
    assert qm["resolution"] == "3840x2160"
    assert qm["blur_variance"] == 420.5
    assert qm["brightness"] == 128.0


@pytest.mark.asyncio
async def test_pipeline_commits_verdict_before_pdf_error_and_maps_retake_to_pending(tmp_path):
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    session_factory = async_sessionmaker(engine, expire_on_commit=False, class_=AsyncSession)

    # Blurry uniform image forces Stage 1 RETAKE
    blurry_path = tmp_path / "blurry.png"
    cv2.imwrite(str(blurry_path), np.full((600, 800, 3), 120, dtype=np.uint8))

    try:
        async with session_factory() as db:
            user = User(
                email="wf@test.com",
                full_name="Workflow Op",
                hashed_password="hash",
                role=UserRole.OPERATOR,
                is_active=True,
            )
            vendor = Vendor(name="V", site_name="S", code="V-WF")
            db.add_all([user, vendor])
            await db.commit()
            await db.refresh(user)
            await db.refresh(vendor)

            insp = Inspection(
                case_number="CASE-WF-RETAKE",
                vendor_id=vendor.id,
                location="Line 1",
                image_paths=[str(blurry_path)],
                image_count=1,
                status=InspectionStatus.PENDING,
                created_by=user.id,
            )
            db.add(insp)
            await db.commit()
            await db.refresh(insp)
            insp_id = insp.id

        with patch.object(reporting_service, "generate_pdf_report", side_effect=RuntimeError("Disk full")):
            async with session_factory() as run_db:
                await run_inspection_pipeline(insp_id, run_db)

        async with session_factory() as verify_db:
            stored = await verify_db.get(Inspection, insp_id)
            assert stored is not None
            assert stored.status == InspectionStatus.COMPLETED
            assert stored.policy_action == PolicyAction.RETAKE
            assert stored.verdict == InspectionVerdict.PENDING
            assert stored.report_path is None
    finally:
        await engine.dispose()


# ── Checkpoint 3: LangGraph short-circuits, offline CLIP, gateway cooldown, alignment & fusion ──

@pytest.mark.asyncio
async def test_langgraph_short_circuits_on_stage2_hard_block_and_stage3_flagged():
    # Stage 2 hard-block -> bypasses Stages 3-7 directly to Policy Engine -> QUARANTINE
    state_s2 = InspectionState(
        memory=WorkingMemory(inspection_id=uuid.uuid4(), image_paths=["dummy.jpg"]),
        evidence=EvidenceStore(),
    )

    async def mock_qc_pass(state):
        await state.memory.update(quality_passed=True)
        return await state.record_stage(StageResult(stage=PipelineStageName.QUALITY_CHECK, status="passed"))

    async def mock_auth_hard_block(state):
        await state.memory.update(authenticity_score=0.10, authenticity_flagged=True)
        return await state.record_stage(
            StageResult(stage=PipelineStageName.AUTHENTICITY, status="failed", error="Hard-block fake")
        )

    with (
        patch("app.pipeline.workflow.run_quality_check", side_effect=mock_qc_pass),
        patch("app.pipeline.workflow.run_authenticity_stage", side_effect=mock_auth_hard_block),
    ):
        await pipeline_graph.ainvoke({"inspection_id": str(state_s2.memory.inspection_id), "state": state_s2, "error": None})

    stages_s2 = [r.stage for r in state_s2.memory.stage_history]
    assert PipelineStageName.REFERENCE_MATCH not in stages_s2
    assert PipelineStageName.ROI_SCHEDULER not in stages_s2
    assert state_s2.memory.policy_action == PolicyAction.QUARANTINE.value

    # Stage 3 flagged -> bypasses Stages 4-7 directly to Policy Engine -> VENDOR_VERIFICATION (never ACCEPT)
    state_s3 = InspectionState(
        memory=WorkingMemory(inspection_id=uuid.uuid4(), image_paths=["dummy.jpg"]),
        evidence=EvidenceStore(),
    )

    async def mock_auth_pass(state):
        await state.memory.update(authenticity_score=0.95, authenticity_flagged=False)
        return await state.record_stage(StageResult(stage=PipelineStageName.AUTHENTICITY, status="passed"))

    async def mock_ref_flagged(state):
        return await state.record_stage(
            StageResult(stage=PipelineStageName.REFERENCE_MATCH, status="flagged", error="No match")
        )

    with (
        patch("app.pipeline.workflow.run_quality_check", side_effect=mock_qc_pass),
        patch("app.pipeline.workflow.run_authenticity_stage", side_effect=mock_auth_pass),
        patch("app.pipeline.workflow.run_reference_match", side_effect=mock_ref_flagged),
    ):
        await pipeline_graph.ainvoke({"inspection_id": str(state_s3.memory.inspection_id), "state": state_s3, "error": None})

    stages_s3 = [r.stage for r in state_s3.memory.stage_history]
    assert PipelineStageName.ROI_SCHEDULER not in stages_s3
    assert PipelineStageName.EVIDENCE_EXECUTION not in stages_s3
    assert PipelineStageName.JUDGE not in stages_s3
    assert state_s3.memory.policy_action == PolicyAction.VENDOR_VERIFICATION.value


@pytest.mark.asyncio
async def test_offline_clip_companion_fallback_when_gemini_index_loses_internet(tmp_path, monkeypatch):
    from app.pipeline.stages import reference_match as rm

    golden_img_path = tmp_path / "golden_board.png"
    cv2.imwrite(str(golden_img_path), np.full((120, 160, 3), 180, dtype=np.uint8))
    inspect_img_path = tmp_path / "inspect_board.png"
    cv2.imwrite(str(inspect_img_path), np.full((120, 160, 3), 180, dtype=np.uint8))

    golden = GoldenReference(
        id=uuid.uuid4(),
        part_id="PCB-MCU-V2",
        part_name="MCU Board",
        image_path=str(golden_img_path),
        view_angle="front",
    )

    svc = EmbeddingService()
    monkeypatch.setattr(svc, "_generate_clip_embedding", lambda img: _unit_vec(7, dim=512))
    monkeypatch.setattr(
        svc,
        "_generate_gemini_embedding",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("Connection failed ?key=SUPER_SECRET_KEY")),
    )

    # Primary index is 3072D Gemini; companion CLIP index holds same ID in 512D
    svc.build_index(np.vstack([_unit_vec(99, dim=3072)]), [str(golden.id)], provider="gemini")
    svc.rebuild_clip_fallback([(str(golden_img_path), str(golden.id))])
    index_path = tmp_path / "golden.index"
    svc.save_index(index_path)

    reloaded = EmbeddingService()
    assert reloaded.load_index(index_path) is True
    monkeypatch.setattr(reloaded, "_generate_clip_embedding", lambda img: _unit_vec(7, dim=512))
    monkeypatch.setattr(
        reloaded,
        "_generate_gemini_embedding",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("Connection failed ?key=SUPER_SECRET_KEY")),
    )
    monkeypatch.setattr(rm, "embedding_service", reloaded)

    class _Scalar:
        def scalar_one_or_none(self):
            return golden

    class _FakeDB:
        async def execute(self, _q):
            return _Scalar()

    state = InspectionState(
        memory=WorkingMemory(inspection_id=uuid.uuid4(), image_paths=[str(inspect_img_path)]),
        evidence=EvidenceStore(),
    )
    res = await rm.run_reference_match(state, db=_FakeDB())
    assert res.status == "passed"
    assert res.data["degraded_offline"] is True
    assert res.data["embedding_provider"] == "clip_offline_fallback"
    assert state.memory.degraded_offline is True
    assert state.memory.golden_reference_id == golden.id


@pytest.mark.asyncio
async def test_llm_gateway_cooldown_and_secret_redaction_and_judge_coercion():
    cfg = LLMClientConfig(
        groq=ProviderConfig(
            provider=LLMProvider.GROQ,
            api_key="groq-secret-key",
            base_url="https://api.groq.test/v1",
            text_model="groq-judge",
            vision_model="groq-vlm",
            max_retries=1,
            initial_backoff_seconds=0.01,
        ),
        gemini=ProviderConfig(
            provider=LLMProvider.GEMINI,
            api_key="AIza_SUPER_SECRET",
            base_url="https://api.gemini.test/v1",
            text_model="gemini-judge",
            vision_model="gemini-vlm",
            max_retries=1,
            initial_backoff_seconds=0.01,
        ),
        routing=ModelRouting(
            judge=TaskRouting(
                primary=ModelRoute(provider=LLMProvider.GROQ, model="groq-judge"),
                fallback=ModelRoute(provider=LLMProvider.GEMINI, model="gemini-judge"),
            ),
            vlm=TaskRouting(
                primary=ModelRoute(provider=LLMProvider.GEMINI, model="gemini-vlm"),
                fallback=ModelRoute(provider=LLMProvider.GROQ, model="groq-vlm"),
            ),
        ),
    )

    mock_http = AsyncMock(spec=httpx.AsyncClient)
    # Call 1: Gemini returns 429 with Retry-After -> triggers cooldown & failover to Groq
    mock_http.post.side_effect = [
        httpx.Response(
            status_code=429,
            headers={"retry-after": "30"},
            text="Quota hit for https://api.gemini.test/v1?key=AIza_SUPER_SECRET",
            request=httpx.Request("POST", "https://api.gemini.test/v1?key=AIza_SUPER_SECRET"),
        ),
        httpx.Response(
            status_code=200,
            json={"choices": [{"message": {"content": "Groq OK"}, "finish_reason": "stop"}]},
            request=httpx.Request("POST", "https://api.groq.test/v1/chat/completions"),
        ),
        httpx.Response(
            status_code=200,
            json={"choices": [{"message": {"content": "Groq direct skip"}, "finish_reason": "stop"}]},
            request=httpx.Request("POST", "https://api.groq.test/v1/chat/completions"),
        ),
    ]

    client = LLMClient(config=cfg, http_client=mock_http)
    req = LLMRequest(
        task=LLMTask.VLM,
        capability=LLMCapability.VISION,
        messages=[LLMMessage(role="user", content="inspect")],
        images=[{"source": "ZmFrZQ==", "mime_type": "image/jpeg"}],
        preferred_provider=LLMProvider.GEMINI,
    )
    resp1 = await client.generate_vision(req)
    assert resp1.provider == LLMProvider.GROQ
    assert resp1.used_fallback is True
    assert client.is_in_cooldown(LLMProvider.GEMINI) is True

    # Call 2: even with preferred_provider=GEMINI, circuit breaker skips Gemini (0 HTTP calls to Gemini)
    resp2 = await client.generate_vision(req)
    assert resp2.provider == LLMProvider.GROQ
    assert mock_http.post.call_count == 3

    # Also verify Gemini key redaction when both fail
    mock_http2 = AsyncMock(spec=httpx.AsyncClient)
    mock_http2.post.side_effect = httpx.ConnectError("dial failed https://api.gemini.test/v1/m:generateContent?key=AIza_LEAK_CHECK")
    client2 = LLMClient(config=cfg, http_client=mock_http2)
    with pytest.raises(LLMClientError) as exc_info:
        await client2.generate_vision(req)
    for err in exc_info.value.errors:
        assert "AIza_LEAK_CHECK" not in err.message

    # Judge unknown verdict coerces safely to "review" (never "accept") & invalid conf -> 0.50
    ambiguous = JudgeVerdictResponse(
        verdict="indeterminate_status",
        confidence="not-a-number",
        fraud_category="unknown",
        root_cause_reasoning="Ambiguous evidence.",
    )
    assert ambiguous.verdict == "review"
    assert ambiguous.confidence == 0.50


@pytest.mark.asyncio
async def test_fusion_incomplete_coverage_prevents_accept_and_structural_enforces_expected_count():
    state = InspectionState(
        memory=WorkingMemory(inspection_id=uuid.uuid4(), quality_passed=True, similarity_score=0.95),
        evidence=EvidenceStore(),
    )
    # 1 clean ROI + 1 failed OCR ROI -> incomplete coverage -> fraud_probability >= 0.35 & VENDOR_VERIFICATION
    await state.append_evidence(
        agent_type=AgentType.STRUCTURAL,
        roi_id="clean_bank",
        confidence=0.98,
        evidence={"ssim_score": 0.98, "match_status": "match"},
        explanation="Clean",
        processing_time_ms=10.0,
    )
    await state.append_evidence(
        agent_type=AgentType.OCR,
        roi_id="serial_label",
        confidence=0.0,
        evidence={"error": "EasyOCR crash"},
        explanation="OCR failed",
        processing_time_ms=5.0,
        failed=True,
        failure_reason="EasyOCR crash",
    )

    fused = await run_evidence_fusion(state)
    assert fused.status == "flagged"
    assert fused.data["incomplete_coverage"] is True
    assert state.memory.fraud_probability >= 0.35

    with patch("app.shared.llm_client.LLMClient.generate_json", side_effect=RuntimeError("offline")):
        await run_judge(state)
    policy = await run_policy_engine(state)
    assert policy.data["policy_action"] == PolicyAction.VENDOR_VERIFICATION.value

    # StructuralAgent enforces ROI expectedCount even when golden crop yielded fewer detections
    class _FakeBox:
        def __init__(self, c, conf):
            self.cls = [c]
            self.conf = [conf]
            self.xywhn = [[0.5, 0.5, 0.1, 0.1]]

    class _FakeRes:
        def __init__(self, items):
            self.boxes = [_FakeBox(c, conf) for c, conf in items]

    class _FakeYOLO:
        names = {0: "capacitor"}

        def predict(self, source, conf=0.20, verbose=False):
            return [_FakeRes([(0, 0.90), (0, 0.88)])]  # only 2 detected on both

    agent = StructuralAgent(yolo_model=_FakeYOLO(), enable_yolo=True)
    img = np.full((120, 120, 3), 120, dtype=np.uint8)
    result = await agent.run(
        golden_roi=img,
        inspection_roi=img,
        roi_data={
            "roi_id": "cap_bank",
            "expectedComponents": [{"className": "capacitor", "expectedCount": 4, "required": True}],
        },
    )
    assert result.has_defect is True
    assert result.evidence["missing_components"][0]["expected_count"] == 4
    assert result.evidence["missing_components"][0]["inspection_count"] == 2
    assert result.evidence["missing_components"][0]["diff"] == -2


def test_orb_homography_alignment_compensates_translation():
    rng = np.random.default_rng(42)
    golden_cv = np.full((400, 500, 3), 40, dtype=np.uint8)
    # Create rich distinct PCB-like fiducials/traces so ORB features lock accurately
    for i in range(40):
        x, y = int(rng.integers(40, 440)), int(rng.integers(40, 340))
        w, h = int(rng.integers(12, 35)), int(rng.integers(12, 35))
        color = (int(rng.integers(120, 255)), int(rng.integers(100, 255)), int(rng.integers(80, 255)))
        cv2.rectangle(golden_cv, (x, y), (x + w, y + h), color, -1)
        cv2.circle(golden_cv, (x + w // 2, y + h // 2), 4, (20, 20, 20), 1)

    M = np.float32([[1, 0, 22], [0, 1, -15]])
    shifted_cv = cv2.warpAffine(golden_cv, M, (500, 400), borderMode=cv2.BORDER_REPLICATE)

    golden_pil = Image.fromarray(cv2.cvtColor(golden_cv, cv2.COLOR_BGR2RGB))
    shifted_pil = Image.fromarray(cv2.cvtColor(shifted_cv, cv2.COLOR_BGR2RGB))

    aligned_pil, meta = align_inspection_to_golden(golden_pil, shifted_pil)
    assert meta["aligned"] is True
    assert meta["inliers"] >= 10

    aligned_cv = cv2.cvtColor(np.array(aligned_pil), cv2.COLOR_RGB2BGR)
    interior_diff_before = float(np.mean(np.abs(golden_cv[50:-50, 50:-50].astype(float) - shifted_cv[50:-50, 50:-50].astype(float))))
    interior_diff_after = float(np.mean(np.abs(golden_cv[50:-50, 50:-50].astype(float) - aligned_cv[50:-50, 50:-50].astype(float))))
    assert interior_diff_after < interior_diff_before * 0.25


@pytest.mark.asyncio
async def test_init_db_migrates_legacy_sqlite_enums_and_vendor_is_active(tmp_path):
    """Ensure legacy pre-upgrade SQLite DBs with uppercase enums and missing columns boot cleanly."""
    from app.models.evidence import Evidence
    from app.models.inspection import ReviewDecision
    from app.core.security import hash_password
    from sqlalchemy import select

    legacy_db = tmp_path / "legacy_visionforge.db"
    conn = sqlite3.connect(legacy_db)
    conn.executescript(
        """
        CREATE TABLE users (
            id UUID NOT NULL PRIMARY KEY,
            email VARCHAR(255) NOT NULL,
            hashed_password VARCHAR(255) NOT NULL,
            full_name VARCHAR(255) NOT NULL,
            role VARCHAR(8) NOT NULL,
            is_active BOOLEAN NOT NULL,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP NOT NULL,
            updated_at DATETIME DEFAULT CURRENT_TIMESTAMP NOT NULL
        );
        CREATE TABLE vendors (
            id UUID NOT NULL PRIMARY KEY,
            name VARCHAR(255) NOT NULL,
            site_name VARCHAR(255) NOT NULL,
            code VARCHAR(50) NOT NULL,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP NOT NULL,
            updated_at DATETIME DEFAULT CURRENT_TIMESTAMP NOT NULL
        );
        CREATE TABLE golden_references (
            id UUID NOT NULL PRIMARY KEY,
            part_id VARCHAR(100) NOT NULL,
            part_name VARCHAR(255) NOT NULL,
            image_path VARCHAR(512) NOT NULL,
            thumbnail_path VARCHAR(512),
            embedding_id VARCHAR(100),
            roi_template_path VARCHAR(512),
            view_angle VARCHAR(50) NOT NULL,
            description TEXT,
            meta JSON,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP NOT NULL,
            updated_at DATETIME DEFAULT CURRENT_TIMESTAMP NOT NULL
        );
        CREATE TABLE inspections (
            id UUID NOT NULL PRIMARY KEY,
            case_number VARCHAR(50) NOT NULL,
            vendor_id UUID NOT NULL,
            location VARCHAR(255) NOT NULL,
            golden_reference_id UUID,
            image_paths JSON NOT NULL,
            image_count INTEGER NOT NULL,
            status VARCHAR(10) NOT NULL,
            error_message VARCHAR(2000),
            quality_passed BOOLEAN NOT NULL,
            quality_failure_reason VARCHAR(500),
            authenticity_score FLOAT,
            authenticity_flagged BOOLEAN NOT NULL,
            reference_similarity FLOAT,
            fraud_probability FLOAT,
            judge_confidence FLOAT,
            fraud_category VARCHAR(100),
            root_cause VARCHAR(4000),
            verdict VARCHAR(7) NOT NULL,
            policy_action VARCHAR(19),
            report_path VARCHAR(500),
            review_decision VARCHAR(10) NOT NULL,
            reviewed_by UUID,
            reviewer_comment VARCHAR(2000),
            reviewed_at DATETIME,
            created_by UUID NOT NULL,
            working_memory JSON,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP NOT NULL,
            updated_at DATETIME DEFAULT CURRENT_TIMESTAMP NOT NULL
        );
        CREATE TABLE evidence (
            id UUID NOT NULL PRIMARY KEY,
            inspection_id UUID NOT NULL,
            agent_type VARCHAR(10) NOT NULL,
            detector_name VARCHAR(100) NOT NULL,
            confidence FLOAT NOT NULL,
            roi_id VARCHAR(100) NOT NULL,
            roi_type VARCHAR(50) NOT NULL,
            bounding_box JSON NOT NULL,
            detected_count INTEGER,
            expected_count INTEGER,
            component_findings JSON,
            evidence_summary VARCHAR(2000) NOT NULL,
            explanation VARCHAR(2000) NOT NULL,
            raw_output JSON,
            processing_time_ms INTEGER NOT NULL,
            failed BOOLEAN NOT NULL,
            failure_reason VARCHAR(500),
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP NOT NULL
        );
        """
    )

    user_id = uuid.uuid4().hex
    vendor_id = uuid.uuid4().hex
    insp_id = uuid.uuid4().hex
    ev_id = uuid.uuid4().hex
    conn.execute(
        "INSERT INTO users (id, email, hashed_password, full_name, role, is_active) VALUES (?, ?, ?, ?, ?, ?)",
        (user_id, "admin@visionforge.ai", hash_password("adminpassword123"), "Admin", "ADMIN", 1),
    )
    conn.execute(
        "INSERT INTO vendors (id, name, site_name, code) VALUES (?, ?, ?, ?)",
        (vendor_id, "Legacy Vendor", "Site A", "LEG-01"),
    )
    conn.execute(
        """
        INSERT INTO inspections (
            id, case_number, vendor_id, location, image_paths, image_count,
            status, quality_passed, authenticity_flagged, verdict, policy_action,
            review_decision, created_by
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            insp_id, "CASE-LEGACY-001", vendor_id, "Line 1", '["img.png"]', 1,
            "COMPLETED", 1, 0, "REJECT", "QUARANTINE", "APPROVED", user_id,
        ),
    )
    conn.execute(
        """
        INSERT INTO evidence (
            id, inspection_id, agent_type, detector_name, confidence, roi_id,
            roi_type, bounding_box, evidence_summary, explanation, processing_time_ms, failed
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (ev_id, insp_id, "OCR", "easyocr", 0.9, "roi1", "text", "{}", "ok", "ok", 50, 0),
    )
    conn.commit()
    conn.close()

    test_engine = create_async_engine(f"sqlite+aiosqlite:///{legacy_db}")
    test_session_factory = async_sessionmaker(bind=test_engine, class_=AsyncSession, expire_on_commit=False)

    orig_engine = db_module.engine
    orig_session_local = db_module.AsyncSessionLocal
    try:
        db_module.engine = test_engine
        db_module.AsyncSessionLocal = test_session_factory
        await db_module.init_db()

        async with test_session_factory() as s:
            u = (await s.execute(select(User).where(User.email == "admin@visionforge.ai"))).scalar_one()
            v = (await s.execute(select(Vendor).where(Vendor.code == "LEG-01"))).scalar_one()
            insp = (await s.execute(select(Inspection).where(Inspection.case_number == "CASE-LEGACY-001"))).scalar_one()
            ev = (await s.execute(select(Evidence).where(Evidence.inspection_id == insp.id))).scalar_one()

            assert u.role == UserRole.ADMIN
            assert v.is_active is True
            assert insp.status == InspectionStatus.COMPLETED
            assert insp.verdict == InspectionVerdict.REJECT
            assert insp.policy_action == PolicyAction.QUARANTINE
            assert insp.review_decision == ReviewDecision.APPROVED
            assert ev.agent_type == AgentType.OCR
    finally:
        db_module.engine = orig_engine
        db_module.AsyncSessionLocal = orig_session_local
        await test_engine.dispose()
