# backend/tests/test_security_and_rbac.py
"""Security, RBAC, IDOR, upload validation, and path-traversal regression tests."""
from __future__ import annotations

import io
import uuid
from datetime import datetime, timezone
from pathlib import Path

import httpx
import pytest
from fastapi import UploadFile
from httpx import ASGITransport
from PIL import Image
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.core.config import Settings, get_settings
from app.core.database import Base, get_db
from app.core.security import create_access_token, hash_password
from app.main import app
from app.models.inspection import (
    Inspection,
    InspectionStatus,
    InspectionVerdict,
    PolicyAction,
    ReviewDecision,
)
from app.models.user import User, UserRole
from app.models.vendor import Vendor
from app.routers import inspections as inspections_router
from app.services.reporting_service import ReportingService, reporting_service
from app.utils.file_utils import UploadValidationError, save_upload_file


def _make_png_bytes(width: int = 16, height: int = 16, color: tuple[int, int, int] = (20, 120, 200)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color=color).save(buf, format="PNG")
    return buf.getvalue()


async def _create_test_session_factory():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    session_factory = async_sessionmaker(engine, expire_on_commit=False, class_=AsyncSession)

    async def override_get_db():
        async with session_factory() as session:
            try:
                yield session
                await session.commit()
            except Exception:
                await session.rollback()
                raise

    return engine, session_factory, override_get_db


def _auth_header(user: User) -> dict[str, str]:
    token = create_access_token({"sub": str(user.id), "role": user.role.value})
    return {"Authorization": f"Bearer {token}"}


@pytest.mark.asyncio
async def test_register_ignores_admin_role_and_admin_can_provision_roles():
    engine, session_factory, override_get_db = await _create_test_session_factory()
    app.dependency_overrides[get_db] = override_get_db

    try:
        async with session_factory() as db:
            admin = User(
                email="sec-admin@test.com",
                full_name="Sec Admin",
                hashed_password=hash_password("StrongPass123!"),
                role=UserRole.ADMIN,
                is_active=True,
            )
            db.add(admin)
            await db.commit()
            await db.refresh(admin)
            admin_headers = _auth_header(admin)

        transport = ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            # Public register must reject privilege escalation via body["role"]
            resp = await client.post(
                "/api/v1/auth/register",
                json={
                    "email": "attacker@test.com",
                    "full_name": "Would-be Admin",
                    "password": "Password123!",
                    "role": "admin",
                },
            )
            assert resp.status_code == 201, resp.text
            assert resp.json()["role"] == "operator"

            # Operator cannot invoke admin-only user creation endpoint
            op_login = await client.post(
                "/api/v1/auth/login",
                json={"email": "attacker@test.com", "password": "Password123!"},
            )
            assert op_login.status_code == 200
            op_token = op_login.json()["access_token"]

            forbidden = await client.post(
                "/api/v1/auth/users",
                headers={"Authorization": f"Bearer {op_token}"},
                json={
                    "email": "escalated@test.com",
                    "full_name": "Escalated",
                    "password": "Password123!",
                    "role": "admin",
                },
            )
            assert forbidden.status_code == 403

            # Admin can provision a new admin account
            created = await client.post(
                "/api/v1/auth/users",
                headers=admin_headers,
                json={
                    "email": "second-admin@test.com",
                    "full_name": "Second Admin",
                    "password": "Password123!",
                    "role": "admin",
                },
            )
            assert created.status_code == 201, created.text
            assert created.json()["role"] == "admin"

        async with session_factory() as verify_db:
            res = await verify_db.execute(select(User).where(User.email == "attacker@test.com"))
            stored = res.scalar_one()
            assert stored.role == UserRole.OPERATOR
    finally:
        app.dependency_overrides.clear()
        await engine.dispose()


def test_production_security_settings_and_demo_seeding_gate():
    with pytest.raises(RuntimeError, match="JWT_SECRET_KEY"):
        Settings(ENVIRONMENT="production", JWT_SECRET_KEY="change-me-in-production").validate_security_settings()

    with pytest.raises(RuntimeError, match="JWT_SECRET_KEY"):
        Settings(ENVIRONMENT="production", JWT_SECRET_KEY="too-short").validate_security_settings()

    prod_ok = Settings(
        ENVIRONMENT="production",
        JWT_SECRET_KEY="a" * 48,
        SEED_DEMO_DATA=True,
    )
    prod_ok.validate_security_settings()
    assert prod_ok.should_seed_demo_data() is False

    dev_default = Settings(ENVIRONMENT="development", SEED_DEMO_DATA=True)
    dev_default.validate_security_settings()
    assert dev_default.should_seed_demo_data() is True


@pytest.mark.asyncio
async def test_unauthenticated_sse_network_and_static_routes_return_401():
    random_id = uuid.uuid4()
    transport = ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        assert (await client.get(f"/api/v1/inspections/{random_id}/events")).status_code == 401
        assert (await client.get("/api/v1/system/network")).status_code == 401
        assert (await client.get(f"/static/uploads/{random_id}/sample.png")).status_code == 401
        assert (await client.get("/static/golden/sample.png")).status_code == 401


@pytest.mark.asyncio
async def test_operator_idor_admin_access_and_static_cookie_auth(tmp_path, monkeypatch):
    engine, session_factory, override_get_db = await _create_test_session_factory()
    app.dependency_overrides[get_db] = override_get_db

    uploads_root = tmp_path / "uploads"
    golden_root = tmp_path / "golden"
    reports_root = tmp_path / "reports"
    uploads_root.mkdir(parents=True, exist_ok=True)
    golden_root.mkdir(parents=True, exist_ok=True)
    reports_root.mkdir(parents=True, exist_ok=True)

    settings = get_settings()
    monkeypatch.setattr(settings, "UPLOAD_DIR", str(uploads_root))
    monkeypatch.setattr(settings, "GOLDEN_IMAGE_DIR", str(golden_root))
    monkeypatch.setattr(settings, "REPORTS_DIR", str(reports_root))
    monkeypatch.setattr(inspections_router, "UPLOAD_DIR", str(uploads_root))
    monkeypatch.setattr(reporting_service, "reports_dir", reports_root)

    try:
        async with session_factory() as db:
            op_a = User(
                email="op-a@test.com",
                full_name="Operator A",
                hashed_password=hash_password("PassA123!"),
                role=UserRole.OPERATOR,
                is_active=True,
            )
            op_b = User(
                email="op-b@test.com",
                full_name="Operator B",
                hashed_password=hash_password("PassB123!"),
                role=UserRole.OPERATOR,
                is_active=True,
            )
            admin = User(
                email="admin-idor@test.com",
                full_name="Admin",
                hashed_password=hash_password("AdminPass123!"),
                role=UserRole.ADMIN,
                is_active=True,
            )
            vendor = Vendor(name="Vendor X", site_name="Plant 1", code="VX-01")
            db.add_all([op_a, op_b, admin, vendor])
            await db.commit()
            await db.refresh(op_a)
            await db.refresh(op_b)
            await db.refresh(admin)
            await db.refresh(vendor)

            now = datetime.now(timezone.utc)
            insp_a_id = uuid.uuid4()
            insp_b_id = uuid.uuid4()

            (uploads_root / str(insp_a_id)).mkdir(parents=True, exist_ok=True)
            (uploads_root / str(insp_b_id)).mkdir(parents=True, exist_ok=True)
            png_bytes = _make_png_bytes()
            img_a = uploads_root / str(insp_a_id) / "a.png"
            img_b = uploads_root / str(insp_b_id) / "b.png"
            img_a.write_bytes(png_bytes)
            img_b.write_bytes(png_bytes)
            golden_img = golden_root / "ref.png"
            golden_img.write_bytes(png_bytes)

            pdf_a = reports_root / "VF-A-001.pdf"
            pdf_a.write_bytes(b"%PDF-1.4\n%fake\n")
            pdf_b = reports_root / "VF-B-001.pdf"
            pdf_b.write_bytes(b"%PDF-1.4\n%fake\n")

            insp_a = Inspection(
                id=insp_a_id,
                case_number="VF-A-001",
                vendor_id=vendor.id,
                location="Line A",
                image_paths=[str(img_a)],
                image_count=1,
                status=InspectionStatus.COMPLETED,
                verdict=InspectionVerdict.REVIEW,
                policy_action=PolicyAction.QUARANTINE,
                review_decision=ReviewDecision.PENDING,
                report_path=str(pdf_a),
                created_by=op_a.id,
                created_at=now,
                updated_at=now,
            )
            insp_b = Inspection(
                id=insp_b_id,
                case_number="VF-B-001",
                vendor_id=vendor.id,
                location="Line B",
                image_paths=[str(img_b)],
                image_count=1,
                status=InspectionStatus.COMPLETED,
                verdict=InspectionVerdict.REVIEW,
                policy_action=PolicyAction.QUARANTINE,
                review_decision=ReviewDecision.PENDING,
                report_path=str(pdf_b),
                created_by=op_b.id,
                created_at=now,
                updated_at=now,
            )
            db.add_all([insp_a, insp_b])
            await db.commit()

        headers_a = _auth_header(op_a)
        headers_admin = _auth_header(admin)

        transport = ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            # List scopes operator to own records
            list_insp = await client.get("/api/v1/inspections", headers=headers_a)
            assert list_insp.status_code == 200
            returned_ids = {item["id"] for item in list_insp.json()["items"]}
            assert returned_ids == {str(insp_a_id)}

            list_rep = await client.get("/api/v1/reports", headers=headers_a)
            assert list_rep.status_code == 200
            assert {item["id"] for item in list_rep.json()["items"]} == {str(insp_a_id)}

            # Cross-operator IDOR blocked across all single-resource routes
            assert (await client.get(f"/api/v1/inspections/{insp_b_id}", headers=headers_a)).status_code == 403
            assert (await client.get(f"/api/v1/inspections/{insp_b_id}/status", headers=headers_a)).status_code == 403
            assert (await client.get(f"/api/v1/inspections/{insp_b_id}/events", headers=headers_a)).status_code == 403
            assert (
                await client.post(
                    f"/api/v1/inspections/{insp_b_id}/review",
                    headers=headers_a,
                    json={"review_status": "APPROVED"},
                )
            ).status_code == 403
            assert (await client.post(f"/api/v1/inspections/{insp_b_id}/approve", headers=headers_a, json={})).status_code == 403
            assert (
                await client.post(
                    f"/api/v1/inspections/{insp_b_id}/override",
                    headers=headers_a,
                    json={"reviewer_comment": "override"},
                )
            ).status_code == 403
            assert (await client.get(f"/api/v1/reports/{insp_b_id}", headers=headers_a)).status_code == 403
            assert (await client.get(f"/api/v1/reports/{insp_b_id}/pdf", headers=headers_a)).status_code == 403
            assert (await client.get(f"/static/uploads/{insp_b_id}/b.png", headers=headers_a)).status_code == 403

            # Cookie set on /login allows static image & golden reads for owned resources
            login_resp = await client.post(
                "/api/v1/auth/login",
                json={"email": "op-a@test.com", "password": "PassA123!"},
            )
            assert login_resp.status_code == 200
            assert "vf_access_token" in client.cookies
            assert (await client.get(f"/static/uploads/{insp_a_id}/a.png")).status_code == 200
            assert (await client.get("/static/golden/ref.png")).status_code == 200
            assert (await client.get(f"/static/uploads/{insp_b_id}/b.png")).status_code == 403
            assert (await client.get("/static/uploads/not-a-uuid/a.png")).status_code == 404
            assert (await client.get("/static/golden/..%2F..%2Fsecret.txt")).status_code == 400

            # Admin access to network, PDF, cross-owner static, and delete cleanup
            assert (await client.get("/api/v1/system/network", headers=headers_admin)).status_code == 200
            assert (await client.get(f"/api/v1/reports/{insp_b_id}/pdf", headers=headers_admin)).status_code == 200
            assert (await client.delete(f"/api/v1/reports/{insp_a_id}", headers=headers_a)).status_code == 403

            del_resp = await client.delete(f"/api/v1/reports/{insp_a_id}", headers=headers_admin)
            assert del_resp.status_code == 204
            assert not pdf_a.exists()
            assert not (uploads_root / str(insp_a_id)).exists()
    finally:
        app.dependency_overrides.clear()
        await engine.dispose()


@pytest.mark.asyncio
async def test_upload_hardening_magic_size_bomb_and_orphan_cleanup(tmp_path, monkeypatch):
    valid_dir = tmp_path / "single"
    valid_dir.mkdir(parents=True, exist_ok=True)

    # 1. Valid PNG succeeds
    valid_upload = UploadFile(filename="board.png", file=io.BytesIO(_make_png_bytes()))
    saved = await save_upload_file(valid_upload, str(valid_dir), max_bytes=1024 * 1024, max_pixels=10_000)
    assert Path(saved).is_file()

    # 2. Magic-byte spoofing fails with 400 and cleans up
    spoof_upload = UploadFile(filename="fake.jpg", file=io.BytesIO(b"#!/bin/sh\necho pwned\n"))
    with pytest.raises(UploadValidationError) as exc_info:
        await save_upload_file(spoof_upload, str(valid_dir), max_bytes=1024 * 1024)
    assert exc_info.value.status_code == 400

    # 3. Oversized stream fails with 413
    big_upload = UploadFile(filename="huge.png", file=io.BytesIO(_make_png_bytes(64, 64)))
    with pytest.raises(UploadValidationError) as exc_info:
        await save_upload_file(big_upload, str(valid_dir), max_bytes=100)
    assert exc_info.value.status_code == 413

    # 4. Decompression bomb pixel limit fails with 413
    bomb_upload = UploadFile(filename="bomb.png", file=io.BytesIO(_make_png_bytes(32, 32)))
    with pytest.raises(UploadValidationError) as exc_info:
        await save_upload_file(bomb_upload, str(valid_dir), max_bytes=1024 * 1024, max_pixels=100)
    assert exc_info.value.status_code == 413

    # 5. Batch inspection upload cleans up orphan directory on failure
    engine, session_factory, override_get_db = await _create_test_session_factory()
    app.dependency_overrides[get_db] = override_get_db
    batch_uploads = tmp_path / "batch_uploads"
    batch_uploads.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(inspections_router, "UPLOAD_DIR", str(batch_uploads))

    try:
        async with session_factory() as db:
            op = User(
                email="op-upload@test.com",
                full_name="Upload Operator",
                hashed_password=hash_password("Pass123!"),
                role=UserRole.OPERATOR,
                is_active=True,
            )
            vendor = Vendor(name="Vendor Y", site_name="Line 2", code="VY-01")
            db.add_all([op, vendor])
            await db.commit()
            await db.refresh(op)
            await db.refresh(vendor)

        headers = _auth_header(op)
        transport = ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.post(
                "/api/v1/inspections",
                headers=headers,
                data={"vendor_id": str(vendor.id), "location": "Bench 1", "product_type": "pcb"},
                files=[
                    ("images", ("good.png", _make_png_bytes(), "image/png")),
                    ("images", ("bad.jpg", b"not-an-image", "image/jpeg")),
                ],
            )
        assert resp.status_code == 400
        assert list(batch_uploads.iterdir()) == []
    finally:
        app.dependency_overrides.clear()
        await engine.dispose()


@pytest.mark.asyncio
async def test_products_and_reporting_path_traversal_blocked(tmp_path, monkeypatch):
    engine, session_factory, override_get_db = await _create_test_session_factory()
    app.dependency_overrides[get_db] = override_get_db

    golden_root = tmp_path / "golden"
    reports_root = tmp_path / "reports"
    golden_root.mkdir(parents=True, exist_ok=True)
    reports_root.mkdir(parents=True, exist_ok=True)
    settings = get_settings()
    monkeypatch.setattr(settings, "GOLDEN_IMAGE_DIR", str(golden_root))
    monkeypatch.setattr(reporting_service, "reports_dir", reports_root)

    try:
        async with session_factory() as db:
            admin = User(
                email="admin-trav@test.com",
                full_name="Trav Admin",
                hashed_password=hash_password("Pass123!"),
                role=UserRole.ADMIN,
                is_active=True,
            )
            vendor = Vendor(name="Vendor T", site_name="Plant T", code="VT-01")
            db.add_all([admin, vendor])
            await db.commit()
            await db.refresh(admin)
            await db.refresh(vendor)

            outside_file = tmp_path / "secret.pdf"
            outside_file.write_bytes(b"SECRET")
            insp = Inspection(
                case_number="VF-TRAV-001",
                vendor_id=vendor.id,
                location="Line T",
                image_paths=[],
                image_count=0,
                status=InspectionStatus.COMPLETED,
                verdict=InspectionVerdict.ACCEPT,
                policy_action=PolicyAction.ACCEPT,
                review_decision=ReviewDecision.PENDING,
                report_path=str(outside_file),
                created_by=admin.id,
            )
            db.add(insp)
            await db.commit()
            await db.refresh(insp)

        admin_headers = _auth_header(admin)
        transport = ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            # Traverse via part_code in /products/upload
            up_resp = await client.post(
                "/api/v1/products/upload",
                headers=admin_headers,
                data={"product_type": "pcb", "part_name": "Evil", "part_code": "../../evil"},
                files={"image": ("ref.png", _make_png_bytes(), "image/png")},
            )
            assert up_resp.status_code == 400

            # Traverse via image_path in JSON /products
            create_resp = await client.post(
                "/api/v1/products",
                headers=admin_headers,
                json={
                    "part_id": "PCB-01",
                    "part_name": "Board",
                    "view_angle": "top",
                    "image_path": "../../etc/passwd",
                },
            )
            assert create_resp.status_code == 400

            # Escaped report_path in DB is rejected cleanly
            pdf_resp = await client.get(f"/api/v1/reports/{insp.id}/pdf", headers=admin_headers)
            assert pdf_resp.status_code == 400

        # ReportingService blocks traversal in case_number
        svc = ReportingService(reports_dir=str(reports_root))
        with pytest.raises(UploadValidationError):
            svc.generate_pdf_report(
                inspection_id=uuid.uuid4(),
                case_number="../../escape",
                vendor_name="Vendor",
                part_code="PART-1",
                product_type="pcb",
                location="Line 1",
                verdict="accept",
                policy_action="auto_approve",
            )
    finally:
        app.dependency_overrides.clear()
        await engine.dispose()
