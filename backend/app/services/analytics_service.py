# backend/app/services/analytics_service.py
"""
Analytics Service — SQL-Aggregated KPI & Risk Queries.

Provides DB-side SQL aggregations (no full-table ORM Python scans) for:
- Summary KPI Cards (total, fraud count, fraud rate, pending reviews)
- Vendor Risk Matrix (vendor breakdown, risk categorization)
- Location Distribution (inspections & fraud by audit location)
- Time Series / Trend Analysis (daily trend grouping)
- Operator Performance Breakdown (auditor inspection counts & review metrics)

Includes strict Role-Based Access Control (RBAC):
- Operators only see their own inspection data (`created_by == user.id`).
- Admins see organization-wide metrics + operator performance.
"""

from __future__ import annotations

import logging
from datetime import date, datetime

from sqlalchemy import and_, case, func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.inspection import (
    Inspection,
    InspectionStatus,
    InspectionVerdict,
    PolicyAction,
    ReviewDecision,
)
from app.models.user import User, UserRole
from app.models.vendor import Vendor
from app.schemas.analytics import (
    LocationRiskItem,
    LocationRiskResponse,
    MonthlyTrendItem,
    MonthlyTrendResponse,
    OperatorPerformanceItem,
    OperatorPerformanceResponse,
    SummaryMetricsResponse,
    VendorRiskItem,
    VendorRiskResponse,
)

logger = logging.getLogger("app.services.analytics_service")


def _fraud_predicate():
    return or_(
        Inspection.verdict == InspectionVerdict.REJECT,
        Inspection.policy_action == PolicyAction.QUARANTINE,
        and_(
            Inspection.fraud_probability.is_not(None),
            Inspection.fraud_probability >= 0.70,
        ),
    )


def _accepted_predicate():
    return or_(
        Inspection.verdict == InspectionVerdict.ACCEPT,
        Inspection.policy_action == PolicyAction.ACCEPT,
    )


def _pending_review_predicate():
    return or_(
        Inspection.verdict == InspectionVerdict.REVIEW,
        Inspection.policy_action == PolicyAction.VENDOR_VERIFICATION,
        and_(
            Inspection.review_decision == ReviewDecision.PENDING,
            Inspection.status == InspectionStatus.COMPLETED,
        ),
    )


class AnalyticsService:
    """Service providing SQL-aggregated inspection analytics with RBAC filtering."""

    def _apply_rbac(self, query, user: User):
        """Filter query to user's own records when role is operator."""
        if user.role == UserRole.OPERATOR:
            return query.where(Inspection.created_by == user.id)
        return query

    async def get_summary_metrics(self, db: AsyncSession, user: User) -> SummaryMetricsResponse:
        """Calculate high-level summary KPIs via SQL aggregate query."""
        fraud_sum = func.sum(case((_fraud_predicate(), 1), else_=0))
        accepted_sum = func.sum(case((_accepted_predicate(), 1), else_=0))
        quarantined_sum = func.sum(case((Inspection.policy_action == PolicyAction.QUARANTINE, 1), else_=0))
        pending_sum = func.sum(case((_pending_review_predicate(), 1), else_=0))

        query = select(
            func.count(Inspection.id),
            fraud_sum,
            accepted_sum,
            quarantined_sum,
            pending_sum,
            func.avg(Inspection.judge_confidence),
        )
        query = self._apply_rbac(query, user)
        row = (await db.execute(query)).one()

        total = int(row[0] or 0)
        if total == 0:
            return SummaryMetricsResponse()

        fraud_count = int(row[1] or 0)
        accepted_count = int(row[2] or 0)
        quarantined_count = int(row[3] or 0)
        pending_reviews = int(row[4] or 0)
        avg_conf_raw = row[5]
        avg_conf = round(float(avg_conf_raw) * 100.0, 1) if avg_conf_raw is not None else 0.0
        fraud_rate = round((fraud_count / total) * 100.0, 1)

        return SummaryMetricsResponse(
            total_inspections=total,
            fraud_detected_count=fraud_count,
            fraud_rate_pct=fraud_rate,
            pending_reviews_count=pending_reviews,
            accepted_count=accepted_count,
            quarantined_count=quarantined_count,
            avg_confidence_pct=avg_conf,
        )

    async def get_vendor_risk(self, db: AsyncSession, user: User) -> VendorRiskResponse:
        """Breakdown of inspections and fraud risk by vendor via SQL GROUP BY."""
        fraud_sum = func.sum(case((_fraud_predicate(), 1), else_=0))
        query = (
            select(
                Inspection.vendor_id,
                Vendor.name,
                func.count(Inspection.id),
                fraud_sum,
            )
            .join(Vendor, Inspection.vendor_id == Vendor.id)
            .group_by(Inspection.vendor_id, Vendor.name)
        )
        query = self._apply_rbac(query, user)
        rows = (await db.execute(query)).all()

        items: list[VendorRiskItem] = []
        for v_id, v_name, total_raw, fraud_raw in rows:
            t = int(total_raw or 0)
            f = int(fraud_raw or 0)
            rate = round((f / t) * 100.0, 1) if t > 0 else 0.0

            if rate >= 20.0 or f >= 3:
                risk_lvl = "HIGH"
            elif rate >= 5.0 or f >= 1:
                risk_lvl = "MEDIUM"
            else:
                risk_lvl = "LOW"

            items.append(
                VendorRiskItem(
                    vendor_id=v_id,
                    vendor_name=v_name,
                    total_inspections=t,
                    fraud_count=f,
                    fraud_rate_pct=rate,
                    risk_level=risk_lvl,
                )
            )

        items.sort(key=lambda x: (x.fraud_rate_pct, x.total_inspections), reverse=True)
        return VendorRiskResponse(items=items)

    async def get_location_risk(self, db: AsyncSession, user: User) -> LocationRiskResponse:
        """Breakdown of inspections and fraud by facility/location via SQL GROUP BY."""
        loc_expr = func.coalesce(Inspection.location, "Main Facility")
        fraud_sum = func.sum(case((_fraud_predicate(), 1), else_=0))
        query = select(loc_expr, func.count(Inspection.id), fraud_sum).group_by(loc_expr)
        query = self._apply_rbac(query, user)
        rows = (await db.execute(query)).all()

        items: list[LocationRiskItem] = []
        for loc, total_raw, fraud_raw in rows:
            t = int(total_raw or 0)
            f = int(fraud_raw or 0)
            rate = round((f / t) * 100.0, 1) if t > 0 else 0.0
            items.append(
                LocationRiskItem(
                    location=loc or "Main Facility",
                    total_inspections=t,
                    fraud_count=f,
                    fraud_rate_pct=rate,
                )
            )

        items.sort(key=lambda x: x.total_inspections, reverse=True)
        return LocationRiskResponse(items=items)

    async def get_trend(self, db: AsyncSession, user: User) -> MonthlyTrendResponse:
        """Daily time-series trend via SQL GROUP BY."""
        day_expr = func.date(Inspection.created_at)
        fraud_sum = func.sum(case((_fraud_predicate(), 1), else_=0))
        query = (
            select(day_expr, func.count(Inspection.id), fraud_sum)
            .group_by(day_expr)
            .order_by(day_expr.asc())
        )
        query = self._apply_rbac(query, user)
        rows = (await db.execute(query)).all()

        items: list[MonthlyTrendItem] = []
        for day_val, total_raw, fraud_raw in rows:
            if day_val is None:
                period = "Unknown"
            elif isinstance(day_val, (date, datetime)):
                period = day_val.strftime("%b %d")
            else:
                try:
                    period = date.fromisoformat(str(day_val)[:10]).strftime("%b %d")
                except ValueError:
                    period = str(day_val)

            t = int(total_raw or 0)
            f = int(fraud_raw or 0)
            rate = round((f / t) * 100.0, 1) if t > 0 else 0.0
            items.append(
                MonthlyTrendItem(
                    period=period,
                    total_inspections=t,
                    fraud_count=f,
                    fraud_rate_pct=rate,
                )
            )

        return MonthlyTrendResponse(items=items)

    async def get_operator_performance(self, db: AsyncSession) -> OperatorPerformanceResponse:
        """Admin-only view: SQL-aggregated breakdown of inspections and reviews per operator."""
        approved_sum = func.sum(case((Inspection.review_decision == ReviewDecision.APPROVED, 1), else_=0))
        overridden_sum = func.sum(case((Inspection.review_decision == ReviewDecision.OVERRIDDEN, 1), else_=0))

        query = (
            select(
                User.id,
                User.full_name,
                User.email,
                func.count(Inspection.id),
                approved_sum,
                overridden_sum,
            )
            .outerjoin(Inspection, User.id == Inspection.created_by)
            .group_by(User.id, User.full_name, User.email)
        )
        rows = (await db.execute(query)).all()

        items = [
            OperatorPerformanceItem(
                operator_id=u_id,
                operator_name=full_name or email,
                operator_email=email,
                total_inspections=int(total_cnt or 0),
                approved_count=int(approved_cnt or 0),
                overridden_count=int(overridden_cnt or 0),
            )
            for u_id, full_name, email, total_cnt, approved_cnt, overridden_cnt in rows
        ]
        items.sort(key=lambda x: x.total_inspections, reverse=True)
        return OperatorPerformanceResponse(items=items)


analytics_service = AnalyticsService()
