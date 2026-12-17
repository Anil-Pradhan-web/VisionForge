"""sync missing schema columns and enum values

Revision ID: 002_sync_schema_and_enums
Revises: 001_initial_tables
Create Date: 2026-12-17 00:00:00.000000

"""
from __future__ import annotations

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "002_sync_schema_and_enums"
down_revision: Union[str, None] = "001_initial_tables"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def _column_names(bind: sa.engine.Connection, table_name: str) -> set[str]:
    inspector = sa.inspect(bind)
    return {col["name"] for col in inspector.get_columns(table_name)}


def _index_names(bind: sa.engine.Connection, table_name: str) -> set[str]:
    inspector = sa.inspect(bind)
    return {idx["name"] for idx in inspector.get_indexes(table_name) if idx.get("name")}


def upgrade() -> None:
    bind = op.get_bind()
    is_pg = bind.dialect.name == "postgresql"

    if is_pg:
        inspection_status_enum = postgresql.ENUM(
            "pending",
            "processing",
            "completed",
            "failed",
            name="inspection_status",
        )
        inspection_status_enum.create(bind, checkfirst=True)

    vendor_cols = _column_names(bind, "vendors")
    if "is_active" not in vendor_cols:
        with op.batch_alter_table("vendors") as batch_op:
            batch_op.add_column(
                sa.Column("is_active", sa.Boolean(), nullable=False, server_default=sa.true())
            )

    insp_cols = _column_names(bind, "inspections")
    insp_indexes = _index_names(bind, "inspections")

    with op.batch_alter_table("inspections") as batch_op:
        if "status" not in insp_cols:
            batch_op.add_column(
                sa.Column(
                    "status",
                    sa.Enum(
                        "pending",
                        "processing",
                        "completed",
                        "failed",
                        name="inspection_status",
                    ),
                    nullable=False,
                    server_default="pending",
                )
            )
        if "error_message" not in insp_cols:
            batch_op.add_column(
                sa.Column("error_message", sa.String(2000), nullable=True)
            )
        if "ix_inspections_status" not in insp_indexes:
            batch_op.create_index("ix_inspections_status", ["status"], unique=False)

    if not is_pg:
        for table_name, col_name in (
            ("users", "role"),
            ("inspections", "status"),
            ("inspections", "verdict"),
            ("inspections", "policy_action"),
            ("inspections", "review_decision"),
            ("evidence", "agent_type"),
        ):
            cols = _column_names(bind, table_name)
            if col_name in cols:
                bind.execute(
                    sa.text(
                        f"UPDATE {table_name} SET {col_name} = LOWER({col_name}) "
                        f"WHERE {col_name} IS NOT NULL AND {col_name} != LOWER({col_name})"
                    )
                )


def downgrade() -> None:
    bind = op.get_bind()
    insp_cols = _column_names(bind, "inspections")
    insp_indexes = _index_names(bind, "inspections")

    with op.batch_alter_table("inspections") as batch_op:
        if "ix_inspections_status" in insp_indexes:
            batch_op.drop_index("ix_inspections_status")
        if "error_message" in insp_cols:
            batch_op.drop_column("error_message")
        if "status" in insp_cols:
            batch_op.drop_column("status")

    vendor_cols = _column_names(bind, "vendors")
    if "is_active" in vendor_cols:
        with op.batch_alter_table("vendors") as batch_op:
            batch_op.drop_column("is_active")

    if bind.dialect.name == "postgresql":
        op.execute("DROP TYPE IF EXISTS inspection_status")
