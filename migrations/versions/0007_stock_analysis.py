"""create stock_analysis table

Revision ID: 0007_stock_analysis
Revises: 0006_trading_signals
Create Date: 2026-12-17 15:00:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql


# revision identifiers, used by Alembic.
revision: str = "0007_stock_analysis"
down_revision: Union[str, None] = "0006_trading_signals"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "stock_analysis",
        sa.Column("symbol", sa.Text(), nullable=False),
        sa.Column("trade_date", sa.Date(), nullable=False),
        sa.Column("prompt_version", sa.Text(), nullable=False),
        sa.Column("model", sa.Text(), nullable=True),
        sa.Column("status", sa.Text(), nullable=False),
        sa.Column("stance", sa.Text(), nullable=True),
        sa.Column("confidence_pct", sa.Numeric(), nullable=True),
        sa.Column("macro_context", sa.Text(), nullable=True),
        sa.Column("company_developments", sa.Text(), nullable=True),
        sa.Column("risk_adjusted_view", sa.Text(), nullable=True),
        sa.Column("key_risks", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("cited_articles", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("disclaimer", sa.Text(), nullable=True),
        sa.Column("input_hash", sa.Text(), nullable=True),
        sa.Column("tokens_in", sa.Integer(), nullable=True),
        sa.Column("tokens_out", sa.Integer(), nullable=True),
        sa.Column("errors", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint(
            "symbol",
            "trade_date",
            "prompt_version",
            name="pk_stock_analysis",
        ),
        sa.CheckConstraint(
            "status IN ('ok', 'failed', 'skipped')",
            name="ck_stock_analysis_status",
        ),
    )


def downgrade() -> None:
    op.drop_table("stock_analysis")
