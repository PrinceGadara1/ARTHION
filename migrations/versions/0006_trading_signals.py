"""create trading_signals table

Revision ID: 0006_trading_signals
Revises: 0005_fii_dii_flows
Create Date: 2026-12-09 14:40:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql


# revision identifiers, used by Alembic.
revision: str = "0006_trading_signals"
down_revision: Union[str, None] = "0005_fii_dii_flows"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "trading_signals",
        sa.Column("symbol", sa.Text(), nullable=False),
        sa.Column("trade_date", sa.Date(), nullable=False),
        sa.Column("horizon_days", sa.Integer(), nullable=False),
        sa.Column("signal", sa.Text(), nullable=False),
        sa.Column("confidence", sa.Numeric(), nullable=True),
        sa.Column("p_sell", sa.Numeric(), nullable=True),
        sa.Column("p_hold", sa.Numeric(), nullable=True),
        sa.Column("p_buy", sa.Numeric(), nullable=True),
        sa.Column("risk_score", sa.Numeric(), nullable=True),
        sa.Column("risk_rating", sa.Text(), nullable=False),
        sa.Column("drivers", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("explanation", sa.Text(), nullable=True),
        sa.Column("model_version", sa.Text(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint(
            "symbol",
            "trade_date",
            "horizon_days",
            name="pk_trading_signals",
        ),
        sa.CheckConstraint(
            "signal IN ('BUY', 'HOLD', 'SELL')",
            name="ck_trading_signals_signal",
        ),
        sa.CheckConstraint(
            "risk_rating IN ('Low', 'Medium', 'High', 'Unknown')",
            name="ck_trading_signals_risk_rating",
        ),
    )


def downgrade() -> None:
    op.drop_table("trading_signals")
