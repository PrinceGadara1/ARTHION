"""create price_predictions table

Revision ID: 0004_price_predictions
Revises: 0003_daily_sentiment
Create Date: 2026-12-07 14:46:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "0004_price_predictions"
down_revision: Union[str, None] = "0003_daily_sentiment"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "price_predictions",
        sa.Column("symbol", sa.Text(), nullable=False),
        sa.Column("trade_date", sa.Date(), nullable=False),
        sa.Column("model_name", sa.Text(), nullable=False),
        sa.Column("horizon_days", sa.Integer(), nullable=False),
        sa.Column("prob_up", sa.Numeric(), nullable=True),
        sa.Column("pred_return", sa.Numeric(), nullable=True),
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
            "model_name",
            "horizon_days",
            name="pk_price_predictions",
        ),
    )


def downgrade() -> None:
    op.drop_table("price_predictions")
