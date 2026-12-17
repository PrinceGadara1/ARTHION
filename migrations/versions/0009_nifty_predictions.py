"""create nifty_predictions table

Revision ID: 0009_nifty_predictions
Revises: 0008_macro_daily
Create Date: 2026-12-17 15:30:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql


# revision identifiers, used by Alembic.
revision: str = "0009_nifty_predictions"
down_revision: Union[str, None] = "0008_macro_daily"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "nifty_predictions",
        sa.Column("trade_date", sa.Date(), nullable=False),
        sa.Column("prob_up", sa.Numeric(), nullable=False),
        sa.Column("prob_std", sa.Numeric(), nullable=False),
        sa.Column("direction", sa.Text(), nullable=False),
        sa.Column("confidence", sa.Numeric(), nullable=False),
        sa.Column("drivers", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("narrative", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("model_version", sa.Text(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("trade_date", name="pk_nifty_predictions"),
        sa.CheckConstraint(
            "direction IN ('UP', 'DOWN')",
            name="ck_nifty_predictions_direction",
        ),
    )


def downgrade() -> None:
    op.drop_table("nifty_predictions")
