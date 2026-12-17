"""create macro_daily table

Revision ID: 0008_macro_daily
Revises: 0007_stock_analysis
Create Date: 2026-12-17 15:20:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "0008_macro_daily"
down_revision: Union[str, None] = "0007_stock_analysis"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "macro_daily",
        sa.Column("series", sa.Text(), nullable=False),
        sa.Column("trade_date", sa.Date(), nullable=False),
        sa.Column("close", sa.Numeric(), nullable=False),
        sa.Column(
            "loaded_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("series", "trade_date", name="pk_macro_daily"),
    )


def downgrade() -> None:
    op.drop_table("macro_daily")
