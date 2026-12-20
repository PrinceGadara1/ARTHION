"""add revenue_growth to fundamentals

Revision ID: 0011_fundamentals_revenue_growth
Revises: 0010_users
Create Date: 2026-12-20 11:41:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "0011_fundamentals_revenue_growth"
down_revision: Union[str, None] = "0010_users"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column(
        "fundamentals",
        sa.Column("revenue_growth", sa.Numeric(), nullable=True),
    )


def downgrade() -> None:
    op.drop_column("fundamentals", "revenue_growth")
