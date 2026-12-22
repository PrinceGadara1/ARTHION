"""add watchlist_items table

Revision ID: 0012_watchlist
Revises: 0011_fundamentals_revenue_growth
Create Date: 2026-12-21 21:38:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "0012_watchlist"
down_revision: Union[str, None] = "0011_fundamentals_revenue_growth"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "watchlist_items",
        sa.Column(
            "user_id",
            sa.BigInteger(),
            sa.ForeignKey("users.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("symbol", sa.Text(), nullable=False),
        sa.Column(
            "added_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.PrimaryKeyConstraint("user_id", "symbol", name="pk_watchlist_items"),
    )


def downgrade() -> None:
    op.drop_table("watchlist_items")
