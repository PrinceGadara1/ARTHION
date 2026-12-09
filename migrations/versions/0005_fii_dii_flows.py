"""create fii_dii_flows table

Revision ID: 0005_fii_dii_flows
Revises: 0004_price_predictions
Create Date: 2026-12-09 09:50:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "0005_fii_dii_flows"
down_revision: Union[str, None] = "0004_price_predictions"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # Units: Rs crore, cash market.
    op.create_table(
        "fii_dii_flows",
        sa.Column("trade_date", sa.Date(), nullable=False),
        sa.Column("fii_buy", sa.Numeric(), nullable=True),
        sa.Column("fii_sell", sa.Numeric(), nullable=True),
        sa.Column("fii_net", sa.Numeric(), nullable=True),
        sa.Column("dii_buy", sa.Numeric(), nullable=True),
        sa.Column("dii_sell", sa.Numeric(), nullable=True),
        sa.Column("dii_net", sa.Numeric(), nullable=True),
        sa.Column("source", sa.Text(), nullable=True),
        sa.Column(
            "loaded_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("trade_date", name="pk_fii_dii_flows"),
    )


def downgrade() -> None:
    op.drop_table("fii_dii_flows")
