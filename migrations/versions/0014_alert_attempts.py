"""add attempts column to price_alerts

Revision ID: 0014_alert_attempts
Revises: 0013_alerts_push
Create Date: 2026-12-21 21:57:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "0014_alert_attempts"
down_revision: Union[str, None] = "0013_alerts_push"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column(
        "price_alerts",
        sa.Column(
            "attempts",
            sa.Integer(),
            nullable=False,
            server_default=sa.text("0"),
        ),
    )


def downgrade() -> None:
    op.drop_column("price_alerts", "attempts")
