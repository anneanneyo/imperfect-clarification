"""Create experiments and their evaluation metrics."""

import sqlalchemy as sa
from alembic import op

revision = "0001_experiments"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "experiments",
        sa.Column("id", sa.String(80), primary_key=True),
        sa.Column("title", sa.String(200), nullable=False),
        sa.Column("dataset_id", sa.String(80), nullable=False),
        sa.Column("dataset_version", sa.String(80), nullable=False),
        sa.Column("communities", sa.JSON(), nullable=False),
        sa.Column("origin", sa.String(16), nullable=False),
        sa.Column("status", sa.String(16), nullable=False),
        sa.Column("training_threads", sa.Integer(), nullable=False),
        sa.Column("evaluation_scope", sa.String(80), nullable=False),
        sa.Column("document_feature_groups", sa.JSON(), nullable=False),
        sa.Column("source", sa.String(240), nullable=False),
        sa.Column("report", sa.String(240), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.create_table(
        "metrics",
        sa.Column(
            "experiment_id",
            sa.String(80),
            sa.ForeignKey("experiments.id", ondelete="CASCADE"),
            primary_key=True,
        ),
        sa.Column("model", sa.String(80), primary_key=True),
        sa.Column("scope", sa.String(80), primary_key=True),
        sa.Column("metric", sa.String(32), primary_key=True),
        sa.Column("value", sa.Float(), nullable=False),
        sa.Column("threads", sa.Integer(), nullable=False),
    )


def downgrade() -> None:
    op.drop_table("metrics")
    op.drop_table("experiments")
