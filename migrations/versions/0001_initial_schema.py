"""Create the initial news analysis schema."""

from alembic import op
import sqlalchemy as sa

revision = "0001_initial_schema"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "news_analysis",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("text_hash", sa.String(length=64), nullable=False),
        sa.Column("text_snippet", sa.Text(), nullable=False),
        sa.Column("language", sa.String(length=10), nullable=False),
        sa.Column("source_url", sa.Text(), nullable=True),
        sa.Column("created_at", sa.String(length=40), nullable=False),
    )
    op.create_index("ix_news_analysis_text_hash", "news_analysis", ["text_hash"])
    op.create_table(
        "predictions",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("analysis_id", sa.Integer(), nullable=False),
        sa.Column("label", sa.String(length=32), nullable=False),
        sa.Column("confidence", sa.Float(), nullable=False),
        sa.Column("prob_fake", sa.Float(), nullable=False),
        sa.Column("prob_reliable", sa.Float(), nullable=False),
        sa.Column("explanation_json", sa.Text(), nullable=False),
        sa.Column("model_name", sa.String(length=100), nullable=False),
        sa.Column("created_at", sa.String(length=40), nullable=False),
        sa.ForeignKeyConstraint(["analysis_id"], ["news_analysis.id"]),
    )
    op.create_index("ix_predictions_analysis_id", "predictions", ["analysis_id"])


def downgrade() -> None:
    op.drop_index("ix_predictions_analysis_id", table_name="predictions")
    op.drop_table("predictions")
    op.drop_index("ix_news_analysis_text_hash", table_name="news_analysis")
    op.drop_table("news_analysis")
