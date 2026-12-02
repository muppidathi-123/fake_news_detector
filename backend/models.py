"""Canonical SQLAlchemy table metadata for persisted news analyses."""

from sqlalchemy import Column, Float, ForeignKey, Integer, MetaData, String, Table, Text


metadata = MetaData()

news_analysis = Table(
    "news_analysis",
    metadata,
    Column("id", Integer, primary_key=True),
    Column("text_hash", String(64), nullable=False, index=True),
    Column("text_snippet", Text, nullable=False),
    Column("language", String(10), nullable=False),
    Column("source_url", Text, nullable=True),
    Column("created_at", String(40), nullable=False),
)

predictions = Table(
    "predictions",
    metadata,
    Column("id", Integer, primary_key=True),
    Column("analysis_id", Integer, ForeignKey("news_analysis.id"), nullable=False, index=True),
    Column("label", String(32), nullable=False),
    Column("confidence", Float, nullable=False),
    Column("prob_fake", Float, nullable=False),
    Column("prob_reliable", Float, nullable=False),
    Column("explanation_json", Text, nullable=False),
    Column("model_name", String(100), nullable=False),
    Column("created_at", String(40), nullable=False),
)


class Base:
    """Compatibility namespace exposing the metadata used by Alembic."""

    metadata = metadata
