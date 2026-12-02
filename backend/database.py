"""Small SQLite persistence layer for analysis history."""

import hashlib
import os
from datetime import datetime, timezone

from sqlalchemy import create_engine, text

DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./fake_news.db")
engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {})


def init_db() -> None:
    with engine.begin() as conn:
        conn.execute(text("""
            CREATE TABLE IF NOT EXISTS news_analysis (
                id INTEGER PRIMARY KEY AUTOINCREMENT, text_hash TEXT NOT NULL,
                text_snippet TEXT NOT NULL, language TEXT NOT NULL,
                source_url TEXT, created_at TEXT NOT NULL
            )
        """))
        conn.execute(text("""
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT, analysis_id INTEGER NOT NULL,
                label TEXT NOT NULL, confidence REAL NOT NULL, prob_fake REAL NOT NULL,
                prob_reliable REAL NOT NULL, explanation_json TEXT NOT NULL,
                model_name TEXT NOT NULL, created_at TEXT NOT NULL,
                FOREIGN KEY(analysis_id) REFERENCES news_analysis(id)
            )
        """))


def save_prediction(text_value, language, source_url, result):
    import json
    now = datetime.now(timezone.utc).isoformat()
    with engine.begin() as conn:
        analysis = conn.execute(text("INSERT INTO news_analysis (text_hash,text_snippet,language,source_url,created_at) VALUES (:hash,:snippet,:language,:url,:created_at)"), {
            "hash": hashlib.sha256(text_value.encode()).hexdigest(), "snippet": text_value[:500],
            "language": language, "url": str(source_url) if source_url else None, "created_at": now,
        })
        analysis_id = analysis.lastrowid
        conn.execute(text("INSERT INTO predictions (analysis_id,label,confidence,prob_fake,prob_reliable,explanation_json,model_name,created_at) VALUES (:analysis_id,:label,:confidence,:fake,:reliable,:explanation,:model,:created_at)"), {
            "analysis_id": analysis_id, "label": result["label"], "confidence": result["confidence"],
            "fake": result["probabilities"]["fake"], "reliable": result["probabilities"]["reliable"],
            "explanation": json.dumps(result["explanation"]), "model": result["model"]["name"], "created_at": now,
        })
    return int(analysis_id), now


def list_history(limit=20, offset=0):
    with engine.begin() as conn:
        rows = conn.execute(text("SELECT a.id, a.text_snippet, a.language, p.label, p.confidence, a.created_at FROM news_analysis a JOIN predictions p ON p.analysis_id=a.id ORDER BY a.id DESC LIMIT :limit OFFSET :offset"), {"limit": limit, "offset": offset}).mappings().all()
    return [dict(row) for row in rows]


def get_history_item(analysis_id: int):
    with engine.begin() as conn:
        row = conn.execute(text("SELECT a.id, a.text_snippet, a.language, a.source_url, a.created_at, p.label, p.confidence, p.prob_fake, p.prob_reliable, p.explanation_json, p.model_name FROM news_analysis a JOIN predictions p ON p.analysis_id=a.id WHERE a.id=:analysis_id"), {"analysis_id": analysis_id}).mappings().first()
    if row is None:
        return None
    item = dict(row)
    import json
    item["explanation"] = json.loads(item.pop("explanation_json"))
    return item


def get_analytics():
    """Return aggregate counts from persisted analyses for dashboard use."""
    with engine.begin() as conn:
        total = conn.execute(text("SELECT COUNT(*) FROM predictions")).scalar_one()
        grouped = conn.execute(
            text("SELECT label, COUNT(*) AS count FROM predictions GROUP BY label")
        ).mappings().all()
    distribution = {row["label"]: int(row["count"]) for row in grouped}
    return {"total_articles": int(total), "label_distribution": distribution}

