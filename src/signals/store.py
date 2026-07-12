"""
SentinelFlow — Signal Store.

Async SQLite persistence layer for articles, sentiment results,
and aggregated signals using aiosqlite.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import aiosqlite
import structlog

from src.config import get_settings
from src.processing.worker import ProcessedArticle
from src.signals.aggregator import AggregatedSignal

logger = structlog.get_logger(__name__)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS articles (
    article_id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    body TEXT DEFAULT '',
    source TEXT NOT NULL,
    source_url TEXT DEFAULT '',
    published_at TEXT NOT NULL,
    category TEXT DEFAULT 'general',
    tickers TEXT DEFAULT '[]',
    metadata TEXT DEFAULT '{}',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS sentiment_results (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    article_id TEXT NOT NULL REFERENCES articles(article_id),
    label TEXT NOT NULL,
    score REAL NOT NULL,
    confidence REAL NOT NULL,
    model TEXT NOT NULL,
    probabilities TEXT DEFAULT '{}',
    processing_time_ms REAL DEFAULT 0.0,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS aggregated_signals (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    window_minutes INTEGER NOT NULL,
    article_count INTEGER NOT NULL,
    sentiment_index REAL NOT NULL,
    bullish_ratio REAL NOT NULL,
    bearish_ratio REAL NOT NULL,
    neutral_ratio REAL NOT NULL,
    momentum REAL NOT NULL,
    volatility REAL NOT NULL,
    avg_confidence REAL NOT NULL,
    top_tickers TEXT DEFAULT '[]',
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_articles_published ON articles(published_at);
CREATE INDEX IF NOT EXISTS idx_articles_source ON articles(source);
CREATE INDEX IF NOT EXISTS idx_sentiment_article ON sentiment_results(article_id);
CREATE INDEX IF NOT EXISTS idx_sentiment_label ON sentiment_results(label);
CREATE INDEX IF NOT EXISTS idx_signals_timestamp ON aggregated_signals(timestamp);
CREATE INDEX IF NOT EXISTS idx_signals_window ON aggregated_signals(window_minutes);
"""


class SignalStore:
    """
    Async SQLite persistence for the sentiment pipeline.

    Stores articles, sentiment results, and aggregated signals
    with indexed time-series queries for the dashboard.
    """

    def __init__(self, db_path: str | Path | None = None) -> None:
        settings = get_settings()
        self._db_path = str(db_path or settings.db_path)
        self._initialized = False

    async def initialize(self) -> None:
        """Create tables and indexes if they don't exist."""
        Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)

        async with aiosqlite.connect(self._db_path) as db:
            await db.executescript(_SCHEMA)
            await db.commit()

        self._initialized = True
        logger.info("store.initialized", db_path=self._db_path)

    async def save_processed_article(self, processed: ProcessedArticle) -> None:
        """Save a processed article and its sentiment result."""
        if not self._initialized:
            await self.initialize()

        now = datetime.now(timezone.utc).isoformat()
        article = processed.article

        async with aiosqlite.connect(self._db_path) as db:
            # Upsert article
            await db.execute(
                """INSERT OR IGNORE INTO articles
                   (article_id, title, body, source, source_url,
                    published_at, category, tickers, metadata, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    article.article_id,
                    article.title,
                    article.body,
                    article.source,
                    article.source_url,
                    article.published_at,
                    article.category,
                    json.dumps(processed.tickers),
                    json.dumps(article.metadata),
                    now,
                ),
            )

            # Save sentiment result
            sentiment = processed.sentiment
            await db.execute(
                """INSERT INTO sentiment_results
                   (article_id, label, score, confidence, model,
                    probabilities, processing_time_ms, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    article.article_id,
                    sentiment.label.value,
                    sentiment.score,
                    sentiment.confidence,
                    sentiment.model,
                    json.dumps(sentiment.probabilities),
                    processed.processing_time_ms,
                    now,
                ),
            )

            await db.commit()

    async def save_signal(self, signal: AggregatedSignal) -> None:
        """Save an aggregated signal."""
        if not self._initialized:
            await self.initialize()

        now = datetime.now(timezone.utc).isoformat()

        async with aiosqlite.connect(self._db_path) as db:
            await db.execute(
                """INSERT INTO aggregated_signals
                   (timestamp, window_minutes, article_count,
                    sentiment_index, bullish_ratio, bearish_ratio,
                    neutral_ratio, momentum, volatility,
                    avg_confidence, top_tickers, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    signal.timestamp,
                    signal.window_minutes,
                    signal.article_count,
                    signal.sentiment_index,
                    signal.bullish_ratio,
                    signal.bearish_ratio,
                    signal.neutral_ratio,
                    signal.momentum,
                    signal.volatility,
                    signal.avg_confidence,
                    json.dumps(signal.top_tickers),
                    now,
                ),
            )
            await db.commit()

    async def get_recent_articles(self, limit: int = 50) -> list[dict[str, Any]]:
        """Retrieve recent articles with their sentiment."""
        if not self._initialized:
            await self.initialize()

        async with aiosqlite.connect(self._db_path) as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute(
                """SELECT a.*, sr.label, sr.score, sr.confidence, sr.model
                   FROM articles a
                   LEFT JOIN sentiment_results sr ON a.article_id = sr.article_id
                   ORDER BY a.published_at DESC
                   LIMIT ?""",
                (limit,),
            )
            rows = await cursor.fetchall()
            return [dict(row) for row in rows]

    async def get_signal_history(
        self,
        window_minutes: int = 1,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        """Retrieve historical aggregated signals."""
        if not self._initialized:
            await self.initialize()

        async with aiosqlite.connect(self._db_path) as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute(
                """SELECT * FROM aggregated_signals
                   WHERE window_minutes = ?
                   ORDER BY timestamp DESC
                   LIMIT ?""",
                (window_minutes, limit),
            )
            rows = await cursor.fetchall()
            return [dict(row) for row in rows]

    async def get_sentiment_distribution(self) -> dict[str, int]:
        """Get overall sentiment label distribution."""
        if not self._initialized:
            await self.initialize()

        async with aiosqlite.connect(self._db_path) as db:
            cursor = await db.execute(
                "SELECT label, COUNT(*) as cnt FROM sentiment_results GROUP BY label"
            )
            rows = await cursor.fetchall()
            return {row[0]: row[1] for row in rows}

    async def get_article_count(self) -> int:
        """Get total number of stored articles."""
        if not self._initialized:
            await self.initialize()

        async with aiosqlite.connect(self._db_path) as db:
            cursor = await db.execute("SELECT COUNT(*) FROM articles")
            row = await cursor.fetchone()
            return row[0] if row else 0
