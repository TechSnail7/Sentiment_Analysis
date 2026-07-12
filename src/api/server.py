"""
SentinelFlow — FastAPI Server.

REST API and WebSocket endpoint for real-time sentiment signals,
article retrieval, and benchmark results.
"""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.signals.store import SignalStore

app = FastAPI(
    title="SentinelFlow",
    description="Asynchronous Financial Sentiment Ingestion Pipeline — Real-time market sentiment signals",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_start_time = time.time()
_store = SignalStore()

# ── WebSocket connections ──
_ws_connections: list[WebSocket] = []


# ── Response Models ──
class HealthResponse(BaseModel):
    status: str
    version: str
    uptime_seconds: float


class SignalResponse(BaseModel):
    timestamp: str
    window_minutes: int
    article_count: int
    sentiment_index: float
    bullish_ratio: float
    bearish_ratio: float
    neutral_ratio: float
    momentum: float
    volatility: float
    avg_confidence: float
    top_tickers: list[str] = Field(default_factory=list)


class ArticleResponse(BaseModel):
    article_id: str
    title: str
    source: str
    published_at: str
    label: str | None = None
    score: float | None = None
    confidence: float | None = None


# ── Endpoints ──
@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check() -> HealthResponse:
    """System health check."""
    return HealthResponse(
        status="healthy",
        version="1.0.0",
        uptime_seconds=round(time.time() - _start_time, 2),
    )


@app.get("/api/v1/signals/latest", tags=["Signals"])
async def get_latest_signals(
    window: int = Query(default=1, description="Time window in minutes"),
) -> dict[str, Any]:
    """Get the latest aggregated sentiment signals."""
    signals = await _store.get_signal_history(window_minutes=window, limit=1)
    if signals:
        return signals[0]
    return {
        "message": "No signals available yet",
        "window_minutes": window,
    }


@app.get("/api/v1/signals/history", tags=["Signals"])
async def get_signal_history(
    window: int = Query(default=1, description="Time window in minutes"),
    limit: int = Query(default=50, ge=1, le=500),
) -> list[dict[str, Any]]:
    """Get historical sentiment signals for charting."""
    return await _store.get_signal_history(window_minutes=window, limit=limit)


@app.get("/api/v1/articles", tags=["Articles"])
async def get_recent_articles(
    limit: int = Query(default=20, ge=1, le=100),
) -> list[dict[str, Any]]:
    """Get recently processed articles with sentiment."""
    return await _store.get_recent_articles(limit=limit)


@app.get("/api/v1/stats", tags=["Analytics"])
async def get_stats() -> dict[str, Any]:
    """Get pipeline statistics."""
    distribution = await _store.get_sentiment_distribution()
    article_count = await _store.get_article_count()

    return {
        "uptime_seconds": round(time.time() - _start_time, 2),
        "total_articles": article_count,
        "sentiment_distribution": distribution,
        "status": "operational",
    }


@app.get("/api/v1/benchmark", tags=["Benchmark"])
async def get_benchmark_info() -> dict[str, Any]:
    """Get benchmark configuration and last results."""
    from pathlib import Path

    results_dir = Path("benchmark_results")
    if not results_dir.exists():
        return {"message": "No benchmark results. Run: python -m src.cli bench"}

    files = sorted(results_dir.glob("*.json"), reverse=True)
    if not files:
        return {"message": "No benchmark results found"}

    with open(files[0]) as f:
        latest = json.load(f)

    return {
        "latest_benchmark": latest,
        "results_count": len(files),
    }


@app.websocket("/ws/signals")
async def websocket_signals(ws: WebSocket) -> None:
    """WebSocket endpoint for live sentiment signal streaming."""
    await ws.accept()
    _ws_connections.append(ws)

    try:
        while True:
            # Send latest signals every 5 seconds
            signals = await _store.get_signal_history(window_minutes=1, limit=1)
            if signals:
                await ws.send_json(signals[0])

            await asyncio.sleep(5)

    except WebSocketDisconnect:
        _ws_connections.remove(ws)
    except Exception:
        if ws in _ws_connections:
            _ws_connections.remove(ws)


async def broadcast_signal(signal_data: dict[str, Any]) -> None:
    """Broadcast a signal update to all connected WebSocket clients."""
    disconnected = []
    for ws in _ws_connections:
        try:
            await ws.send_json(signal_data)
        except Exception:
            disconnected.append(ws)

    for ws in disconnected:
        _ws_connections.remove(ws)
