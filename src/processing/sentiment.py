"""
SentinelFlow — Sentiment Analyzer.

Wraps VADER (lightweight) and FinBERT (accurate) models for
financial sentiment classification. CPU-bound inference is
offloaded to ProcessPoolExecutor to avoid blocking the event loop.
"""

from __future__ import annotations

import asyncio
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from enum import Enum
from typing import Any

import structlog

from src.config import get_settings

logger = structlog.get_logger(__name__)


class SentimentLabel(str, Enum):
    BULLISH = "bullish"
    BEARISH = "bearish"
    NEUTRAL = "neutral"


@dataclass
class SentimentResult:
    """Result of sentiment analysis on a single text."""

    label: SentimentLabel
    score: float         # Compound score [-1.0, 1.0] (neg=bearish, pos=bullish)
    confidence: float    # Model confidence [0.0, 1.0]
    model: str           # Model used for analysis
    probabilities: dict[str, float]  # Per-class probabilities


# ── VADER Analysis (runs in-process, fast enough) ──

def _analyze_vader(text: str) -> SentimentResult:
    """
    Analyze sentiment using VADER (Valence Aware Dictionary).

    VADER is lexicon-based and fast — suitable for high-throughput
    scenarios where model accuracy can be traded for speed.
    """
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

    analyzer = SentimentIntensityAnalyzer()
    scores = analyzer.polarity_scores(text)

    compound = scores["compound"]

    # Classify
    if compound >= 0.05:
        label = SentimentLabel.BULLISH
    elif compound <= -0.05:
        label = SentimentLabel.BEARISH
    else:
        label = SentimentLabel.NEUTRAL

    confidence = abs(compound)

    return SentimentResult(
        label=label,
        score=compound,
        confidence=min(confidence, 1.0),
        model="vader",
        probabilities={
            "bullish": scores["pos"],
            "neutral": scores["neu"],
            "bearish": scores["neg"],
        },
    )


def _analyze_finbert(text: str, model_name: str = "ProsusAI/finbert") -> SentimentResult:
    """
    Analyze sentiment using FinBERT (BERT fine-tuned on financial text).

    This is CPU/GPU intensive and should be offloaded from the event loop.
    """
    try:
        from transformers import pipeline as hf_pipeline

        classifier = hf_pipeline(
            "sentiment-analysis",
            model=model_name,
            tokenizer=model_name,
            return_all_scores=True,
            truncation=True,
            max_length=512,
        )

        results = classifier(text)[0]

        # FinBERT labels: positive, negative, neutral
        label_map = {
            "positive": SentimentLabel.BULLISH,
            "negative": SentimentLabel.BEARISH,
            "neutral": SentimentLabel.NEUTRAL,
        }

        prob_map = {r["label"]: r["score"] for r in results}
        best = max(results, key=lambda x: x["score"])

        label = label_map.get(best["label"], SentimentLabel.NEUTRAL)
        score = prob_map.get("positive", 0) - prob_map.get("negative", 0)

        return SentimentResult(
            label=label,
            score=round(score, 4),
            confidence=round(best["score"], 4),
            model="finbert",
            probabilities={
                "bullish": round(prob_map.get("positive", 0), 4),
                "neutral": round(prob_map.get("neutral", 0), 4),
                "bearish": round(prob_map.get("negative", 0), 4),
            },
        )

    except ImportError:
        logger.warning("finbert.import_error", msg="transformers/torch not installed, falling back to VADER")
        return _analyze_vader(text)


class SentimentAnalyzer:
    """
    Financial sentiment analysis engine.

    Supports VADER (fast, lightweight) and FinBERT (accurate, heavy).
    CPU-bound model inference is offloaded to a ProcessPoolExecutor
    to keep the asyncio event loop responsive.
    """

    def __init__(self, model: str | None = None) -> None:
        settings = get_settings()
        self._model = model or settings.sentiment_model
        self._executor = ProcessPoolExecutor(max_workers=4)
        self._analysis_count: int = 0

        logger.info("sentiment.init", model=self._model)

    async def analyze(self, text: str) -> SentimentResult:
        """
        Analyze sentiment of a single text asynchronously.

        CPU-bound inference is offloaded to ProcessPoolExecutor
        via loop.run_in_executor() to avoid blocking the event loop.
        This is the KEY optimization that enables async throughput.

        Args:
            text: Preprocessed financial text.

        Returns:
            SentimentResult with label, score, and confidence.
        """
        loop = asyncio.get_running_loop()

        if self._model == "finbert":
            result = await loop.run_in_executor(
                self._executor,
                _analyze_finbert,
                text,
            )
        else:
            # VADER runs fast in asyncio default ThreadPoolExecutor (zero spawn overhead)
            result = await loop.run_in_executor(
                None,
                _analyze_vader,
                text,
            )

        self._analysis_count += 1
        return result

    def analyze_sync(self, text: str) -> SentimentResult:
        """
        Synchronous sentiment analysis (for benchmarking sync pipeline).

        Args:
            text: Preprocessed financial text.

        Returns:
            SentimentResult.
        """
        if self._model == "finbert":
            return _analyze_finbert(text)
        return _analyze_vader(text)

    @property
    def model_name(self) -> str:
        return self._model

    @property
    def analysis_count(self) -> int:
        return self._analysis_count

    def shutdown(self) -> None:
        """Shutdown the process pool executor."""
        self._executor.shutdown(wait=False)
