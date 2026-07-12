"""
SentinelFlow — WebSocket News Source.

Live streaming source with auto-reconnect and simulated mode
for local development without external dependencies.
"""

from __future__ import annotations

import asyncio
import json
import random
from datetime import datetime, timezone

import structlog

from src.config import get_settings
from src.ingestion.base import BaseSource, RawArticle

logger = structlog.get_logger(__name__)

# ── Simulated Headlines (for demo mode) ──
_SIMULATED_HEADLINES = [
    ("Federal Reserve signals potential rate cut in Q3 amid cooling inflation data", "macro"),
    ("S&P 500 hits all-time high as tech earnings exceed expectations", "equities"),
    ("Oil prices surge 3% on OPEC+ production cut extension", "commodities"),
    ("US jobs report shows stronger-than-expected hiring in manufacturing sector", "macro"),
    ("Bitcoin breaks through $100K resistance level on institutional inflows", "crypto"),
    ("European Central Bank holds rates steady, signals dovish pivot ahead", "macro"),
    ("Apple reports record services revenue, iPhone sales beat estimates by 8%", "earnings"),
    ("Treasury yields fall to 6-month low as recession fears ease", "bonds"),
    ("China manufacturing PMI contracts for third consecutive month", "macro"),
    ("Goldman Sachs upgrades semiconductor sector on AI demand surge", "equities"),
    ("US consumer confidence index rises to 18-month high", "macro"),
    ("Nvidia announces $25B stock buyback amid AI chip dominance", "earnings"),
    ("Dollar weakens against major currencies after dovish Fed minutes", "forex"),
    ("UK GDP growth surprises to upside at 0.6% quarterly", "macro"),
    ("Crude oil inventories drop sharply, supporting price rally", "commodities"),
    ("Major bank stress tests reveal stronger capital buffers than expected", "banking"),
    ("Retail sales disappoint, raising concerns about consumer spending slowdown", "macro"),
    ("Japanese yen strengthens on Bank of Japan hawkish commentary", "forex"),
    ("Merger activity surges in healthcare sector with $50B deal announced", "m&a"),
    ("Housing starts decline 5% as mortgage rates remain elevated", "real_estate"),
    ("Inflation expectations drop to 2.1%, closest to Fed target in 3 years", "macro"),
    ("Tech IPO market heats up with three major listings scheduled this week", "equities"),
    ("Copper prices rise on strong Chinese infrastructure spending data", "commodities"),
    ("US trade deficit narrows as exports reach quarterly record", "macro"),
    ("European banks rally on improved net interest margin outlook", "banking"),
    ("Natural gas prices spike 12% on cold weather forecasts", "commodities"),
    ("Private equity fundraising hits decade high in H1 2025", "alternative"),
    ("Auto sector faces headwinds as EV demand growth slows in Europe", "equities"),
    ("Agricultural commodities mixed as harvest season outlook improves", "commodities"),
    ("Central banks globally increase gold reserves for 8th straight quarter", "commodities"),
]


class WebSocketSource(BaseSource):
    """
    WebSocket streaming news source.

    Connects to a live WebSocket feed for real-time news ingestion.
    Falls back to simulated mode for development and benchmarking.
    """

    def __init__(self, url: str | None = None, simulated: bool = True) -> None:
        super().__init__(name="websocket")
        settings = get_settings()
        self._url = url or settings.websocket_url
        self._simulated = simulated
        self._reconnect_delay: float = 1.0
        self._max_reconnect: float = 30.0
        self._sim_index: int = 0

    async def fetch(self) -> list[RawArticle]:
        """
        Fetch articles from WebSocket or simulated feed.

        In simulated mode, returns a batch of realistic financial headlines.
        """
        if self._simulated:
            return self._generate_simulated_batch()

        return await self._fetch_websocket()

    async def _fetch_websocket(self) -> list[RawArticle]:
        """Connect to live WebSocket and collect messages."""
        articles: list[RawArticle] = []

        try:
            import websockets

            async with websockets.connect(
                self._url,
                ping_interval=20,
                ping_timeout=10,
                close_timeout=5,
            ) as ws:
                self._reconnect_delay = 1.0  # Reset on success

                # Collect messages for a brief window
                try:
                    async with asyncio.timeout(5.0):
                        async for message in ws:
                            article = self._parse_message(message)
                            if article:
                                articles.append(article)
                except asyncio.TimeoutError:
                    pass

        except ImportError:
            logger.warning("websocket.missing_lib", msg="websockets not installed, using simulated mode")
            return self._generate_simulated_batch()
        except Exception as e:
            logger.warning(
                "websocket.connection_error",
                url=self._url,
                error=str(e),
                reconnect_delay=self._reconnect_delay,
            )
            self._reconnect_delay = min(
                self._reconnect_delay * 2, self._max_reconnect
            )

        return articles

    def _parse_message(self, raw: str) -> RawArticle | None:
        """Parse a WebSocket message into a RawArticle."""
        try:
            data = json.loads(raw)
            title = data.get("title", "").strip()
            if not title:
                return None

            return RawArticle(
                article_id=RawArticle.generate_id(title, "websocket"),
                title=title,
                body=data.get("body", ""),
                source="websocket:live",
                source_url=data.get("url", ""),
                published_at=data.get(
                    "published_at",
                    datetime.now(timezone.utc).isoformat(),
                ),
                category=data.get("category", "general"),
                metadata=data.get("metadata", {}),
            )
        except (json.JSONDecodeError, KeyError):
            return None

    def _generate_simulated_batch(self, count: int = 5) -> list[RawArticle]:
        """Generate a batch of simulated financial news articles."""
        articles: list[RawArticle] = []
        now = datetime.now(timezone.utc)

        for _ in range(count):
            idx = self._sim_index % len(_SIMULATED_HEADLINES)
            headline, category = _SIMULATED_HEADLINES[idx]
            self._sim_index += 1

            # Add slight variation to make each generation unique
            variation = random.choice(["", " - Breaking", " - Update", " - Analysis"])
            title = f"{headline}{variation}"

            article_id = RawArticle.generate_id(
                title, f"simulated:{self._sim_index}"
            )

            articles.append(RawArticle(
                article_id=article_id,
                title=title,
                body=f"Detailed analysis: {headline}. Market participants are closely monitoring "
                     f"developments as institutional positioning shifts. Analysts note that recent "
                     f"data points suggest a significant inflection point for {category} assets.",
                source="websocket:simulated",
                source_url="",
                published_at=now.isoformat(),
                category=category,
                metadata={"simulated": True, "batch_index": self._sim_index},
            ))

        logger.debug("websocket.simulated", count=len(articles))
        return articles
