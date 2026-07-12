"""
SentinelFlow — Text Preprocessor.

Cleans and normalizes financial news text for sentiment analysis.
Handles HTML stripping, unicode normalization, ticker extraction,
and financial jargon normalization.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

from bs4 import BeautifulSoup


@dataclass
class PreprocessedText:
    """Result of text preprocessing."""

    original_length: int
    cleaned_text: str
    tickers: list[str] = field(default_factory=list)
    word_count: int = 0


class TextPreprocessor:
    """
    Financial text cleaning and normalization engine.

    Pipeline: HTML strip → Unicode normalize → Jargon expand →
              Ticker extract → Whitespace collapse → Truncate
    """

    # ── Financial Jargon Mapping ──
    _JARGON_MAP: dict[str, str] = {
        "fed": "Federal Reserve",
        "ecb": "European Central Bank",
        "boj": "Bank of Japan",
        "boe": "Bank of England",
        "imf": "International Monetary Fund",
        "gdp": "gross domestic product",
        "cpi": "consumer price index",
        "ppi": "producer price index",
        "pmi": "purchasing managers index",
        "ipo": "initial public offering",
        "m&a": "mergers and acquisitions",
        "pe": "price to earnings",
        "eps": "earnings per share",
        "yoy": "year over year",
        "qoq": "quarter over quarter",
        "mom": "month over month",
        "etf": "exchange traded fund",
        "nft": "non fungible token",
        "defi": "decentralized finance",
        "fomc": "Federal Open Market Committee",
        "opec": "Organization of Petroleum Exporting Countries",
        "opec+": "Organization of Petroleum Exporting Countries Plus",
        "spx": "S&P 500",
        "djia": "Dow Jones Industrial Average",
        "vix": "CBOE Volatility Index",
    }

    # ── Ticker Pattern ──
    # Matches $AAPL, $TSLA, etc. or standalone uppercase 1-5 letter symbols
    _TICKER_RE = re.compile(
        r"\$([A-Z]{1,5})\b"
        r"|(?<!\w)([A-Z]{2,5})(?=\s+(?:stock|shares|rises|falls|drops|gains|surges|rallies|tumbles|jumps))"
    )

    # Common non-ticker uppercase words to exclude
    _NON_TICKERS = frozenset({
        "CEO", "CFO", "CTO", "IPO", "GDP", "CPI", "PPI", "PMI",
        "ETF", "SEC", "FDA", "FBI", "CIA", "NATO", "USA", "NYSE",
        "API", "AI", "EV", "UK", "EU", "US", "THE", "AND", "FOR",
        "ARE", "BUT", "NOT", "ALL", "HAS", "HAD", "WAS", "NOW",
        "NEW", "OLD", "BIG", "TOP", "KEY", "LOW", "HIGH", "UP",
    })

    # Max input length for models
    _MAX_INPUT_LENGTH = 512

    def preprocess(self, text: str) -> PreprocessedText:
        """
        Full preprocessing pipeline for financial text.

        Args:
            text: Raw article text (may contain HTML).

        Returns:
            PreprocessedText with cleaned text and extracted tickers.
        """
        original_length = len(text)

        # 1. Strip HTML
        cleaned = self._strip_html(text)

        # 2. Unicode normalization
        cleaned = self._normalize_unicode(cleaned)

        # 3. Extract tickers before jargon expansion
        tickers = self._extract_tickers(cleaned)

        # 4. Expand financial jargon
        cleaned = self._expand_jargon(cleaned)

        # 5. Collapse whitespace
        cleaned = re.sub(r"\s+", " ", cleaned).strip()

        # 6. Truncate for model input
        cleaned = self._truncate(cleaned, self._MAX_INPUT_LENGTH)

        word_count = len(cleaned.split())

        return PreprocessedText(
            original_length=original_length,
            cleaned_text=cleaned,
            tickers=tickers,
            word_count=word_count,
        )

    def preprocess_headline(self, title: str, body: str = "") -> PreprocessedText:
        """
        Preprocess a headline + body combination.

        Prioritizes the headline and appends truncated body context.
        """
        combined = f"{title.strip()}. {body.strip()}" if body else title.strip()
        return self.preprocess(combined)

    @staticmethod
    def _strip_html(text: str) -> str:
        """Remove HTML tags and decode entities."""
        if "<" in text and ">" in text:
            soup = BeautifulSoup(text, "html.parser")
            return soup.get_text(separator=" ")
        return text

    @staticmethod
    def _normalize_unicode(text: str) -> str:
        """Normalize unicode characters to ASCII-compatible form."""
        # NFKD decomposition, then encode/decode to strip non-ASCII
        normalized = unicodedata.normalize("NFKD", text)
        # Replace smart quotes, dashes, etc.
        replacements = {
            "\u2018": "'", "\u2019": "'",  # Smart single quotes
            "\u201c": '"', "\u201d": '"',  # Smart double quotes
            "\u2013": "-", "\u2014": "-",  # En/em dashes
            "\u2026": "...",               # Ellipsis
            "\u00a0": " ",                 # Non-breaking space
        }
        for char, replacement in replacements.items():
            normalized = normalized.replace(char, replacement)
        return normalized

    def _expand_jargon(self, text: str) -> str:
        """Expand financial abbreviations and jargon."""
        words = text.split()
        expanded = []
        for word in words:
            clean_word = word.strip(".,;:!?()[]{}\"'").lower()
            if clean_word in self._JARGON_MAP:
                expanded.append(self._JARGON_MAP[clean_word])
            else:
                expanded.append(word)
        return " ".join(expanded)

    def _extract_tickers(self, text: str) -> list[str]:
        """Extract stock ticker symbols from text."""
        tickers: list[str] = []
        for match in self._TICKER_RE.finditer(text):
            ticker = match.group(1) or match.group(2)
            if ticker and ticker not in self._NON_TICKERS:
                tickers.append(ticker)
        return list(dict.fromkeys(tickers))  # Deduplicate, preserve order

    @staticmethod
    def _truncate(text: str, max_words: int) -> str:
        """Truncate text to max_words."""
        words = text.split()
        if len(words) <= max_words:
            return text
        return " ".join(words[:max_words]) + "..."
