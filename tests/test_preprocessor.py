"""Unit tests for TextPreprocessor."""

from __future__ import annotations

from src.processing.preprocessor import TextPreprocessor


def test_html_stripping(preprocessor: TextPreprocessor) -> None:
    raw = "<p>Federal Reserve <b>signals</b> rate cut.</p>"
    res = preprocessor.preprocess(raw)
    assert "<p>" not in res.cleaned_text
    assert "Federal Reserve signals rate cut." in res.cleaned_text


def test_ticker_extraction(preprocessor: TextPreprocessor) -> None:
    text = "Shares of $NVDA and $TSLA surged today. AAPL stock also jumped."
    res = preprocessor.preprocess(text)
    assert "NVDA" in res.tickers
    assert "TSLA" in res.tickers
    assert "AAPL" in res.tickers


def test_jargon_expansion(preprocessor: TextPreprocessor) -> None:
    text = "The fed and ecb monitored cpi data closely."
    res = preprocessor.preprocess(text)
    assert "Federal Reserve" in res.cleaned_text
    assert "European Central Bank" in res.cleaned_text
    assert "consumer price index" in res.cleaned_text
