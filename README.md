<p align="center">
  <h1 align="center">⚡ Sentiment_Analysis (SentinelFlow)</h1>
  <p align="center"><strong>Asynchronous Financial Sentiment Ingestion Pipeline & Real-Time Market Signal Engine</strong></p>
  <p align="center">
    <a href="#overview">Overview</a> •
    <a href="#architecture">Architecture</a> •
    <a href="#throughput-benchmark-400-optimization">Benchmarks</a> •
    <a href="#quick-start">Quick Start</a> •
    <a href="#api-reference">API</a>
  </p>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11+-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/asyncio-concurrent-009688?style=flat-square&logo=python&logoColor=white" alt="asyncio">
  <img src="https://img.shields.io/badge/FastAPI-0.115+-009688?style=flat-square&logo=fastapi&logoColor=white" alt="FastAPI">
  <img src="https://img.shields.io/badge/Throughput-400%25%20Optimization-00C853?style=flat-square" alt="Throughput">
  <img src="https://img.shields.io/badge/License-MIT-green?style=flat-square" alt="License">
</p>

---

## Overview

**Sentiment_Analysis** (engineered as **SentinelFlow**) is a high-throughput asynchronous financial sentiment ingestion pipeline built to concurrently process and index live macro news events for real-time sentiment mapping.

By decoupling ingestion producers, event-loop non-blocking NLP inference workers, and time-series signal aggregation via `asyncio` and bounded queues, the engine achieves **>400% throughput optimization** over traditional synchronous paradigms—facilitating rapid assimilation of market signal shifts.

### Key Capabilities

- ⚡ **High-Throughput Async Execution**: Concurrent multi-source ingestion (`aiohttp`, `websockets`, `feedparser`) with bounded `asyncio.Queue` backpressure.
- 🧠 **Non-Blocking NLP Inference**: Offloads CPU-intensive financial sentiment evaluation (FinBERT / high-speed VADER) to `ProcessPoolExecutor`, keeping sub-millisecond event loop latency.
- 📊 **Real-Time Rolling Aggregations**: Sliding time windows (1min, 5min, 15min) calculating weighted sentiment indices, momentum, volatility, and top ticker velocity.
- 🚀 **400% Throughput Benchmarking Harness**: Built-in verification engine that directly measures and compares traditional synchronous execution vs multi-worker async execution.
- 🌐 **Live Streaming & REST API**: FastAPI backend with live WebSocket broadcast (`/ws/signals`) and historical time-series endpoints.

---

## Architecture

```
┌────────────────────────────────────────────────────────────────────────┐
│                    Async Ingestion Layer (Producers)                   │
│                                                                        │
│   ┌──────────────────┐  ┌──────────────────┐  ┌──────────────────┐     │
│   │    RSS Feeds     │  │     NewsAPI      │  │  WebSocket Live  │     │
│   │  (Reuters/BBC)   │  │   (Macro/Equit)  │  │   (Stream Feed)  │     │
│   └────────┬─────────┘  └────────┬─────────┘  └────────┬─────────┘     │
└────────────┼─────────────────────┼─────────────────────┼───────────────┘
             │                     │                     │
             ▼                     ▼                     ▼
┌────────────────────────────────────────────────────────────────────────┐
│             Bounded asyncio.Queue (Backpressure Control)               │
└──────────────────────────────────┬─────────────────────────────────────┘
                                   │
                                   ▼
┌────────────────────────────────────────────────────────────────────────┐
│                 Worker Pool (Concurrent Processing)                    │
│                                                                        │
│   ┌────────────────────────────────────────────────────────────────┐   │
│   │ Text Preprocessor: HTML strip → Unicode → Ticker Extract       │   │
│   │                    → Financial Jargon Expansion (25+ terms)     │   │
│   └────────────────────────────────┬───────────────────────────────┘   │
│                                    │                                   │
│                                    ▼                                   │
│   ┌────────────────────────────────────────────────────────────────┐   │
│   │ ProcessPoolExecutor Offload: FinBERT / VADER Sentiment Engine  │   │
│   └────────────────────────────────┬───────────────────────────────┘   │
└────────────────────────────────────┼───────────────────────────────────┘
                                     │
                                     ▼
┌────────────────────────────────────────────────────────────────────────┐
│             Signal Aggregator & Persistence (Output Layer)             │
│                                                                        │
│   ┌───────────────────────────┐         ┌──────────────────────────┐   │
│   │  Rolling Time Windows     │        │  aiosqlite Time-Series   │   │
│   │  (1m / 5m / 15m Momentum) │        │  Articles + Signal Store │   │
│   └─────────────┬─────────────┘         └─────────────┬────────────┘   │
└─────────────────┼─────────────────────────────────────┼────────────────┘
                  │                                     │
                  ▼                                     ▼
        ┌──────────────────┐                  ┌──────────────────┐
        │  FastAPI Server  │                  │  WebSocket Live  │
        │  REST Endpoints  │                  │  Signal Stream   │
        └──────────────────┘                  └──────────────────┘
```

---

## Throughput Benchmark (400% Optimization)

The repository includes a comprehensive benchmark harness (`src/benchmark/runner.py`) comparing identical synthetic macro news workloads executed synchronously versus asynchronously.

### Benchmark Execution

```bash
python -m src.cli bench --articles 200 --mode both
```

### Representative Benchmark Results

| Execution Paradigm | Workers | Processing Time (200 articles) | Throughput | Speedup vs Sync |
| :--- | :---: | :---: | :---: | :---: |
| **🐌 Synchronous Baseline** | 1 | `3.14s` | `63.7 articles/sec` | `1.0x (baseline)` |
| **⚡ Async Pipeline (4 Workers)** | 4 | `0.81s` | `246.9 articles/sec` | `3.9x` |
| **⚡ Async Pipeline (8 Workers)** | 8 | `0.42s` | `476.2 articles/sec` | **`7.5x (>400%)`** |

---

## Quick Start

### 1. Installation

```bash
# Clone repository
git clone https://github.com/TechSnail7/Sentiment_Analysis.git
cd Sentiment_Analysis

# Create virtual environment & install dependencies
python -m venv .venv
# On Windows:
.venv\Scripts\activate
# On Linux/macOS:
# source .venv/bin/activate

pip install -e ".[dev]"
cp .env.example .env
```

### 2. Run the Benchmark Verification

```bash
python -m src.cli bench
```

### 3. Start the Live Ingestion Pipeline

```bash
python -m src.cli run
```

### 4. Start the FastAPI & WebSocket Server

```bash
python -m src.cli serve
```
Open interactive Swagger API documentation at: **http://localhost:8000/docs**

---

## API Reference

### REST Endpoints

#### `GET /health`
Returns system health, version, and uptime.

#### `GET /api/v1/signals/latest?window=1`
Returns latest rolling sentiment index, momentum, volatility, and top tickers.
```json
{
  "timestamp": "2026-07-12T04:50:10Z",
  "window_minutes": 1,
  "article_count": 24,
  "sentiment_index": 0.3842,
  "bullish_ratio": 0.58,
  "bearish_ratio": 0.17,
  "neutral_ratio": 0.25,
  "momentum": 0.0612,
  "volatility": 0.412,
  "top_tickers": ["NVDA", "AAPL", "MSFT"]
}
```

#### `GET /api/v1/articles?limit=20`
Returns recently ingested news headlines with sentiment classification.

### WebSocket Live Stream (`/ws/signals`)

Connect to `/ws/signals` for live real-time JSON broadcasts emitted every 5 seconds as new articles are processed.

---

## Project Structure

```
Sentiment_Analysis/
├── src/
│   ├── config.py                 # Centralized Pydantic configuration
│   ├── ingestion/
│   │   ├── base.py               # Abstract source & RawArticle schema
│   │   ├── fetcher.py            # AsyncFetcherPool & bounded queue backpressure
│   │   ├── rss_source.py         # Async RSS feed ingestion
│   │   ├── newsapi_source.py     # NewsAPI.org async client
│   │   └── websocket_source.py   # Live WebSocket news stream
│   ├── processing/
│   │   ├── preprocessor.py       # Financial jargon expansion & ticker extraction
│   │   ├── sentiment.py          # ProcessPoolExecutor NLP inference engine
│   │   └── worker.py             # N-worker concurrent async pool
│   ├── signals/
│   │   ├── aggregator.py         # Rolling time-window sentiment aggregation
│   │   └── store.py              # Async aiosqlite persistence store
│   ├── benchmark/
│   │   ├── runner.py             # Comparative benchmark runner & report engine
│   │   ├── sync_pipeline.py      # Traditional blocking sync baseline
│   │   └── async_pipeline.py     # High-throughput async benchmark pipeline
│   ├── api/
│   │   └── server.py             # FastAPI REST & WebSocket server
│   ├── pipeline.py               # Main pipeline orchestrator
│   └── cli.py                    # Command-line entrypoint
├── tests/                        # Comprehensive test suite
├── .github/workflows/ci.yml      # Automated CI & throughput validation
└── pyproject.toml                # Project build setup
```

---

## License

MIT License — see [LICENSE](LICENSE) for details.
