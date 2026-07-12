.PHONY: setup dev bench test lint format serve clean

# ──────────────────────────────────────────────
# SentinelFlow — Development Commands
# ──────────────────────────────────────────────

setup:
	python -m venv .venv
	.venv/Scripts/pip install -e ".[dev]"
	cp .env.example .env
	mkdir -p data
	@echo "✅ Setup complete. Activate: .venv\\Scripts\\activate"

dev:
	python -m src.cli run

serve:
	python -m src.cli serve

bench:
	python -m src.cli bench

sync-bench:
	python -m src.cli bench --mode sync

async-bench:
	python -m src.cli bench --mode async

test:
	pytest tests/ -v --tb=short --cov=src --cov-report=term-missing

lint:
	ruff check src/ tests/
	ruff format --check src/ tests/

format:
	ruff check --fix src/ tests/
	ruff format src/ tests/

clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name .pytest_cache -exec rm -rf {} + 2>/dev/null || true
	rm -rf build/ dist/ *.egg-info/ data/*.db
