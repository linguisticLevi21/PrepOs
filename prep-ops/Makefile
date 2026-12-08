VENV ?= venv

ifeq ($(OS),Windows_NT)
	VENV_BIN := $(VENV)/Scripts
	PY := $(VENV_BIN)/python.exe
	PIP := $(VENV_BIN)/pip.exe
else
	VENV_BIN := $(VENV)/bin
	PY := $(VENV_BIN)/python
	PIP := $(VENV_BIN)/pip
endif

.PHONY: setup ingest seed serve serve-mcp test eval eval-tune lint format clean

setup:
	python -m venv $(VENV)
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt
	@if [ ! -f .env ]; then cp .env.example .env; fi
	docker compose up -d

ingest:
	$(PY) -m app.rag.ingester --path data/docs
	$(PY) -m scripts.seed_demo_data

seed:
	$(PY) -m scripts.seed_demo_data

serve:
	$(PY) -m uvicorn app.main:app --reload

serve-mcp:
	$(PY) -m app.mcp.server

test:
	$(PY) -m pytest -v

eval:
	$(PY) -m app.rag.evaluator

eval-tune:
	$(PY) -m app.rag.evaluator --tune --cleanup

lint:
	$(PY) -m ruff check app tests scripts

format:
	$(PY) -m black app tests scripts
	$(PY) -m ruff check --fix app tests scripts

clean:
	rm -rf __pycache__ .pytest_cache eval_results
