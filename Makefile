PYTHON ?= python

.PHONY: setup test run ui docker-run

setup:
	$(PYTHON) -m venv .venv
	.venv/bin/pip install --no-cache-dir -r requirements.txt

test:
	$(PYTHON) -m pytest -v

run:
	$(PYTHON) run.py

ui:
	$(PYTHON) -m uvicorn src.api.app:app --host 0.0.0.0 --port 8000

docker-run:
	docker build -t yubi-adversarial-mm . && docker run --rm yubi-adversarial-mm
