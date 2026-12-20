.PHONY: install check test lint benchmark mlflow app api docker

install:
	pip install -r requirements.txt -r requirements-dev.txt

check:
	python scripts/check_env.py

test:
	pytest -q

lint:
	ruff check src api app tests scripts

CONFIGS ?= $(filter-out configs/baseline_cpu.yaml configs/int8.yaml,$(wildcard configs/*.yaml))

benchmark:
	python -m src.run_experiments --configs $(CONFIGS)

mlflow:
	mlflow ui --port 5000

app:
	python app/gradio_app.py

api:
	uvicorn api.main:app --reload --port 8000

docker:
	docker compose up --build
