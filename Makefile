DATASET ?= ml-100k

.PHONY: data tune bench analysis figures all test lint train api docker

data:
	python scripts/download_data.py

tune:
	cd experiments && python tune_components.py --dataset $(DATASET)

bench:
	cd experiments && python benchmark.py --dataset $(DATASET)

analysis:
	cd experiments && python analysis.py --dataset $(DATASET)

figures:
	cd experiments && python plot_benchmark.py

# full pipeline for one dataset, roughly 20 min on a laptop for ml-100k
all: tune bench analysis figures

test:
	pytest

lint:
	ruff check .

train:
	python scripts/train.py --dataset $(DATASET)

api:
	uvicorn api.app:app --reload --port 8000

docker:
	docker compose up --build
