FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY hybridrec/ hybridrec/
COPY api/ api/
COPY scripts/ scripts/
# keep the per-dataset folder layout for load_params
COPY results/ml-100k/best_params.json results/ml-100k/
COPY results/ml-100k/hybrid_weights.json results/ml-100k/

RUN useradd -m app && chown -R app /app
USER app
EXPOSE 8000
# mount MovieLens at /app/data (see docker-compose.yml); without it the API
# boots on the synthetic set
CMD ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8000"]
