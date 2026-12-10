FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    DESULF_DB_PATH=/app/data/coke_desulf.sqlite3 \
    DESULF_HOST=0.0.0.0 \
    DESULF_PORT=18486

WORKDIR /app

COPY pyproject.toml requirements.txt README.md ./
COPY docs ./docs
COPY src ./src
COPY tests ./tests

RUN mkdir -p /app/data

EXPOSE 18486

CMD ["python3", "-m", "coke_desulf_batch.cli", "serve", "--host", "0.0.0.0", "--port", "18486"]
