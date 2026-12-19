FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8080 \
    REPLAYS_DIR=/app/replays \
    REPLAY_CACHE_DIR=/tmp/replays

COPY requirements-cloud.txt .
RUN pip install --no-cache-dir -r requirements-cloud.txt

COPY backend ./backend
COPY trainer ./trainer
COPY knowledge ./knowledge
RUN mkdir -p /app/replays /tmp/replays

EXPOSE 8080

CMD ["sh", "-c", "uvicorn backend.main:app --host 0.0.0.0 --port ${PORT:-8080} --workers 1"]
