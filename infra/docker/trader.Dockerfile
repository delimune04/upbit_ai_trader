FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app
COPY pyproject.toml README.md /app/
COPY core /app/core
COPY interfaces /app/interfaces
COPY ml_pipeline /app/ml_pipeline
RUN pip install --no-cache-dir -U pip && pip install --no-cache-dir .

CMD ["python", "-m", "core.main"]
