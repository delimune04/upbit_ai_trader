FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app
COPY pyproject.toml README.md /app/
COPY interfaces /app/interfaces
COPY core /app/core
RUN pip install --no-cache-dir -U pip && pip install --no-cache-dir ".[dashboard,bot]"

CMD ["streamlit", "run", "interfaces/streamlit_dashboard/app.py", "--server.address=0.0.0.0"]
