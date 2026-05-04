FROM pytorch/pytorch:2.3.1-cuda12.1-cudnn8-runtime

WORKDIR /app
COPY pyproject.toml README.md /app/
COPY core /app/core
COPY ml_pipeline /app/ml_pipeline
RUN pip install --no-cache-dir -U pip && pip install --no-cache-dir ".[ml]"

CMD ["python", "-m", "ml_pipeline.training.train_predictor"]
