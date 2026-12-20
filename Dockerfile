FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
RUN groupadd --system --gid 10001 service \
    && useradd --system --uid 10001 --gid service --no-create-home service

COPY pyproject.toml alembic.ini ./
COPY checkpoint_api ./checkpoint_api
COPY migrations ./migrations
COPY results/document_feature_ablation/development.json \
     results/document_feature_ablation/summary.json \
     results/document_feature_ablation/posts.csv.gz ./results/document_feature_ablation/
COPY results/pre_reply_quality/summary.json ./results/pre_reply_quality/
COPY results/semantic_replies/summary.json ./results/semantic_replies/
RUN pip install --no-cache-dir .

USER service
EXPOSE 8000
CMD ["sh", "-c", "alembic upgrade head && python -m checkpoint_api.seed && exec uvicorn checkpoint_api.main:create_app --factory --host 0.0.0.0 --port 8000"]
