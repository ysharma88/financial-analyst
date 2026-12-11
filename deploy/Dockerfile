# Financial Analyst dashboard — Cloud Run image.
# Build context is the repo root (see deploy/cloudbuild.yaml); .gcloudignore keeps
# .env, .venv, cache/ and portfolio/ out of the upload.
FROM python:3.13-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .
# Secrets come from Secret Manager at runtime — fail the build if a .env slipped in.
RUN test ! -e .env && mkdir -p cache portfolio

EXPOSE 8080
CMD ["bash", "deploy/entrypoint.sh"]
