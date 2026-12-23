# SPDX-License-Identifier: Apache-2.0
# Web UI and API with local speech models. Models and meetings live in volumes:
#   docker build -t conversation-intelligence .
#   docker run --rm -v convo-models:/models conversation-intelligence convo models download
#   docker run --rm -p 127.0.0.1:8000:8000 -v convo-models:/models -v "$PWD/meetings:/data" conversation-intelligence
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 CONVO_MODELS=/models CONVO_DATA=/data HOME=/tmp
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /models /data && chown 65534:65534 /models /data
WORKDIR /app
COPY pyproject.toml README.md LICENSE NOTICE ./
COPY src src
RUN pip install '.[speech,api,llm]'
USER 65534
VOLUME ["/models", "/data"]
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health').status == 200 else 1)"
# Cloud Run sets PORT; default to 8000 elsewhere.
CMD ["sh", "-c", "exec uvicorn conversation_intelligence.api:app_from_env --factory --host 0.0.0.0 --port ${PORT:-8000}"]
