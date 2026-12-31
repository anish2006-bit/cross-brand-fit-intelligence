FROM python:3.13-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app/src \
    OMP_NUM_THREADS=2 \
    PORT=8000

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-deploy.txt .
RUN pip install --no-cache-dir -r requirements-deploy.txt

COPY scripts ./scripts
COPY src ./src
COPY api ./api
COPY dashboard ./dashboard
COPY data/size_charts ./data/size_charts
COPY THIRD_PARTY_NOTICES ./THIRD_PARTY_NOTICES

RUN python -m scripts.bootstrap \
    && useradd --uid 10001 --create-home --shell /bin/sh appuser \
    && chown -R 10001:10001 /app

USER 10001
ENV HOME=/tmp

EXPOSE 8000 8501

HEALTHCHECK --interval=30s --timeout=10s --start-period=20s --retries=3 \
    CMD python -c "import os, urllib.request; port = os.environ.get('PORT', '8000'); urllib.request.urlopen(f'http://127.0.0.1:{port}/ready')"

CMD ["sh", "-c", "exec uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
