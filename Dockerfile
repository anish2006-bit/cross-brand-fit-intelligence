FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

COPY requirements-deploy.txt .
RUN pip install --no-cache-dir -r requirements-deploy.txt

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 ca-certificates
ENV PYTHONPATH=/app/src OMP_NUM_THREADS=2
COPY scripts ./scripts
COPY src ./src
COPY api ./api
COPY dashboard ./dashboard
COPY data/size_charts ./data/size_charts
COPY THIRD_PARTY_NOTICES ./THIRD_PARTY_NOTICES

RUN python -m scripts.bootstrap
USER 10001
ENV HOME=/tmp

EXPOSE 8000 8501

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
