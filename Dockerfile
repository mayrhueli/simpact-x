FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
        curl \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml .
COPY simpactx/ simpactx/

RUN pip install --no-cache-dir -e ".[api]"

HEALTHCHECK --interval=20s --timeout=5s --retries=5 --start-period=30s \
    CMD curl -f http://localhost:8001/health || exit 1

EXPOSE 8001
CMD ["uvicorn", "simpactx.api:app", "--host", "0.0.0.0", "--port", "8001"]
