FROM python:3.11-slim

WORKDIR /app

COPY pyproject.toml README.md ./
COPY simpactx/ simpactx/
RUN pip install --no-cache-dir ".[api]"

HEALTHCHECK --interval=20s --timeout=5s --retries=5 --start-period=30s \
    CMD python -c "import urllib.request as r; r.urlopen('http://localhost:8001/health')"

EXPOSE 8001
CMD ["uvicorn", "simpactx.api:app", "--host", "0.0.0.0", "--port", "8001"]