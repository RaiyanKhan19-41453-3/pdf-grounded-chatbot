FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# poppler-utils provides pdftotext -layout, which preserves table columns and
# the text drawn inside figures.
RUN apt-get update \
  && apt-get install -y --no-install-recommends poppler-utils \
  && rm -rf /var/lib/apt/lists/* \
  && groupadd -g 1000 app \
  && useradd -u 1000 -g app --no-create-home --shell /usr/sbin/nologin app

WORKDIR /app

# ranges are documented in requirements.txt; the build uses exact pins
COPY requirements.lock.txt .
RUN pip install -r requirements.lock.txt

COPY . .
RUN mkdir -p /app/index && chown -R app:app /app

# Build the index during image build so `docker compose up` just works.
USER app:app
RUN python -m app.ingest

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD python -c "import httpx; httpx.get('http://localhost:8000/health', timeout=3).raise_for_status()"

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", \
     "--proxy-headers", "--forwarded-allow-ips=127.0.0.1"]
