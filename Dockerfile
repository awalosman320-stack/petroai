# PETROAI container image
#   docker build -t petroai .
#   docker compose up          (see docker-compose.yml; reads your .env)
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Chromium lets kaleido render charts into Word/PDF reports.
RUN apt-get update \
    && apt-get install -y --no-install-recommends chromium \
    && rm -rf /var/lib/apt/lists/*
ENV BROWSER_PATH=/usr/bin/chromium

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install .
COPY app ./app
COPY .streamlit ./.streamlit

# Run as an unprivileged user; data, models and logs live in mounted volumes.
RUN useradd --create-home --uid 1000 petroai \
    && mkdir -p /app/data /app/models /app/logs \
    && chown -R petroai:petroai /app
USER petroai

ENV PETROAI_DATA_DIR=/app/data \
    PETROAI_MODELS_DIR=/app/models \
    PETROAI_LOG_DIR=/app/logs \
    PETROAI_DATABASE_URL=sqlite:////app/data/petroai.db

EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health', timeout=4)"

# Inside the container Streamlit listens on all interfaces; docker-compose publishes it
# on 127.0.0.1 only, so the app is still private to this computer.
CMD ["streamlit", "run", "app/Home.py", "--server.address=0.0.0.0", "--server.port=8501"]
