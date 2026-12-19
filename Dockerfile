FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install ".[api]" \
    && useradd --create-home --uid 10001 alterego \
    && mkdir /data && chown alterego /data

USER alterego
ENV ALTEREGO_DATABASE_PATH=/data/alterego.db ALTEREGO_API_HOST=0.0.0.0
VOLUME ["/data"]
EXPOSE 8800

# Default: the HTTP API. The scheduled job runs the same image with `omi-alterego nightly`.
CMD ["omi-alterego", "serve"]
