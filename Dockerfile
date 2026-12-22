# Telegram character bot v2. One container per bot; the data directory is mounted at /app/data.
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PTB_TIMEDELTA=1 \
    DATABASE_PATH=/app/data/bot_database.db \
    HEARTBEAT_FILE=/tmp/tgbot-heartbeat

WORKDIR /app

# All dependencies ship binary wheels (PyAV and rlottie bundle their native libraries), so no compiler is needed.
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY tgbot ./tgbot

# Unprivileged user. Data directories created by v1 (running as root) must be handed over once:
#   sudo chown -R 10001:10001 ./<bot>_data
RUN useradd --system --uid 10001 --no-create-home --shell /usr/sbin/nologin bot \
    && mkdir -p /app/data && chown bot:bot /app/data
USER bot
VOLUME ["/app/data"]

HEALTHCHECK --interval=60s --timeout=10s --start-period=60s --retries=3 \
    CMD ["python", "-m", "tgbot", "healthcheck"]

CMD ["python", "-m", "tgbot"]
