FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/models/hf \
    XDG_CACHE_HOME=/models/cache

RUN useradd --system --no-create-home --shell /usr/sbin/nologin appuser \
    && mkdir -p /srv /models/hf /models/cache \
    && chown -R appuser /srv /models
WORKDIR /srv

# ffmpeg extracts a small mono wav for faster-whisper. faster-whisper decodes
# via PyAV, but normalising the audio first keeps the model input predictable
# across the many codecs found in phone videos.
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app

EXPOSE 8096
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8096/healthz', timeout=4)" || exit 1
USER appuser
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8096"]
