# Stage 1: Build Python virtualenv (includes Rust toolchain in case tinyasr/deepfilter-stream compile from source)
FROM python:3.13-slim-bookworm AS builder

RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential \
      curl \
      pkg-config \
      libssl-dev \
      ca-certificates \
    && rm -rf /var/lib/apt/lists/*

RUN curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain stable
ENV PATH="/root/.cargo/bin:${PATH}"

WORKDIR /app
COPY requirements.txt .
COPY native-src/ /app/native-src/

RUN cd /app/native-src && cargo build --release --locked --offline --features c-api

RUN python -m venv /opt/venv \
    && /opt/venv/bin/pip install --no-cache-dir --upgrade pip \
    && /opt/venv/bin/pip install --no-cache-dir -r requirements.txt

# Stage 2: Clean runtime image without build tools or Rust
FROM python:3.13-slim-bookworm AS runner

RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates \
      libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /opt/venv /opt/venv
COPY --from=builder /app/native-src/target/release/libtinyasr.so /app/native/libtinyasr.so

ENV PATH="/opt/venv/bin:${PATH}" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    VOICE_MODELS_DIR="/app/models" \
    TINYASR_THREADS="2" \
    TINYASR_M3_MODEL="/app/models/m3c/M3C-epoch-03-b08f5b76b470.tzf" \
    TINYASR_M3_RUNTIME="/app/native/libtinyasr.so"

WORKDIR /app
COPY app.py audio.py setup_models.py language_detector.py m3_service_adapter.py ./

EXPOSE 8791

# Verify/download models into the persistent /app/models volume, then bind to 0.0.0.0 for Caddy
CMD ["sh", "-c", "python setup_models.py && exec uvicorn app:app --host 0.0.0.0 --port 8791 --workers 1"]
