FROM nvidia/cuda:12.6.3-cudnn-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    software-properties-common \
    curl \
    ca-certificates \
    git \
    zstd \
    openssh-server \
    xz-utils \
    libvidstab1.1 \
    libsndfile1 \
    libgl1 \
    libglib2.0-0 \
    build-essential \
    && add-apt-repository -y ppa:deadsnakes/ppa \
    && apt-get update \
    && apt-get install -y --no-install-recommends \
    python3.11 \
    python3.11-venv \
    python3.11-dev \
    && rm -rf /var/lib/apt/lists/*

ARG ARG FFMPEG_STATIC_URL=https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-linux64-gpl.tar.xz
RUN curl -fsSL "${FFMPEG_STATIC_URL}" -o /tmp/ffmpeg-static.tar.xz \
    && mkdir -p /tmp/ffmpeg-static \
    && tar -xJf /tmp/ffmpeg-static.tar.xz -C /tmp/ffmpeg-static --strip-components=1 \
    && install -m 0755 /tmp/ffmpeg-static/bin/ffmpeg /usr/local/bin/ffmpeg \
    && install -m 0755 /tmp/ffmpeg-static/bin/ffprobe /usr/local/bin/ffprobe \
    && rm -rf /tmp/ffmpeg-static /tmp/ffmpeg-static.tar.xz

RUN ffmpeg -hide_banner -filters | grep -q "vidstabdetect" \
    && ffmpeg -hide_banner -filters | grep -q "vidstabtransform" \
    && ffmpeg -hide_banner -filters | grep -q "acrossover" \
    && ffmpeg -hide_banner -filters | grep -q "sidechaincompress" \
    && ffmpeg -hide_banner -filters | grep -q "alimiter" \
    && ffmpeg -hide_banner -h filter=amix | grep -q "normalize"

RUN mkdir -p /run/sshd /root/.ssh \
    && chmod 700 /root/.ssh \
    && printf '%s\n' \
      'PermitRootLogin prohibit-password' \
      'PubkeyAuthentication yes' \
      'PasswordAuthentication no' \
      'AllowTcpForwarding yes' \
      > /etc/ssh/sshd_config.d/cine-pipeline.conf

ARG INSTALL_OLLAMA=false
RUN if [ "$INSTALL_OLLAMA" = "true" ]; then curl -fsSL https://ollama.com/install.sh | sh; fi

COPY --from=ghcr.io/astral-sh/uv:0.13.15 /uv /uvx /usr/local/bin/

WORKDIR /app

ENV UV_PYTHON=python3.11 \
    UV_COMPILE_BYTECODE=1 \
    PATH="/app/.venv/bin:${PATH}" \
    WORK_DIR=/workspace/work \
    MODELS_DIR=/workspace/models \
    VOICE_BANK_DIR=/workspace/assets/voice_bank \
    HF_HOME=/workspace/models/cache/huggingface \
    TORCH_HOME=/workspace/models/cache/torch \
    XDG_CACHE_HOME=/workspace/models/cache/xdg \
    OLLAMA_MODELS=/workspace/models/ollama \
    OLLAMA_HOST=127.0.0.1:11434 \
    START_OLLAMA=true \
    START_SSH=true \
    LOCAL_LLM_BASE_URL=http://127.0.0.1:11434/v1 \
    LOCAL_LLM_MODEL=qwen3:8b \
    UI_HOST=0.0.0.0 \
    UI_PORT=8000 \
    BLIND_MODE=true \
    PYTHONUNBUFFERED=1 \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility,video

COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --frozen --extra ml --no-install-project

COPY src ./src
COPY entrypoint.sh /app/entrypoint.sh
RUN sed -i 's/\r$//' /app/entrypoint.sh \
    && chmod +x /app/entrypoint.sh \
    && uv sync --frozen --extra ml

VOLUME ["/workspace/models", "/workspace/work", "/workspace/assets/voice_bank"]

EXPOSE 22 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=25s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8000/healthz || exit 1

ENTRYPOINT ["/app/entrypoint.sh"]
CMD ["cine-pipeline", "ui", "--host", "0.0.0.0", "--port", "8000"]
