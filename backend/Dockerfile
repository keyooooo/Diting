# ── 构建阶段：使用 uv + Python 3.12 极速安装锁定依赖 ──
FROM python:3.12-slim AS builder

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_DEFAULT_INDEX=https://mirrors.aliyun.com/pypi/simple/

# 仅先拷贝锁文件，最大化利用 Docker 层缓存
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

# ── 运行阶段：精简运行时镜像 ──
FROM python:3.12-slim AS runner

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libpq5 curl && \
    rm -rf /var/lib/apt/lists/*

# 复制虚拟环境与源码（与本地保持一致的目录层级）
COPY --from=builder /app/.venv /app/.venv
COPY pyproject.toml ./
COPY backend/app ./backend/app
COPY frontend ./frontend

RUN mkdir -p /app/data/documents /app/models/huggingface/hub

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONPATH="/app/backend" \
    HOST="0.0.0.0" \
    PORT="8000" \
    HF_HOME="/app/models/huggingface" \
    HUGGINGFACE_HUB_CACHE="/app/models/huggingface/hub" \
    SENTENCE_TRANSFORMERS_HOME="/app/models/huggingface"

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
