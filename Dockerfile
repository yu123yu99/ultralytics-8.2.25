# =============================================================================
# YOLOv8 AI 平台 — 生产级多阶段 Dockerfile
# =============================================================================
# 构建命令:
#   docker build -t yolov8-platform:latest .
#
# 运行命令 (CPU):
#   docker run -p 8000:8000 -v $(pwd)/config.yaml:/app/config.yaml yolov8-platform:latest
#
# 运行命令 (GPU):
#   docker run --gpus all -p 8000:8000 -v $(pwd)/config.yaml:/app/config.yaml yolov8-platform:latest
# =============================================================================

# ── 阶段 1：依赖构建层（利用 Docker 层缓存加速重复构建）─────────────────────
FROM python:3.10-slim AS builder

WORKDIR /build

# 安装系统级编译依赖
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    g++ \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    libgl1-mesa-glx \
    && rm -rf /var/lib/apt/lists/*

# 优先复制 requirements 以利用层缓存
COPY yolov8/requirements.txt ./requirements.txt

# 安装 Python 依赖到独立目录（用于多阶段构建复制）
RUN pip install --upgrade pip --no-cache-dir && \
    pip install --no-cache-dir --prefix=/install -r requirements.txt


# ── 阶段 2：运行时精简镜像 ─────────────────────────────────────────────────────
FROM python:3.10-slim AS runtime

# OCI 镜像标签
LABEL org.opencontainers.image.title="YOLOv8 AI Platform"
LABEL org.opencontainers.image.description="Multi-modal AI detection platform with YOLO + VLM"
LABEL org.opencontainers.image.version="1.0.0"

WORKDIR /app

# 仅安装运行时必要的系统库（不含编译工具链，保持镜像精简）
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgl1-mesa-glx \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# 从构建阶段复制已安装的 Python 包
COPY --from=builder /install /usr/local

# 创建非 root 运行用户（安全基线）
RUN groupadd -r yoloapp && useradd -r -g yoloapp -d /app -s /sbin/nologin yoloapp

# 复制项目代码
COPY --chown=yoloapp:yoloapp . /app

# 创建运行时必要目录，赋予权限
RUN mkdir -p /app/runs /app/logs /app/cache /app/weights && \
    chown -R yoloapp:yoloapp /app/runs /app/logs /app/cache /app/weights

# 切换到非 root 用户
USER yoloapp

# 暴露 FastAPI 服务端口
EXPOSE 8000

# 环境变量
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONPATH=/app

# 健康检查：每 30 秒查询一次 /healthz，失败 3 次后标记为 unhealthy
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:8000/healthz || exit 1

# 启动命令（通过 uvicorn 运行 FastAPI API 服务）
CMD ["python", "-m", "uvicorn", "yolov8.api.server:app", \
     "--host", "0.0.0.0", "--port", "8000", \
     "--workers", "2", "--access-log"]
