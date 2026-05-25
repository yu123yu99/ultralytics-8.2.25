# 🔴 第一阶段：编译环境 (Build Stage)
FROM nvidia/cuda:12.2.0-base-ubuntu22.04 AS builder

LABEL maintainer="YOLOv8 Enhanced Team"

# 设置工作目录
WORKDIR /build

# 安装基础编译依赖
RUN apt-get update && apt-get install -y \
    python3-pip \
    python3-dev \
    git \
    cmake \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# 复制依赖列表
COPY requirements.txt .

# 安装依赖到临时目录 (加速运行阶段复制)
RUN pip3 install --no-cache-dir --prefix=/install -r requirements.txt

# 🔴 第二阶段：运行环境 (Runtime Stage)
FROM nvidia/cuda:12.2.0-base-ubuntu22.04

# 设置工作目录
WORKDIR /app

# 仅从 builder 阶段复制安装好的 python 包
COPY --from=builder /install /usr/local

# 安装运行时系统库
RUN apt-get update && apt-get install -y \
    python3 \
    python3-pip \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libxcb-xinerama0 \
    && rm -rf /var/lib/apt/lists/*

# 复制项目核心文件
COPY yolov8/ /app/yolov8/
COPY main.py .
COPY config.yaml .

# 声明构建参数和环境变量
ARG API_PORT=8000
ENV API_PORT=${API_PORT}
ARG MODEL_DIR=/app/weights
ENV MODEL_DIR=${MODEL_DIR}
ENV PYTHONPATH=/app
ENV DISPLAY=:0
ENV NVIDIA_VISIBLE_DEVICES=all
ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics

# 默认启动命令
CMD ["python3", "main.py"]
