# gRPC模型服务 API 文档

## 概述

gRPC模型服务提供高性能的模型推理服务，支持单次预测、批量预测和流式预测（视频流）。

---

## 模块导入

```python
from yolov8.api.grpc_server import ModelServicer, serve
```

---

## ModelServicer (gRPC模型服务实现)

### 类定义

```python
class ModelServicer:
    def __init__(
        self, 
        model_path: str,        # 模型文件路径
        device='cpu',           # 推理设备
        max_batch_size=8        # 最大批处理大小
    )
```

---

### 方法

#### 1. Predict() - 单次预测

```python
def Predict(request, context) -> Dict
```

**请求参数**:
- `image_data`: 图像字节数据

**返回**:
```python
{
    'success': True,
    'detections': [
        {
            'bbox': [x1, y1, x2, y2],
            'confidence': 0.95,
            'class_id': 0,
            'class_name': 'person'
        }
    ],
    'inference_time': 0.023
}
```

---

#### 2. PredictBatch() - 批量预测

```python
def PredictBatch(request, context) -> Dict
```

**请求参数**:
- `images`: 多个图像数据的列表

**返回**:
```python
{
    'success': True,
    'results': [
        {'detections': [...], 'inference_time': 0.020},
        {'detections': [...], 'inference_time': 0.022},
        ...
    ]
}
```

---

#### 3. StreamPredict() - 流式预测

```python
def StreamPredict(request_iterator, context) -> Iterator[Dict]
```

**请求**: 图像流（逐帧发送）

**返回**: 逐帧返回检测结果

**适用场景**:
- 实时视频处理
- 摄像头流
- RTSP流

---

## 完整使用示例

### 示例1: 启动gRPC服务器

```python
from yolov8.api.grpc_server import serve
import torch

# 启动服务器
serve(
    model_path='yolov8n.pt',
    port=50051,
    max_workers=10,
    device='cuda' if torch.cuda.is_available() else 'cpu'
)

# 输出:
# gRPC服务器已启动
#   监听端口: 50051
#   工作线程数: 10
#   设备: cuda
# 
# 按 Ctrl+C 停止服务器
```

---

### 示例2: Python客户端调用

```python
import grpc
from PIL import Image
import io

# 连接到服务器
channel = grpc.insecure_channel('localhost:50051')
stub = ModelServiceStub(channel)

# 读取图像
with open('image.jpg', 'rb') as f:
    image_data = f.read()

# 创建请求
request = PredictRequest(image_data=image_data)

# 调用预测
response = stub.Predict(request)

# 处理结果
if response.success:
    for detection in response.detections:
        print(f\"检测到: {detection.class_name} "
              f\"(置信度: {detection.confidence:.2f})\")
```

---

### 示例3: 批量预测客户端

```python
import grpc
from pathlib import Path

channel = grpc.insecure_channel('localhost:50051')
stub = ModelServiceStub(channel)

# 读取多张图像
image_paths = list(Path('images/').glob('*.jpg'))
images = []
for path in image_paths:
    with open(path, 'rb') as f:
        images.append(f.read())

# 批量预测
request = PredictBatchRequest(images=images)
response = stub.PredictBatch(request)

# 处理结果
for i, result in enumerate(response.results):
    print(f\"图像 {i+1}: 检测到 {len(result['detections'])} 个目标\")
```

---

### 示例4: 流式预测（视频流）

```python
import grpc
import cv2

channel = grpc.insecure_channel('localhost:50051')
stub = ModelServiceStub(channel)

# 打开视频
cap = cv2.VideoCapture('video.mp4')

def generate_frames():
    \"\"\"生成视频帧\"\"\"
    frame_id = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        # 编码帧为JPEG
        _, buffer = cv2.imencode('.jpg', frame)
        image_data = buffer.tobytes()
        
        # 创建请求
        yield StreamPredictRequest(
            frame_id=frame_id,
            image_data=image_data
        )
        frame_id += 1

# 流式预测
for response in stub.StreamPredict(generate_frames()):
    if response.success:
        print(f\"帧 {response.frame_id}: "
              f\"{len(response.detections)} 个目标, "
              f\"耗时 {response.inference_time:.3f}s\")

cap.release()
```

---

## Protocol Buffer定义

### 定义.proto文件

```protobuf
syntax = "proto3";

package yolov8;

// 预测请求
message PredictRequest {
    bytes image_data = 1;
}

// 批量预测请求
message PredictBatchRequest {
    repeated bytes images = 1;
}

// 流式预测请求
message StreamPredictRequest {
    int32 frame_id = 1;
    bytes image_data = 2;
}

// 检测结果
message Detection {
    repeated float bbox = 1;    // [x1, y1, x2, y2]
    float confidence = 2;
    int32 class_id = 3;
    string class_name = 4;
}

// 预测响应
message PredictResponse {
    bool success = 1;
    repeated Detection detections = 2;
    float inference_time = 3;
    string error = 4;
}

// 批量预测响应
message PredictBatchResponse {
    bool success = 1;
    repeated PredictResponse results = 2;
}

// 流式预测响应
message StreamPredictResponse {
    bool success = 1;
    int32 frame_id = 2;
    repeated Detection detections = 3;
    float inference_time = 4;
    string error = 5;
}

// 模型服务
service ModelService {
    rpc Predict(PredictRequest) returns (PredictResponse);
    rpc PredictBatch(PredictBatchRequest) returns (PredictBatchResponse);
    rpc StreamPredict(stream StreamPredictRequest) returns (stream StreamPredictResponse);
}
```

### 生成Python代码

```bash
# 安装grpc工具
pip install grpcio-tools

# 生成Python代码
python -m grpc_tools.protoc \
    -I. \
    --python_out=. \
    --grpc_python_out=. \
    model_service.proto

# 生成的文件:
# - model_service_pb2.py (消息定义)
# - model_service_pb2_grpc.py (服务定义)
```

---

## 性能优化

### 1. 批处理

```python
# 配置最大批大小
servicer = ModelServicer(
    model_path='yolov8n.pt',
    max_batch_size=16  # 增大批大小
)
```

### 2. 多线程并发

```python
# 使用更多工作线程
serve(
    model_path='yolov8n.pt',
    max_workers=20  # 增加工作线程
)
```

### 3. 模型优化

```python
# 使用TensorRT优化
from yolov8.core.optimization import optimize_model

optimized_model = optimize_model(
    'yolov8n.pt',
    backend='tensorrt',
    precision='fp16'
)
```

---

## 部署建议

### Docker部署

```dockerfile
FROM python:3.9

WORKDIR /app

# 安装依赖
COPY requirements.txt .
RUN pip install -r requirements.txt

# 复制代码
COPY . .

# 暴露端口
EXPOSE 50051

# 启动服务
CMD ["python", "-m", "yolov8.api.grpc_server"]
```

### Kubernetes部署

```yaml
apiVersion: v1
kind: Service
metadata:
  name: yolov8-grpc
spec:
  selector:
    app: yolov8-grpc
  ports:
    - protocol: TCP
      port: 50051
      targetPort: 50051
---
apiVersion: apps/v1
kind: Deployment
metadata:
  name: yolov8-grpc
spec:
  replicas: 3
  selector:
    matchLabels:
      app: yolov8-grpc
  template:
    metadata:
      labels:
        app: yolov8-grpc
    spec:
      containers:
      - name: yolov8-grpc
        image: yolov8-grpc:latest
        ports:
        - containerPort: 50051
        resources:
          limits:
            nvidia.com/gpu: 1
```

---

## 注意事项

1. **需要先定义.proto文件**: 当前代码是框架，需要补充完整的protobuf定义
2. **GPU加速**: 使用`device='cuda'`需要NVIDIA GPU
3. **并发限制**: 工作线程数不要超过CPU核心数的2倍
4. **内存管理**: 批处理大小需要根据GPU显存调整
5. **超时设置**: 建议设置请求超时避免长时间阻塞

---

## 错误处理

```python
try:
    serve(model_path='yolov8n.pt', port=50051)
except FileNotFoundError:
    print(\"模型文件不存在\")
except RuntimeError as e:
    print(f\"服务启动失败: {e}\")
```

---

## 依赖

```bash
pip install grpcio>=1.50.0
pip install grpcio-tools>=1.50.0
pip install protobuf>=4.0.0
```
