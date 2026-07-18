# 性能监控使用指南

本指南介绍如何使用 YOLOv8 的运行时性能监控仪表盘。

## 📋 功能概述

运行时性能监控仪表盘提供：

- **实时监控**：CPU、内存、GPU 使用率
- **推理统计**：FPS 和延迟跟踪
- **硬件指标**：GPU 温度、功率、时钟频率
- **磁盘 I/O**：读写速度监控
- **告警系统**：可配置阈值告警
- **数据导出**：性能数据 JSON 导出

## 🚀 快速开始

### 方法1：通过 GUI

1. 启动 YOLOv8 主程序
2. 点击菜单："工具 → 性能监控"
3. 或使用快捷键：`tools.performance_monitor`

### 方法2：代码集成

```python
from yolov8.utils.monitoring.runtime_dashboard import get_dashboard

# 获取仪表盘实例
dashboard = get_dashboard()

# 启动监控
dashboard.start()

# 记录推理
for i in range(100):
    start = time.time()
    # ... 执行推理 ...
    latency = time.time() - start
    dashboard.record_inference(latency)

# 获取统计信息
stats = dashboard.get_statistics()
print(stats)

# 停止监控
dashboard.stop()
```

## 📊 监控指标说明

### CPU & 内存

- **CPU 使用率**：当前 CPU 占用百分比
- **内存使用率**：物理内存占用百分比
- **内存使用量**：实际占用内存（MB）

### GPU 指标

需要安装 `pynvml`：
```bash
pip install nvidia-ml-py
```

- **GPU 利用率**：GPU 核心使用率
- **显存使用率**：显存占用百分比
- **GPU 温度**：核心温度（°C）
- **GPU 功率**：当前功耗（W）
- **GPU 时钟**：核心频率（MHz）

### 磁盘 I/O

- **读速度**：磁盘读取速度（MB/s）
- **写速度**：磁盘写入速度（MB/s）

### 推理性能

- **FPS**：每秒处理帧数
- **延迟**：平均推理延迟（ms）

## ⚙️ 配置告警阈值

```python
from yolov8.utils.monitoring.runtime_dashboard import AlertThreshold, get_dashboard

# 创建自定义阈值
thresholds = AlertThreshold(
    cpu_warning=75.0,
    cpu_critical=90.0,
    memory_warning=80.0,
    memory_critical=95.0,
    gpu_warning=85.0,
    gpu_critical=95.0,
    latency_warning_ms=50.0,
    latency_critical_ms=100.0,
)

# 应用阈值
dashboard = get_dashboard()
dashboard.thresholds = thresholds

# 添加告警回调
def on_alert(metric, level, value):
    print(f"⚠️ 告警: {metric} {level} - {value:.1f}")

dashboard.add_alert_callback(on_alert)
```

## 📤 导出数据

### JSON 导出

```python
import json

# 导出性能数据
data = dashboard.export_data()

# 保存到文件
with open('performance_log.json', 'w') as f:
    json.dump(data, f, indent=2)
```

### 数据结构

```json
[
  {
    "timestamp": 1707067200.123,
    "cpu_percent": 45.2,
    "memory_percent": 62.5,
    "memory_used_mb": 8192.0,
    "gpu_percent": 78.3,
    "gpu_memory_percent": 65.0,
    "gpu_temperature": 72.0,
    "gpu_power_watts": 180.5,
    "gpu_clock_mhz": 1800,
    "disk_read_mb_s": 120.5,
    "disk_write_mb_s": 45.2,
    "inference_fps": 28.5,
    "inference_latency_ms": 35.1
  }
]
```

## 🔔 事件总线集成

性能监控可与事件总线集成，实时发布性能更新：

```python
from yolov8.utils.event_bus import event_bus

# 订阅性能更新
def on_performance_update(data):
    print(f"CPU: {data['cpu']}%, GPU: {data['gpu']}%")

event_bus.subscribe("PERFORMANCE_UPDATE", on_performance_update)

# 订阅告警事件
def on_performance_alert(data):
    print(f"告警: {data['metric']} {data['level']}")

event_bus.subscribe("PERFORMANCE_ALERT", on_performance_alert)
```

## 💡 最佳实践

### 1. 生产环境监控

```python
# 启用持续监控
dashboard = get_dashboard()
dashboard.start()

# 在推理循环中记录
while True:
    start = time.time()
    result = model.predict(image)
    dashboard.record_inference(time.time() - start)
    
    # 定期检查性能
    if frame_count % 100 == 0:
        stats = dashboard.get_statistics()
        if stats['cpu']['current'] > 90:
            logger.warning("CPU 使用率过高")
```

### 2. 性能基准测试

```python
import time

dashboard = get_dashboard()
dashboard.start()

# 预热
for _ in range(10):
    model.predict(image)

# 基准测试
for i in range(100):
    start = time.time()
    model.predict(image)
    dashboard.record_inference(time.time() - start)

# 报告
stats = dashboard.get_statistics()
print(f"平均 FPS: {stats['inference']['fps']:.2f}")
print(f"平均延迟: {stats['inference']['latency_ms']:.2f}ms")

dashboard.stop()
```

### 3. 资源限制检测

```python
def check_resource_limits():
    snapshot = dashboard.get_current_snapshot()
    
    if snapshot.cpu_percent > 95:
        logger.error("CPU 资源耗尽")
        return False
    
    if snapshot.memory_percent > 95:
        logger.error("内存资源耗尽")
        return False
    
    if snapshot.gpu_temperature and snapshot.gpu_temperature > 85:
        logger.warning("GPU 温度过高")
    
    return True
```

## 🔧 故障排除

### GPU 监控不可用

**问题**：GPU 指标显示为 None

**解决方案**：
1. 确保安装 PyTorch with CUDA
2. 安装 pynvml：`pip install nvidia-ml-py`
3. 检查 NVIDIA 驱动是否正常

### 磁盘 I/O 不准确

**问题**：磁盘读写速度异常

**解决方案**：
- 首次读取需要基线，等待几秒后数据才准确
- 检查是否有其他程序大量读写磁盘

### 内存占用过高

**问题**：监控本身占用大量内存

**解决方案**：
- 减小历史记录大小：`dashboard.history_size = 30`
- 降低更新频率：`dashboard.update_interval = 2.0`

## 📚 API 参考

详见 [RuntimeDashboard 源码入口](../../yolov8/utils/monitoring/runtime_dashboard.py)
