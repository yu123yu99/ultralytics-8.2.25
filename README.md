# YOLO 视觉中枢

基于 `Ultralytics 8.4.19`，面向训练、验证、推理、跟踪、导出、部署和工业运维的一体化 YOLO 平台。

| 项目 | 当前值 |
|---|---|
| 项目包 | `yolov8-industrial 1.0.0` |
| Ultralytics 运行时 | `8.4.19` |
| GUI | `PySide6`（Qt 官方 Python 绑定） |
| Python | `>=3.10` |
| 当前交付状态 | 2026-07-29 稳定验收通过 |

> PySide6 是 Qt 框架的 Python 绑定。本项目使用 PySide6 编写桌面 GUI，不使用 PyQt。

## 项目定位

本项目在 Ultralytics 主线能力之上，提供：

- YOLO 多家族统一训练、验证、推理、跟踪与导出。
- `YOLOv5 / YOLOv6 / YOLOv7 / YOLOv9` legacy runtime 桥接。
- `YOLOv4 / YOLOX / YOLOR / YOLO-NAS / PP-YOLOE` 外部生态桥接。
- 数据治理、自动标注、困难样本、增量训练、AutoML 和模型优化。
- ONNX、OpenVINO、TensorRT 导出及事务化部署包。
- 模型验证历史、A/B、灰度发布、回滚和多站点运维。
- API、RTSP、多摄像头、工业协议、告警、审计和运行守护。
- 无硬件仿真验收、项目健康检查和依赖诊断。

GUI 按运行时真实能力开放功能：可用能力正常显示，不可用能力灰置并说明原因。

## 架构

```text
main.py / yolov8 CLI
        |
        +-- yolov8/gui          PySide6 桌面界面与页面工作流
        +-- yolov8/core         训练、推理、跟踪及核心业务编排
        +-- yolov8/data         数据导入、清洗、标注和治理
        +-- yolov8/deployment   导出、部署、验证和隔离安装
        +-- yolov8/api          REST、gRPC、流式推理和运行时服务
        +-- yolov8/governance   运维治理、台账、备份与多站点协同
        +-- yolov8/vlm          视觉语言模型与语义能力
        +-- yolov8/utils        配置、安全、诊断、设备及通用基础设施
```

架构约束：

- 业务参数统一从 `config.yaml`、环境变量或配置管理层读取。
- GUI 长任务通过线程或子进程运行，关闭窗口时执行协作取消和资源回收。
- 导出、部署、备份和恢复采用暂存、校验、原子发布及失败回滚。
- 外部模型家族通过能力描述与适配器接入，不在页面中伪造支持状态。

主要文件：

- [config.yaml](config.yaml)：当前运行配置。
- [yolov8/config/default_config.yaml](yolov8/config/default_config.yaml)：完整默认配置。
- [pyproject.toml](pyproject.toml)：包、入口和构建配置。
- [CHANGELOG.md](CHANGELOG.md)：版本变更记录。
- [requirements.txt](requirements.txt)：核心依赖。
- [requirements-gui.txt](requirements-gui.txt)：GUI 依赖。
- [requirements-full.txt](requirements-full.txt)：完整功能依赖。

## 安装

### 已验证环境

本项目当前完整验收使用：

```powershell
$Python = "D:\Anaconda3\envs\yolov8_paddle_cu118\python.exe"
& $Python --version
```

其他 Python 3.10 及以上环境也可使用，但 CUDA、TensorRT、Paddle 等能力取决于本机运行时。

### 源码安装

核心功能：

```powershell
& $Python -m pip install -r requirements.txt
```

桌面 GUI：

```powershell
& $Python -m pip install -r requirements.txt
& $Python -m pip install -r requirements-gui.txt
```

包含 VLM、导出后端和开发测试工具的完整安装：

```powershell
& $Python -m pip install -r requirements-full.txt
```

也可以按 Python 包安装：

```powershell
& $Python -m pip install .
& $Python -m pip install ".[gui]"
```

## 启动

### 源码入口

GUI：

```powershell
& $Python main.py gui
```

训练、验证、推理和 API：

```powershell
& $Python main.py train
& $Python main.py val
& $Python main.py infer
& $Python main.py api
```

工业实验和系统诊断：

```powershell
& $Python main.py experiment --help
& $Python main.py system --help
& $Python main.py doctor
```

完整 CLI 命令：

```powershell
& $Python main.py --help
```

### 安装后入口

```powershell
yolov8-industrial
yolov8 --help
```

`yolov8-industrial` 启动 PySide6 GUI，`yolov8` 提供命令行工作流。

## 配置与目录

### 配置

运行参数以 `config.yaml` 为入口。不要直接在 Python 文件中写死模型路径、端口、阈值或设备编号。

常用配置域包括：

- `paths`：模型、数据、输出和临时目录。
- `training`：训练数据、轮数、批次和设备。
- `inference` / `prediction`：推理来源、阈值和后端。
- `deployment` / `optimization`：导出格式、精度、部署与验证。
- `gui`：主题、布局、页面默认值和交互参数。
- `simulation_acceptance`：无硬件仿真套件与验收边界。
- `legacy_runtime` / `ecosystem_runtime`：外部模型家族运行时。

### 模型与 Runtime

- 默认模型目录：`yolov8/weights`
- Legacy runtime 默认根目录：`legacy_runtimes`
- 外部生态 runtime 默认根目录：`ecosystem_runtimes`

Legacy runtime 配置：

- `legacy_runtime.yolov5.root`
- `legacy_runtime.yolov6.root`
- `legacy_runtime.yolov7.root`
- `legacy_runtime.yolov9.root`

外部生态配置：

- `ecosystem_runtime.yolov4.root`
- `ecosystem_runtime.yolox.root`
- `ecosystem_runtime.yolor.root`
- `ecosystem_runtime.yolo_nas.root`
- `ecosystem_runtime.ppyoloe.root`
- `ecosystem_runtime.ppyoloe.export_python`

## 模型支持

最终可用状态以 GUI 支持矩阵和当前机器的 runtime 检测结果为准。

### Ultralytics 主线

| 家族 | 任务 | 状态 |
|---|---|---|
| YOLO26 | detect / segment / classify / pose / obb | 高覆盖支持 |
| YOLO12 | detect / segment / classify / pose / obb | 高覆盖支持 |
| YOLO11 | detect / segment / classify / pose / obb | 高覆盖支持 |
| YOLOv8 | detect / segment / classify / pose / obb | 高覆盖支持 |
| YOLO10 | detect | detect 主链支持 |

主线能力覆盖训练、验证、推理、跟踪、导出、报告、A/B 和发布。

### Legacy 家族

| 家族 | detect | classify | segment | 说明 |
|---|---|---|---|---|
| YOLOv5 | 已接通 | 已接通 | 已接通 | 包含 segment track |
| YOLOv6 | 已接通 | 条件接通 | 条件接通 | 取决于本机兼容分支 |
| YOLOv7 | 已接通 | 条件接通 | 条件接通 | 取决于本机兼容分支 |
| YOLOv9 | 已接通 | 已接通 | 已接通 | 包含 segment track |

### 外部 detect 生态

| 家族 | train | validate | predict | track | export |
|---|---|---|---|---|---|
| YOLOv4 | 支持 | 支持 | 支持 | 支持 | 支持 |
| YOLOX | 支持 | 支持 | 支持 | 支持 | 支持 |
| YOLOR | 支持 | 支持 | 支持 | 支持 | 支持 |
| YOLO-NAS | 支持 | 支持 | 支持 | 支持 | 支持 |
| PP-YOLOE | 支持 | 支持 | 支持 | 支持 | 支持 |

外部生态整体以 detect 为优先能力，不等同于现代主线的全部多任务覆盖。

PP-YOLOE 在 Windows 下优先使用 `native_bundle`。ONNX 路径受 Paddle、Paddle2ONNX 和本机 ABI 兼容性影响；不可用时 GUI 会显示原因或回退到可用格式。

## GUI

GUI 使用 PySide6，并提供深色、浅色命令中心主题。主要工作区包括：

- 数据集、训练、验证、推理、跟踪、导出和部署。
- 模型库、模型评估、发布联动、AutoML 和增量训练。
- 项目健康、运行守护、审计、告警、通知和工业安全。
- 多摄像头、协议中心、多站点治理和运维闭环。
- 困难样本审核、无硬件仿真验收和验收报告中心。

界面验收覆盖响应式布局、主题对比度、图标可用性、文本溢出、后台线程关闭和主要页面导航。

## 无硬件运行

没有摄像头、PLC、传感器或现场设备时，可以使用项目健康页中的仿真验收功能验证：

- 图像、视频与 RTSP 工作流。
- 多流重连、进程清理和资源保护。
- 工业协议配置与故障降级。
- 训练、推理、导出和部署的替身后端。
- 后台线程取消、窗口关闭和残留进程检查。

仿真通过不代表特定现场设备已经完成兼容认证；实际交付仍应使用目标硬件执行现场验收。

## 测试

### 全量单元与 GUI 回归

```powershell
& $Python -m pytest tests/unit tests/gui -q -rs `
  -p no:cacheprovider `
  --basetemp=tests/pytest_tmp/readme_full
```

2026-07-29 当前结果：

```text
6615 passed
0 failed
0 skipped
```

### ONNX、OpenVINO、TensorRT 真实集成

以下命令会实际导出模型、运行推理、创建部署包并验证 GUI 取消清理：

```powershell
$env:YOLO_RUN_REAL_EXPORT_SMOKE = "1"
$env:YOLO_RUN_PACKAGE_SCRIPT_SMOKE = "1"
$env:YOLO_RUN_GUI_DEPLOY_THREAD_SMOKE = "1"
$env:YOLO_RUN_GUI_DEPLOY_CANCEL_SMOKE = "1"
$env:YOLO_RUN_OPENVINO_EXPORT_SMOKE = "1"
$env:YOLO_RUN_TENSORRT_EXPORT_SMOKE = "1"
$env:YOLO_RUN_DEPLOY_AUX_TRT_CANCEL_SMOKE = "1"

& $Python -m pytest tests/integration/test_real_export_deploy_smoke.py `
  -q -rs -p no:cacheprovider `
  --basetemp=tests/pytest_tmp/readme_real_export
```

当前已验证环境结果：

```text
20 passed
```

TensorRT 测试需要兼容的 NVIDIA GPU、CUDA 和 TensorRT。未满足条件时应保持对应环境变量关闭。

### 静态检查

```powershell
& $Python -m ruff check yolov8 tests tests/integration
& $Python -m tools.compile_project --quiet
git diff --check
```

当前验收结果：

- Ruff 全仓通过。
- 2265 个有效 Python 源文件编译通过。
- YAML、JSON、TOML 配置完整性测试通过。
- 补丁空白与结构检查通过。

## 构建与隔离安装

构建 wheel：

```powershell
& $Python -m build --wheel --outdir dist
```

隔离验证目标目录必须为空或尚未创建：

```powershell
& $Python dev_tools/verify_isolated_install.py `
  --wheel dist/yolov8_industrial-1.0.0-py3-none-any.whl `
  --python $Python `
  --target tests/pytest_tmp/readme_isolated_install
```

隔离探针会验证：

- 从安装目录导入，而不是从源码工作区导入。
- `yolov8-industrial` GUI 入口存在且目标正确。
- 配置和主题资源完整。
- PySide6 主窗口能够显示并关闭。
- 项目健康页能够加载。
- 关闭后没有非守护线程或残留子进程。

当前 wheel 验收结果：

- 1484 个包条目。
- 测试模块、`__pycache__`、`.pyc` 和运行缓存未进入发行包。
- 隔离安装、主窗口生命周期和资源清理全部通过。

## 已知边界

1. `YOLOv6 / YOLOv7 classify / segment` 依赖兼容的本地 runtime 分支。
2. PP-YOLOE ONNX 在 Windows 下受 Paddle 生态 ABI 影响，优先使用 `native_bundle`。
3. TensorRT 引擎与 GPU 架构、CUDA 和 TensorRT 版本相关，不应跨不兼容机器复用。
4. 外部生态以 detect 为优先能力，不承诺与现代主线所有任务完全等价。
5. 仿真验收不能替代目标摄像头、协议设备和现场网络的最终验证。
6. 支持矩阵是运行时事实；本机依赖变化后应重新执行项目健康检查。

## 交付结论

在上述支持矩阵和运行时边界内，当前版本已经完成架构审查、逻辑修复、UI 验收、全量回归、全后端真实导出、wheel 构建和隔离安装验证，可以作为稳定交付基线。

项目仍坚持同一原则：

> 按真实能力开放功能，不把依赖、runtime 或硬件条件不满足的链路伪装成完全支持。
