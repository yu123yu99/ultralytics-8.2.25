# 更新日志

本文档记录项目级功能、修复、验证与发布相关变更。

版本来源：

- 应用包版本由 [yolov8/version.py](yolov8/version.py) 维护。
- Ultralytics 兼容运行时版本由 [yolov8/cli.py](yolov8/cli.py) 和统一配置标记。
- 维护者可使用 `python scripts/bump_version.py [major|minor|patch] --no-git` 生成后续版本条目。

## [Unreleased]

当前没有待发布条目。

## [1.0.1-rc.1] - 2026-07-30

面向 Windows Core 与 GPU 加速交付的候选版本；正式 `1.0.1` 标签需在干净 Windows 主机验收通过后创建。

### Changed

- Core 发布包仅保留 PyTorch CUDA 推理链路，GPU 加速包同时提供 PyTorch、ONNX Runtime CUDA 与 TensorRT。
- 将 YOLO-NAS / SuperGradients 迁移到独立 Python 环境，通过统一配置键或 `YOLONAS_PYTHON` 环境变量接入。
- GUI 打包配置显式收集 CUDA Runtime、cuBLAS 与 cuDNN 二进制依赖。

### Fixed

- 消除主环境中 `onnxruntime` 与 `onnxruntime-gpu` 的双安装冲突，只保留 GPU 运行时。
- 增加 ONNX Runtime DLL 目录初始化与实际 CUDA 推理诊断。
- 重建与 TensorRT 10.13 兼容的 FP16 engine，并增加运行时指纹与诊断验证。
- 修复依赖医生对分发包名、导入模块名和可选生态运行时的映射。
- 修复版本递增脚本未同步更新 `__version_info__` 的问题。

### Verification

- 主环境与独立 YOLO-NAS 环境的 `pip check` 均通过。
- ONNX Runtime CUDA、TensorRT、PyTorch CUDA 与 YOLO-NAS CUDA 实际推理均通过。
- Core 与 GPU 加速 GUI 包的离屏启动、运行时诊断和归档完整性检查均通过。
- 干净 Windows 主机验收仍待完成。

## [1.0.0] - 2026-07-29

首个经过完整项目审查、功能完善、UI 验收、真实后端验证和隔离安装验证的稳定交付版本。

### Added

- 提供基于 PySide6 的桌面视觉中枢，覆盖数据集、训练、验证、推理、跟踪、导出、部署、告警、运维治理和项目健康检查。
- 提供无硬件模拟验收流程，可在缺少相机、PLC、RTSP、MQTT、OPC UA 或边缘设备时验证主要工作流。
- 提供 FastAPI、gRPC、工业协议、通知投递、多站点治理、现场验收和运行时守护能力。
- 提供 ONNX、OpenVINO、TensorRT 等导出与部署路径，以及 YOLO 生态兼容适配层。
- 新增覆盖核心逻辑、GUI 生命周期、子进程清理、安全边界、打包契约和真实后端的自动化测试。

### Changed

- 将大型兼容模块拆分为职责清晰的包、门面、运行时服务和配置对象，保留历史公开导入路径。
- 统一业务参数、路径、阈值、凭据环境变量名和功能开关的配置读取方式。
- 完善 `yolov8-industrial` 打包元数据、可选依赖、资源清单、GUI 入口和隔离安装验证。
- 更新 README，使架构、安装、入口、支持矩阵、无硬件验收和发布证据与当前实现一致。

### Fixed

- 修复训练、推理、视频、导出、部署和项目健康检查中的线程、子进程、句柄与取消生命周期问题。
- 修复缓存反序列化、路径穿越、符号链接、文件完整性、凭据处理和远程访问保护中的安全边界。
- 修复 PySide6 页面在明暗主题、窄窗口、控件密度、状态反馈和关闭流程中的可用性问题。
- 修复配置副本漂移、版本标记不一致、导入副作用、日志编码和构建目录污染问题。

### Verification

- 全量测试：`6615 passed`，无跳过项。
- ONNX、OpenVINO、TensorRT 与部署真实后端集成：`20 passed, 1 warning`。
- 全仓 Ruff 检查通过。
- 项目 Python 源码编译检查通过，共验证 2265 个有效源码文件。
- 最终 wheel 构建、内容审计和独立目录安装验证通过。
- GUI 从已安装 wheel 启动、显示、加载项目健康状态并关闭后，无残留非守护线程或子进程。

### Release Artifact

- 包名：`yolov8-industrial`
- 应用版本：`1.0.0`
- Ultralytics 兼容运行时：`8.4.19`
- wheel：`yolov8_industrial-1.0.0-py3-none-any.whl`
- SHA256：`AE6AC06906CDEEF0A33F720D1A8BD1D584627EB5EC3C6B7A40FB05A463FE0B0B`
