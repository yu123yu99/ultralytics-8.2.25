# 更新日志

本文件记录项目级功能、修复、验证与发布相关变更。

版本来源说明：

- 应用语义版本由 [yolov8/version.py](yolov8/version.py) 维护。
- Ultralytics 兼容运行版本由 [config.yaml](config.yaml) 与 [yolov8/cli.py](yolov8/cli.py) 标记。
- 维护者可使用 `python scripts/bump_version.py [major|minor|patch] --no-git` 生成正式版本条目。

## [Unreleased]

### Added

- 新增工业缺陷实验闭环：MVTec 数据导入、实验 manifest、smoke 执行、错误分析、报告生成与 `main.py experiment` 命令入口。
- GUI 数据集页面新增工业实验工作流入口，工业安全页面新增系统 watchdog 面板。
- 新增 OCR 插件、异常检测插件、VLM prompt 模板、在线校准、系统画像工具和设备解析工具。
- 新增 API/watchdog、工业实验、插件、VLM、仓库审计、CLI system 子命令和配置文本债务守卫等自动化测试。

### Changed

- API 服务改为按需创建 FastAPI app，减少导入时副作用，并让测试和嵌入式调用可以隔离配置。
- `dev_tools/check_compile.py` 改为基于项目 Python 源文件迭代器的可复用 CLI，不再依赖临时清单文件。
- `support/tools/repo_audit.py` 改为 BOM 安全读取，并通过 AST/tokenize 降低协议类、抽象类、模型权重路径和 re-raise 的误报。
- CI workflow 升级到 Node 24 兼容的 `actions/checkout@v7` 与 `actions/setup-python@v6`。

### Fixed

- watchdog daemon 端口清理改为从健康检查 URL 推导端口，避免硬编码端口。
- VLM 共享内存缓冲区无效时改为安全回退，MockBackend 加载状态更明确。
- GUI 首页空状态、滚动区域和网格最小尺寸补强，降低窗口缩放时的布局重叠风险。
- 训练停止逻辑会继续转发到模型 stop hook，避免外层状态与底层训练任务脱节。

### Verification

- 本地全量 pytest：`1987 passed, 6 warnings`。
- 目标回归套件：`42 passed, 1 warning`。
- 合并后 main 远端 CI：`Static Import Safety` 与 `Focused Smoke Tests` 均通过。
