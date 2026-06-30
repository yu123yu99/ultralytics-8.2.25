# YOLO 视觉中枢（Ultralytics 8.4.19 项目增强版）

本项目当前对齐 `Ultralytics 8.4.19` 运行环境，并在此基础上持续扩展为 **YOLO 多家族统一训练 / 验证 / 推理 / 跟踪 / 导出 / 发布 / 运维 GUI 平台**。
当前重点目标是：**在 `YOLOv4` 以上范围内，尽可能统一各家族能力，并通过 GUI 按真实能力开放功能，而不是点了按钮才报错。**

## 1. 项目定位

本项目不仅支持标准 Ultralytics 主线模型，还补充了：

- `YOLOv5 / YOLOv6 / YOLOv7 / YOLOv9` legacy runtime 桥接
- `YOLOv4 / YOLOX / YOLOR / YOLO-NAS / PP-YOLOE` 外部生态 detect 桥接
- 模型验证历史、排行榜、A/B、灰度发布、回滚、运维治理、健康巡检、多站点运维
- GUI 中统一可见的 **YOLO 支持矩阵** 与 **外部生态真实 smoke 证明**

当前项目默认模型目录为：

- [yolov8/weights](yolov8/weights)

当前主配置文件为：

- [config.yaml](config.yaml)

版本与变更记录：

- [CHANGELOG.md](CHANGELOG.md)

## 2. 当前状态结论

截至当前修订，项目已经达到：

- `YOLO26 / YOLO12 / YOLO11 / YOLOv8`：多任务高覆盖支持
- `YOLO10`：detect 强支持
- `YOLOv5 / YOLOv9`：detect 强支持，`classify / segment` 也已经接入深链路
- `YOLOv6 / YOLOv7`：detect 已完整接通；`classify / segment` 改为 **按本机 runtime 分支条件自动接通**
- `YOLOv4 / YOLOX / YOLOR / YOLO-NAS / PP-YOLOE`：detect 生态桥已接通，并已进入 GUI 能力矩阵与 smoke 台账

同时也要如实说明：

- 本项目对 `YOLOv4` 以上模型已经是 **高覆盖支持**
- 但还不能机械地理解成“所有家族、所有任务、所有格式、所有深链路都完全等价”
- GUI 的设计原则是：**能做的放开，不能做的灰置，并明确原因**

### 2.1 2026-06-30 合并后的新增重点

本轮合并把项目从“模型与运维平台”继续推进到更完整的工业缺陷实验闭环：

- 新增 `yolov8 experiment` / `main.py experiment` 工业实验命令，覆盖 MVTec 数据导入、实验 manifest、smoke 执行、错误分析与报告生成。
- 数据集页面新增“工业实验”工作流入口，工业安全页面新增系统 watchdog 面板，方便从 GUI 内直接触达实验与守护能力。
- API 服务改为按需创建 FastAPI app，避免导入时副作用；watchdog daemon、端口清理和健康检查链路同步补强。
- 新增 OCR、异常检测、VLM prompt 模板、共享内存回退、全局状态适配器与缓存边界测试，降低长期运行时的隐藏状态风险。
- 仓库审计与编译检查工具已重写为可复用 CLI，避免依赖临时清单文件，并减少抽象类、协议类和模型权重路径的误报。

## 3. 快速启动

### 3.1 GUI 启动

```powershell
D:\Anaconda3\envs\yolov8_paddle_cu118\python.exe main.py gui
```

### 3.2 训练

```powershell
D:\Anaconda3\envs\yolov8_paddle_cu118\python.exe main.py train
```

### 3.3 验证

```powershell
D:\Anaconda3\envs\yolov8_paddle_cu118\python.exe main.py val
```

### 3.4 推理

```powershell
D:\Anaconda3\envs\yolov8_paddle_cu118\python.exe main.py infer
```

### 3.5 API

```powershell
D:\Anaconda3\envs\yolov8_paddle_cu118\python.exe main.py api
```

### 3.6 工业缺陷实验

```powershell
D:\Anaconda3\envs\yolov8_paddle_cu118\python.exe main.py experiment --help
```

### 3.7 系统诊断与工具

```powershell
D:\Anaconda3\envs\yolov8_paddle_cu118\python.exe main.py system --help
```

## 4. 模型与 Runtime 目录约定

### 4.1 统一模型目录

- 默认模型目录：`yolov8/weights`
- 建议把常用主线模型、导出模型、训练产物统一放在这里
- 外部生态训练产物会尽量被归一化回统一模型库

### 4.2 Legacy runtime 目录

配置位于 `config.yaml -> legacy_runtime`

- `yolov5.root`
- `yolov6.root`
- `yolov7.root`
- `yolov9.root`

默认已使用：

- [legacy_runtimes](legacy_runtimes)

### 4.3 外部生态 runtime 目录

配置位于 `config.yaml -> ecosystem_runtime`

- `yolov4.root`
- `yolox.root`
- `yolor.root`
- `yolo_nas.root`
- `ppyoloe.root`
- `ppyoloe.export_python`

默认目录：

- [ecosystem_runtimes](ecosystem_runtimes)

## 5. YOLOv4 以上模型支持概览

> 说明  
> 1. 下表是**当前工程能力的真实总结**。  
> 2. 最终是否放开，以 GUI 中的支持矩阵和本机 runtime 检测结果为准。  
> 3. 某些家族是“条件接通”：如果本机存在兼容分支布局，GUI 会自动放开；否则继续灰置。

### 5.1 现代 Ultralytics 主线

| 家族 | 任务 | 当前状态 |
|---|---|---|
| YOLO26 | detect / segment / classify / pose / obb | 高覆盖支持 |
| YOLO12 | detect / segment / classify / pose / obb | 高覆盖支持 |
| YOLO11 | detect / segment / classify / pose / obb | 高覆盖支持 |
| YOLOv8 | detect / segment / classify / pose / obb | 高覆盖支持 |
| YOLO10 | detect | detect 强支持 |

现代主线当前已经统一支持到主业务链：

- 训练
- 验证
- 推理
- 跟踪（分类默认不放开）
- 导出
- 报告
- 排行
- A/B
- 发布

### 5.2 Legacy 家族

| 家族 | detect | classify | segment | 说明 |
|---|---|---|---|---|
| YOLOv5 | 已完整接通 | 已接通 | 已接通 | `segment track` 已接通 |
| YOLOv6 | 已完整接通 | 条件接通 | 条件接通 | 需要本机存在兼容 `cls/classify` 或 `yolov6-seg` 分支布局 |
| YOLOv7 | 已完整接通 | 条件接通 | 条件接通 | 需要本机存在兼容 `u7/cls`、`mask` 或 `u7/seg` 分支布局 |
| YOLOv9 | 已完整接通 | 已接通 | 已接通 | `segment track` 已接通 |

当前这台机器上的实际情况：

- `YOLOv6 detect export`：已接通
- `YOLOv7 detect export`：已接通
- `YOLOv6 classify / segment`：如果本机 runtime 没有对应分支，会继续诚实灰置
- `YOLOv7 classify / segment`：如果本机 runtime 没有对应分支，也会继续诚实灰置

### 5.3 YOLOv4 以上外部 detect 生态

| 家族 | train | validate | predict | track | export | 备注 |
|---|---|---|---|---|---|---|
| YOLOv4 | 支持 | 支持 | 支持 | 支持 | 支持 | 导出优先 `native_bundle` |
| YOLOX | 支持 | 支持 | 支持 | 支持 | 支持 | 已接统一桥 |
| YOLOR | 支持 | 支持 | 支持 | 支持 | 支持 | 已接统一桥 |
| YOLO-NAS | 支持 | 支持 | 支持 | 支持 | 支持 | 已有真实 smoke |
| PP-YOLOE | 支持 | 支持 | 支持 | 支持 | 支持 | Windows 下建议优先 `native_bundle` |

## 6. PP-YOLOE 导出说明

`PP-YOLOE` 当前已经进入 GUI 导出主链，但 Windows 下请注意：

- **最稳路径**：`native_bundle`
- **可选路径**：`onnx`
- `onnx` 路径仍可能受到 `paddle2onnx` 与 `paddle` 的 ABI 兼容性影响

因此项目当前的处理方式是：

- 若 `onnx` 不可用，GUI 会自动回退到可用的导出格式
- 不会把“理论支持但本机不可用”的格式伪装成可点状态

## 7. GUI 中哪些页面已经接入支持矩阵

当前支持矩阵已经接入这些主业务页：

- 设置页
- 健康中心
- 模型库
- 验证页
- 模型发布联动页
- 训练页
- 增量训练页
- 跟踪页
- 导出页
- 比较评估页
- MLOps 页
- 多站点效果对比页
- 生产驾驶舱
- 批量任务中心
- 批量报告页
- 健康趋势页
- 多站点拓扑页
- 运行守护页
- 运维闭环页

也就是说，当前项目已经不是“点了再报错”，而是：

- **先在页面里显示当前模型家族/任务的可用能力**
- **不支持的能力直接灰置**
- **必要时显示原因**

## 8. 真实 smoke 证明

项目不只做“静态支持矩阵”，还补了真实 smoke 证明：

- legacy 导出 smoke
- legacy 跟踪 smoke
- 外部生态 detect 能力 smoke
- 外部生态 `predict / track / export` 能力台账

这些证明目前已经接到：

- 健康中心
- 模型库

因此可以直接看到某个外部家族当前到底是：

- 真跑通过
- 条件满足才可用
- 还是继续灰置

## 9. 当前已知边界

项目已经很强，但仍然需要诚实说明这些边界：

1. `YOLOv6 / YOLOv7 classify / segment`
   - 现在是 **runtime 条件接通**
   - 没有兼容分支时不会强行伪装支持

2. `PP-YOLOE onnx`
   - Windows 下不保证总是和现代 Ultralytics 主线一样稳定
   - 推荐优先 `native_bundle`

3. 外部生态整体仍然是 **detect 优先**
   - 它们不是 `YOLO26 / YOLO12 / YOLO11 / YOLOv8` 这种多任务全覆盖家族

## 10. 推荐使用方式

如果你的目标是稳定高效地在 GUI 里完成训练、验证、推理、导出和发布，推荐优先顺序如下：

### 第一优先级

- `YOLO26`
- `YOLO12`
- `YOLO11`
- `YOLOv8`

这些家族最适合：

- 多任务训练
- 验证与报告
- 模型库管理
- A/B
- 发布联动

### 第二优先级

- `YOLOv5`
- `YOLOv9`

适合：

- legacy detect 主链
- legacy classify / segment 的统一接入
- 老项目迁移

### 第三优先级

- `YOLOv6`
- `YOLOv7`

适合：

- detect 主链
- 已经具备对应 `cls/seg` 分支 runtime 的场景

### 第四优先级

- `YOLOv4`
- `YOLOX`
- `YOLOR`
- `YOLO-NAS`
- `PP-YOLOE`

适合：

- detect 外部生态桥接
- 需要保留原家族训练验证能力的场景

## 11. 当前回归状态

截至本 README 更新时，项目最新验证结果为：

```text
本地全量 pytest：1987 passed, 6 warnings
目标回归套件：42 passed, 1 warning
合并后 main 远端 CI：Static Import Safety / Focused Smoke Tests 均通过
```

这说明当前支持矩阵、GUI 能力门禁、工业实验闭环、API/watchdog 加固和 VLM/插件边界已经过本轮验证。

## 12. 结论

如果只看 `YOLOv4` 以上模型，当前项目可以概括成：

- **现代主线：高覆盖支持**
- **YOLOv5 / YOLOv9：高覆盖支持**
- **YOLOv6 / YOLOv7：detect 完整、非 detect 条件接通**
- **YOLOv4 以上外部 detect 生态：统一桥已打通**
- **GUI：主操作链已大范围接入支持矩阵与真实 smoke 证明**

最准确的一句话是：

> 本项目已经很好地支持了 `YOLOv4` 以上的大部分主流 YOLO 模型和主操作链，  
> 但仍然坚持“按真实能力开放”，不会把本机条件不满足的链路伪装成已完全支持。
