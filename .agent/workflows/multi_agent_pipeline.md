---
description: 多智能体协作主流水线 V2.5 — 统一采集观测、Schema 演进与环境隔离
---

# 多智能体协作主流水线 V2.5 (Observable & Evolvable Orchestration)

## 概述

本工作流进入 **V2.5 “全链路可观测与演进”阶段**。系统不仅具备自治与容灾能力，还构建了透明的监控面板（Observability）与平滑的配置架构升级路径（Schema Evolution），确保系统在数月、数年的运行中不因软件环境漂移而崩溃。

```mermaid
graph TD
    A[Architect] -->|1.Schema版本定义| B{Config Manager V2}
    B -->|向下兼容性检查| C[Legacy Configs]
    D[All Agents] -->|2.标准日志流| E[Central Event Store]
    E -->|可视化| F[Operator Dashboard]
    G[Profiler Agent] -->|3.环境足迹审计| H[Dependency Sandbox]
    H -->|版本冲突警告| I[Inference Engine]
    J[Doc Maintainer] -->|4.自动迁移脚本| B
```

---

## V2.5 终极演进机制

### 1. 统一事件追踪 (Global Event Tracing)
- **规则**：严禁 Agent 仅在控制台输出日志。
- **机制**：
    - 所有 Agent 必须调用 `utils.common.event_bus` 接口，将任务 ID (TaskID)、操作类型、资源消耗和执行结果发送至 `logs/events.jsonl`。
    - **透明化**：用户（Operator）可以通过统一 Dashboard 实时查看到 13 个智能体的接力状态，彻底消除“后台黑盒”焦虑。

### 2. 配置 Schema 迁移协议 (Schema Versioning & Migration)
- **规则**：严禁直接改变 `config.yaml` 的节点结构而不提供回退/迁移路径。
- **机制**：
    - 在 `config.yaml` 中新增 `schema_version` 字段。
    - 当 `Architect` 决定重构配置节点（如将 `inference.conf` 改为 `inference.thresholds.conf`）时，必须随附一个 `yolov8/utils/migrations/vX_to_vY.py` 脚本，由 `Doc Maintainer` 执行原子级迁移。

### 3. 环境足迹验证 (Environment Footprint Validation)
- **规则**：Agent 必须具备对本地库（Library）版本的“环境敏感性”。
- **机制**：
    - 在执行前，`Profiler` 必须核对当前 Python 环境的 `Pip Freeze` 足迹与 `requirements.txt` 的兼容性分数。
    - **脆性防御**：如果发现显存驱动 (CUDA) 或 TensorRT 版本在自动更新后发生了不兼容偏移，系统必须自动触发“环境降级模式”，切换至纯 CPU/ONNX 运行。

---

## 协作规范 V2.5

1. **版本锁定协议**：在 `deployed_models/` 中的每个模型，必须在元数据中锁定其对应的 `schema_version`，防止旧代码读取新配置。
2. **观测优先级**：所有 Agent 在发生状态变更（如 Training Start）后的 50ms 内，必须上报事件，否则视为“进程僵死”。
3. **元数据持久化**：所有的 `HITL` 拒绝动作和 `Arbitration` 判决结果，必须作为“长周期记忆”存入 `knowledge/incidents/`，供 `AutoML` 在未来训练中避坑。

---

## 运维管理命令 (V2.5)

```bash
# 查看全智能体实时协作看板
/multi_agent_pipeline --dashboard

# 检查/执行配置架构迁移
/multi_agent_pipeline --migrate-schema
```
