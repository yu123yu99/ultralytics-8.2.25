# 注意力机制组合使用指南

本系统支持三种注意力机制组合方式，并且可以自由设置注意力机制的挂载位置。

## 三种组合方式

### 1. 串行堆叠（Serial Stacking）

**原理**：将不同的注意力模块按顺序排列，前一个模块的输出作为下一个模块的输入。

**特点**：
- 类似 CBAM 的设计，先通过通道注意力筛选"看什么"，再通过空间注意力确定"在哪看"
- 每个注意力模块依次处理特征图
- 适合需要逐步细化的特征提取

**配置示例**：
```yaml
model:
  attention:
    modules: [se, cbam, ca]
    combination_type: serial
```

**执行流程**：
```
输入 → SE → CBAM → CA → 输出
```

### 2. 并行组合（Parallel Combination）

**原理**：将输入特征图同时送入多个不同的注意力分支，最后进行特征融合。

**特点**：
- 类似 YOLO11 中的 C2PSA 模块设计
- 同时运行多个注意力分支，最后合并输出
- 可以捕获不同类型的特征信息
- 支持两种融合方式：相加（add）或拼接（concat）

**配置示例**：
```yaml
model:
  attention:
    modules: [eca, gam, triplet]
    combination_type: parallel
    fusion: add  # 或 concat
```

**执行流程（add模式）**：
```
输入 → ECA ─┐
输入 → GAM ─┼→ 相加 → 输出
输入 → Triplet ─┘
```

**执行流程（concat模式）**：
```
输入 → ECA ─┐
输入 → GAM ─┼→ 拼接 → 1x1卷积融合 → 输出
输入 → Triplet ─┘
```

### 3. 嵌套集成（Nested Integration）

**原理**：在一个大的注意力模块内部嵌入另一种注意力机制。

**特点**：
- 类似 ODConv（全维动态卷积）的设计
- 外层注意力处理整体特征，内层注意力处理细节
- 需要恰好2个注意力模块
- 适合需要多层次特征交互的场景

**配置示例**：
```yaml
model:
  attention:
    modules: [cbam, eca]
    combination_type: nested
```

**执行流程**：
```
输入 → CBAM（外层）→ ECA（内层）→ 输出
```

## 配置方式

### 方式1：单独模式（简单列表，使用默认位置）

每个注意力机制独立挂载到不同的层，使用默认位置：

```yaml
model:
  attention:
    - se
    - cbam
    - ca
```

### 方式2：单独模式（带自定义位置）

每个注意力机制可以指定自定义的挂载位置：

```yaml
model:
  attention:
    - name: se
      layers: [2, 4, 6]      # 自定义层索引
    - name: cbam
      layers: [6, 8, 10]     # 自定义层索引
    - name: ca
      layers: [8, 10, 12]    # 自定义层索引
```

**层索引格式支持：**
- 列表格式：`[2, 4, 6]`
- 范围格式：`"2-6"` 表示 `[2, 3, 4, 5, 6]`
- 字符串格式：`"2,4,6"`

### 方式3：组合模式（带自定义位置）

将多个注意力机制组合使用，并指定挂载位置：

```yaml
model:
  attention:
    modules: [se, cbam, ca]      # 要组合的注意力机制
    combination_type: serial     # 组合类型
    layers: [4, 6, 8]            # 自定义挂载位置（可选）
    fusion: add                  # 仅用于parallel模式
```

## 组合类型选择建议

### 串行堆叠（Serial）
- **适用场景**：需要逐步细化特征
- **推荐组合**：
  - `[se, cbam]` - 先通道后空间
  - `[eca, gam]` - 先高效通道后全局
  - `[ca, triplet]` - 先坐标后三重

### 并行组合（Parallel）
- **适用场景**：需要同时捕获多种特征
- **推荐组合**：
  - `[eca, simam]` - 高效通道 + 无参数注意力
  - `[gam, ema]` - 全局 + 多尺度
  - `[cbam, triplet]` - 通道空间 + 三重
- **融合方式**：
  - `add`: 计算效率高，适合相似维度的注意力
  - `concat`: 信息保留更完整，但需要额外计算

### 嵌套集成（Nested）
- **适用场景**：需要多层次特征交互
- **推荐组合**：
  - `[cbam, eca]` - CBAM外层，ECA内层
  - `[gam, se]` - GAM外层，SE内层
  - `[ema, ca]` - EMA外层，CA内层

## 完整配置示例

### 示例1：串行堆叠
```yaml
model:
  attention:
    modules: [se, cbam]
    combination_type: serial
```

### 示例2：并行组合（相加）
```yaml
model:
  attention:
    modules: [eca, gam]
    combination_type: parallel
    fusion: add
```

### 示例3：并行组合（拼接）
```yaml
model:
  attention:
    modules: [eca, gam, triplet]
    combination_type: parallel
    fusion: concat
```

### 示例4：嵌套集成
```yaml
model:
  attention:
    modules: [cbam, eca]
    combination_type: nested
```

## 层位置配置说明

### 默认位置

每个注意力机制都有默认的挂载位置：

| 注意力机制 | 默认位置 |
|-----------|---------|
| SE | [2, 4, 6] |
| CBAM | [6, 8, 10] |
| CA | [8, 10, 12] |
| ECA | [3, 5, 7] |
| SimAM | [4, 6, 8] |
| EMA | [5, 7, 9] |
| GAM | [6, 8, 10] |
| BAM | [4, 6, 8] |
| Triplet | [5, 7, 9] |
| NAM | [3, 5, 7] |
| Shuffle | [4, 6, 8] |
| PSA | [6, 8, 10] |
| SKNet | [5, 7, 9] |
| FcaNet | [6, 8, 10] |
| Non-local | [7, 9, 11] |
| CrissCross | [7, 9, 11] |

### 层索引格式

支持三种格式：

1. **列表格式**（推荐）：
   ```yaml
   layers: [2, 4, 6]
   ```

2. **范围格式**：
   ```yaml
   layers: "2-6"  # 等同于 [2, 3, 4, 5, 6]
   ```

3. **字符串格式**：
   ```yaml
   layers: "2,4,6"
   ```

### 位置选择建议

- **浅层（0-4）**：适合捕获细节特征，如边缘、纹理
- **中层（4-8）**：适合捕获中等尺度特征，如形状、部分
- **深层（8-12）**：适合捕获高级语义特征，如对象、场景

## 注意事项

1. **嵌套模式**：需要恰好2个注意力模块，如果提供多个，将使用前两个
2. **并行模式**：所有注意力模块的输出通道数应该相同
3. **层索引范围**：确保指定的层索引不超过模型的backbone层数
4. **性能考虑**：
   - 串行：计算时间 = 各模块时间之和
   - 并行：计算时间 = 最长模块时间（add模式）或更长（concat模式）
   - 嵌套：计算时间 = 外层时间 + 内层时间
5. **内存占用**：并行模式（concat）会占用更多内存
6. **位置选择**：不同位置会影响特征提取效果，建议根据任务特点调整

## 实验建议

1. 先尝试串行模式，通常效果稳定
2. 如果需要捕获多种特征，尝试并行模式
3. 对于复杂场景，可以尝试嵌套模式
4. 根据实际效果调整组合方式和模块选择
