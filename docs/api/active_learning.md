# 主动学习系统 API 文档

## 概述

主动学习系统通过智能选择最有价值的样本进行标注，最大化标注效率，减少人工成本。

---

## 模块导入

```python
from yolov8.utils.ai.active_learning_system import (
    ActiveLearningSystem,
    SamplingStrategy,
    Sample
)
```

---

## SamplingStrategy (采样策略枚举)

```python
class SamplingStrategy(Enum):
    UNCERTAINTY = "uncertainty"  # 不确定性采样
    MARGIN = "margin"            # 边界采样
    ENTROPY = "entropy"          # 熵采样
    RANDOM = "random"            # 随机采样
    DIVERSE = "diverse"          # 多样性采样
```

---

## Sample (样本数据结构)

```python
@dataclass
class Sample:
    image_path: str                            # 图像路径
    features: Optional[np.ndarray] = None      # 特征向量
    prediction: Optional[np.ndarray] = None    # 预测概率
    confidence: float = 0.0                    # 置信度
    uncertainty: float = 0.0                   # 不确定性
    margin: float = 0.0                        # 边界值
    entropy: float = 0.0                       # 熵
    label: Optional[int] = None                # 标签
    metadata: Optional[Dict] = None            # 元数据
```

---

## ActiveLearningSystem (主动学习系统)

### 类定义

```python
class ActiveLearningSystem:
    def __init__(
        self,
        model,                              # 训练模型
        initial_labeled_data,               # 初始有标签数据加载器
        unlabeled_pool,                     # 未标注数据池（路径列表）
        strategy: SamplingStrategy = SamplingStrategy.UNCERTAINTY,
        budget_per_round: int = 100         # 每轮标注预算
    )
```

---

### 方法

#### 1. compute_uncertainty()

计算样本的不确定性指标。

```python
def compute_uncertainty(
    self, 
    samples: List[Sample], 
    device='cpu'
) -> List[Sample]
```

**参数**:
- `samples`: 样本列表
- `device`: 计算设备

**返回**: 更新不确定性指标后的样本列表

**计算指标**:
- `confidence`: 最大预测概率
- `uncertainty`: 1 - confidence
- `margin`: Top-1和Top-2概率之差
- `entropy`: 信息熵 -Σ(p·log(p))

**示例**:
```python
al_system = ActiveLearningSystem(model, labeled_data, unlabeled_pool)

samples = [Sample(image_path=path) for path in image_paths]
updated_samples = al_system.compute_uncertainty(samples, device='cuda')

for sample in updated_samples:
    print(f\"{sample.image_path}: uncertainty={sample.uncertainty:.4f}\")
```

---

#### 2. select_samples()

根据策略选择要标注的样本。

```python
def select_samples(
    self, 
    samples: List[Sample]
) -> List[Sample]
```

**参数**:
- `samples`: 候选样本列表

**返回**: 选中的前`budget_per_round`个样本

**策略说明**:
- **UNCERTAINTY**: 选择不确定性最高的样本
- **MARGIN**: 选择边界最小的样本（最接近决策边界）
- **ENTROPY**: 选择熵最大的样本
- **RANDOM**: 随机选择
- **DIVERSE**: 基于K-means聚类的多样性选择

**示例**:
```python
# 不确定性采样
al_system = ActiveLearningSystem(
    model, labeled_data, unlabeled_pool,
    strategy=SamplingStrategy.UNCERTAINTY,
    budget_per_round=50
)

samples = al_system.compute_uncertainty(candidate_samples)
selected = al_system.select_samples(samples)

print(f\"选中{len(selected)}个最不确定的样本\")
```

---

#### 3. request_labels()

请求样本标注。

```python
def request_labels(
    self, 
    samples: List[Sample], 
    labeling_func: Optional[Callable] = None
) -> List[Sample]
```

**参数**:
- `samples`: 待标注样本
- `labeling_func`: 标注函数（若为None则需人工标注）

**返回**: 标注后的样本

**示例**:
```python
# 自动标注（用于测试）
def auto_labeling(image_path):
    # 这里可以调用外部API或模拟标注
    return predict_label(image_path)

labeled = al_system.request_labels(selected_samples, labeling_func=auto_labeling)

# 人工标注
labeled = al_system.request_labels(selected_samples)
# 需要人工为每个样本设置sample.label
```

---

#### 4. add_to_labeled_pool()

将新标注的样本添加到有标签数据池。

```python
def add_to_labeled_pool(
    self, 
    samples: List[Sample]
)
```

**示例**:
```python
# 标注完成后添加到训练集
al_system.add_to_labeled_pool(labeled_samples)
print(f\"已添加{len(labeled_samples)}个样本到训练集\")
```

---

####5. retrain_model()

使用扩展后的标注数据增量训练模型。

```python
def retrain_model(
    self, 
    epochs: int = 5, 
    learning_rate: float = 0.001
)
```

**参数**:
- `epochs`: 训练轮数
- `learning_rate`: 学习率

**示例**:
```python
# 增量训练
al_system.retrain_model(epochs=10, learning_rate=0.0001)
```

---

#### 6. run_active_learning_round()

执行一轮完整的主动学习流程。

```python
def run_active_learning_round(
    self,
    labeling_func: Optional[Callable] = None,
    retrain: bool = True,
    device='cpu'
)
```

**流程**:
1. 从未标注池采样候选样本
2. 计算不确定性指标
3. 选择样本进行标注
4. 请求标注
5. 添加到标注池
6. 更新未标注池
7. 重新训练模型（可选）

**示例**:
```python
al_system = ActiveLearningSystem(model, labeled_data, unlabeled_pool)

# 运行10轮主动学习
for round_num in range(10):
    al_system.run_active_learning_round(
        labeling_func=auto_labeling,
        retrain=True,
        device='cuda'
    )
    
    stats = al_system.get_statistics()
    print(f\"第{round_num+1}轮: 已标注{stats['total_labeled']}, 剩余{stats['remaining_unlabeled']}\")
```

---

#### 7. get_statistics()

获取统计信息。

```python
def get_statistics(self) -> Dict
```

**返回字段**:
- `total_rounds`: 总轮次
- `total_labeled`: 总标注样本数
- `remaining_unlabeled`: 剩余未标注样本数
- `strategy`: 采样策略
- `budget_per_round`: 每轮预算

**示例**:
```python
stats = al_system.get_statistics()
print(f\"统计信息: {stats}\")
```

---

## 完整使用示例

### 示例1: 不确定性采样

```python
import torch
from torch.utils.data import DataLoader
from yolov8.utils.ai.active_learning_system import (
    ActiveLearningSystem,
    SamplingStrategy,
    Sample
)

# 1. 准备数据
labeled_dataset = YourDataset(labeled_images)
labeled_loader = DataLoader(labeled_dataset, batch_size=16)
unlabeled_paths = ['/path/to/img1.jpg', '/path/to/img2.jpg', ...]

# 2. 创建主动学习系统
al_system = ActiveLearningSystem(
    model=your_model,
    initial_labeled_data=labeled_loader,
    unlabeled_pool=unlabeled_paths,
    strategy=SamplingStrategy.UNCERTAINTY,
    budget_per_round=100  # 每轮标注100张
)

# 3. 定义标注函数
def labeling_function(image_path):
    # 调用外部标注平台API或人工标注工具
    label = call_labeling_api(image_path)
    return label

# 4. 运行主动学习
for i in range(20):  # 20轮
    al_system.run_active_learning_round(
        labeling_func=labeling_function,
        retrain=True,
        device='cuda'
    )
    
    # 获取统计
    stats = al_system.get_statistics()
    print(f\"\\n第{i+1}轮完成:\")
    print(f\"  已标注: {stats['total_labeled']}\")
    print(f\"  剩余: {stats['remaining_unlabeled']}\")

# 5. 保存标注历史
al_system.save_history('labeling_history.json')
```

---

### 示例2: 对比不同采样策略

```python
from yolov8.utils.ai.active_learning_system import ActiveLearningSystem, SamplingStrategy

strategies = [
    SamplingStrategy.UNCERTAINTY,
    SamplingStrategy.MARGIN,
    SamplingStrategy.ENTROPY,
    SamplingStrategy.DIVERSE,
    SamplingStrategy.RANDOM
]

results = {}

for strategy in strategies:
    print(f\"\\n测试策略: {strategy.value}\")
    
    al_system = ActiveLearningSystem(
        model=model.clone(),  # 每个策略使用独立模型
        initial_labeled_data=labeled_data,
        unlabeled_pool=unlabeled_pool.copy(),
        strategy=strategy,
        budget_per_round=50
    )
    
    # 运行5轮
    for _ in range(5):
        al_system.run_active_learning_round(
            labeling_func=auto_labeling,
            retrain=True
        )
    
    # 评估性能
    accuracy = evaluate_model(al_system.model, test_data)
    results[strategy.value] = accuracy
    print(f\"  最终准确率: {accuracy:.4f}\")

# 对比结果
print(\"\\n策略对比:\")
for strategy, acc in sorted(results.items(), key=lambda x: x[1], reverse=True):
    print(f\"  {strategy}: {acc:.4f}\")
```

---

### 示例3: 多样性采样

```python
from yolov8.utils.ai.active_learning_system import ActiveLearningSystem, SamplingStrategy

# 多样性采样适合类别不平衡的场景
al_system = ActiveLearningSystem(
    model=model,
    initial_labeled_data=labeled_data,
    unlabeled_pool=unlabeled_paths,
    strategy=SamplingStrategy.DIVERSE,  # 使用K-means聚类
    budget_per_round=100
)

# 候选样本
candidates = [Sample(path) for path in unlabeled_paths[:1000]]

# 计算特征（可以使用模型的中间层特征）
model.eval()
for sample in candidates:
    img = load_image(sample.image_path)
    with torch.no_grad():
        features = model.extract_features(img)  # 提取特征向量
        sample.features = features.cpu().numpy()

# 多样性选择
selected = al_system.select_samples(candidates)

# 验证选中样本的多样性
print(f\"选中{len(selected)}个多样化样本\")
```

---

### 示例4: 自定义不确定性指标

```python
import numpy as np

class CustomActiveLearningSystem(ActiveLearningSystem):
    \"\"\"扩展主动学习系统，添加自定义指标\"\"\"
    
    def compute_custom_metric(self, samples):
        \"\"\"自定义不确定性指标\"\"\"
        for sample in samples:
            if sample.prediction is not None:
                # 例如：使用方差作为不确定性
                sample.uncertainty = np.var(sample.prediction)
        return samples

# 使用自定义系统
custom_al = CustomActiveLearningSystem(
    model, labeled_data, unlabeled_pool,
    strategy=SamplingStrategy.UNCERTAINTY
)

samples = [Sample(path) for path in paths]
samples = custom_al.compute_uncertainty(samples)
samples = custom_al.compute_custom_metric(samples)
selected = custom_al.select_samples(samples)
```

---

## 采样策略详解

### 1. 不确定性采样 (UNCERTAINTY)

**原理**: 选择模型预测最不确定的样本  
**公式**: `uncertainty = 1 - max(p₁, p₂, ..., pₙ)`  
**适用场景**: 通用场景，特别是分类任务

```python
# 不确定性最高的样本
sample.uncertainty = 1 - max(sample.prediction)
```

---

### 2. 边界采样 (MARGIN)

**原理**: 选择最接近决策边界的样本（Top-2概率差最小）  
**公式**: `margin = p₁ - p₂`（p₁和p₂是Top-2概率）  
**适用场景**: 二分类或关注决策边界的场景

```python
sorted_probs = np.sort(sample.prediction)[::-1]
sample.margin = sorted_probs[0] - sorted_probs[1]
```

---

### 3. 熵采样 (ENTROPY)

**原理**: 选择预测熵最大的样本  
**公式**: `entropy = -Σ(pᵢ · log(pᵢ))`  
**适用场景**: 多分类任务，需要考虑所有类别的不确定性

```python
sample.entropy = -np.sum(sample.prediction * np.log(sample.prediction + 1e-10))
```

---

### 4. 多样性采样 (DIVERSE)

**原理**: 基于K-means聚类，确保选择的样本覆盖不同的数据分布  
**适用场景**: 类别不平衡、需要覆盖多样化场景

```python
# 使用特征向量进行聚类
from sklearn.cluster import KMeans
kmeans = KMeans(n_clusters=budget)
clusters = kmeans.fit_predict(features)
# 从每个聚类选择最接近中心的样本
```

---

### 5. 随机采样 (RANDOM)

**原理**: 随机选择样本（基线对比）  
**适用场景**: 作为其他策略的对照实验

---

## 性能优化建议

1. **批量计算**: 一次计算多个样本的不确定性
   ```python
   with torch.no_grad():
       predictions = model(batch_images)
   ```

2. **特征缓存**: 预先计算并缓存特征向量
   ```python
   feature_cache = {path: extract_features(path) for path in unlabeled_paths}
   ```

3. **并行处理**: 使用多进程加载图像
   ```python
   from multiprocessing import Pool
   with Pool(8) as p:
       features = p.map(extract_features, image_paths)
   ```

4. **增量更新**: 只重训练受影响的层
   ```python
   # 冻结前面的层，只训练最后几层
   for param in model.parameters():
       param.requires_grad = False
   for param in model.fc.parameters():
       param.requires_grad = True
   ```

---

## 注意事项

1. **类别平衡**: 使用多样性采样避免选择单一类别的样本
2. **标注质量**: 人工标注时保证质量优于数量
3. **停止条件**: 设置性能阈值或标注预算上限
4. **模型更新**: 定期重新训练模型以利用新标注数据
5. **特征提取**: 使用预训练模型的中间层特征提高选择质量

---

## 错误处理

```python
try:
    al_system = ActiveLearningSystem(model, labeled_data, unlabeled_pool)
    al_system.run_active_learning_round()
except ValueError as e:
    print(f\"配置错误: {e}\")
except RuntimeError as e:
    print(f\"运行时错误: {e}\")
except FileNotFoundError as e:
    print(f\"文件不存在: {e}\")
```
