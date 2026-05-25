# 联邦学习系统 API 文档

## 概述

联邦学习系统允许多个客户端在不共享原始数据的情况下协同训练模型，保护数据隐私的同时提升模型性能。

---

## 模块导入

```python
from yolov8.core.experimental.federated.federated_client import FederatedClient
from yolov8.core.experimental.federated.federated_server import FederatedServer
```

---

## FederatedClient (联邦学习客户端)

### 类定义

```python
class FederatedClient:
    def __init__(self, model_path: str, privacy_epsilon: float = 0.1)
```

#### 参数
- `model_path` (str): 本地模型权重文件路径
- `privacy_epsilon` (float, 默认=0.1): 差分隐私系数，值越小隐私保护越强，但梯度噪声越大

---

### 方法

#### 1. extract_gradients()

提取参数梯度（权重差值）并注入差分隐私噪声。

```python
def extract_gradients(
    self, 
    old_state_dict: Dict[str, torch.Tensor], 
    new_state_dict: Dict[str, torch.Tensor]
) -> Dict[str, torch.Tensor]
```

**参数**:
- `old_state_dict`: 训练前的模型状态字典
- `new_state_dict`: 训练后的模型状态字典

**返回**: 包含差分隐私噪声的梯度字典

**示例**:
```python
client = FederatedClient('local_model.pt', privacy_epsilon=0.1)

# 保存训练前状态
model = load_model('local_model.pt')
old_state = model.state_dict()

# 本地训练
train_model(model, local_data)

# 提取带噪声的梯度
new_state = model.state_dict()
gradients = client.extract_gradients(old_state, new_state)
```

---

#### 2. train_local_epoch()

执行一轮本地训练。

```python
def train_local_epoch(
    self, 
    train_loader, 
    model, 
    criterion, 
    optimizer, 
    device='cpu'
) -> Tuple[float, float]
```

**参数**:
- `train_loader`: PyTorch DataLoader对象
- `model`: 训练模型
- `criterion`: 损失函数
- `optimizer`: 优化器
- `device`: 训练设备 ('cpu' 或 'cuda')

**返回**: `(平均损失, 准确率)`

**示例**:
```python
import torch
from torch.utils.data import DataLoader

client = FederatedClient('model.pt')
model = YourModel()
criterion = torch.nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

loss, acc = client.train_local_epoch(
    train_loader=train_loader,
    model=model,
    criterion=criterion,
    optimizer=optimizer,
    device='cuda'
)

print(f\"训练损失: {loss:.4f}, 准确率: {acc:.2f}%\")
```

---

#### 3. apply_global_update()

将全局聚合后的梯度应用到本地模型。

```python
def apply_global_update(
    self, 
    global_gradients: Dict[str, torch.Tensor], 
    learning_rate: float = 0.1
) -> bool
```

**参数**:
- `global_gradients`: 服务器聚合的全局梯度
- `learning_rate`: 更新学习率

**返回**: 更新是否成功

**示例**:
```python
client = FederatedClient('model.pt')
global_gradients = server.get_aggregated_gradients()

success = client.apply_global_update(global_gradients, learning_rate=0.1)
if success:
    print(\"全局更新应用成功\")
```

---

#### 4. prepare_update_package()

准备发送给服务器的更新包。

```python
def prepare_update_package(
    self, 
    old_state_dict: Dict[str, torch.Tensor],
    new_state_dict: Dict[str, torch.Tensor],
    num_samples: int
) -> Dict[str, Any]
```

**参数**:
- `old_state_dict`: 训练前状态
- `new_state_dict`: 训练后状态
- `num_samples`: 本地训练样本数

**返回**: 包含梯度、样本数、指纹和epsilon的字典

**示例**:
```python
client = FederatedClient('model.pt')

update_package = client.prepare_update_package(
    old_state_dict=old_state,
    new_state_dict=new_state,
    num_samples=1000
)

# 发送给服务器
server.receive_client_update(client_id=1, update_package=update_package)
```

---

#### 5. get_model_fingerprint()

获取当前模型权重的SHA256指纹。

```python
def get_model_fingerprint(self) -> str
```

**返回**: 64字符的十六进制hash值

**示例**:
```python
client = FederatedClient('model.pt')
fingerprint = client.get_model_fingerprint()
print(f\"模型指纹: {fingerprint}\")
```

---

## FederatedServer (联邦学习服务器)

### 类定义

```python
class FederatedServer:
    def __init__(
        self, 
        global_model_path: str, 
        num_clients: int = 10,
        aggregation_method: str = 'fedavg'
    )
```

#### 参数
- `global_model_path` (str): 全局模型路径
- `num_clients` (int, 默认=10): 客户端数量
- `aggregation_method` (str, 默认='fedavg'): 聚合方法
  - `'fedavg'`: 联邦平均算法
  - `'weighted'`: 加权聚合

---

### 方法

#### 1. receive_client_update()

接收客户端的模型更新。

```python
def receive_client_update(
    self, 
    client_id: int, 
    update_package: Dict[str, Any]
)
```

**参数**:
- `client_id`: 客户端ID
- `update_package`: 客户端准备的更新包

**示例**:
```python
server = FederatedServer('global_model.pt', num_clients=5)

# 接收客户端更新
server.receive_client_update(
    client_id=1,
    update_package={
        'gradients': gradients_dict,
        'num_samples': 1000,
        'fingerprint': 'abc123...',
        'epsilon': 0.1
    }
)
```

---

#### 2. aggregate_updates()

聚合所有客户端的更新。

```python
def aggregate_updates(self) -> Dict[str, torch.Tensor]
```

**返回**: 聚合后的全局梯度

**示例**:
```python
server = FederatedServer('global_model.pt')

# 接收多个客户端更新
for i in range(5):
    server.receive_client_update(client_id=i, update_package=updates[i])

# 聚合
aggregated = server.aggregate_updates()
```

---

#### 3. run_training_round()

执行一轮完整的联邦训练。

```python
def run_training_round(
    self, 
    learning_rate: float = 1.0
) -> Dict[str, torch.Tensor]
```

**参数**:
- `learning_rate`: 全局学习率

**返回**: 更新后的全局模型状态

**示例**:
```python
server = FederatedServer('global_model.pt', num_clients=10)

# 等待客户端上传更新...
# (假设已收到所有更新)

# 执行训练轮次
global_state = server.run_training_round(learning_rate=0.1)
print(f\"第{server.current_round}轮训练完成\")
```

---

#### 4. get_summary()

获取训练摘要信息。

```python
def get_summary(self) -> Dict[str, Any]
```

**返回**: 包含训练历史和配置的字典

**示例**:
```python
server = FederatedServer('global_model.pt')
summary = server.get_summary()

print(f\"总轮次: {summary['total_rounds']}\")
print(f\"客户端数: {summary['num_clients']}\")
print(f\"聚合方法: {summary['aggregation_method']}\")
```

---

## 完整使用示例

### 示例1: 基础联邦学习流程

```python
import torch
from torch.utils.data import DataLoader
from yolov8.core.experimental.federated import FederatedClient, FederatedServer

# ===== 服务器端 =====
server = FederatedServer(
    global_model_path='global_yolov8.pt',
    num_clients=5,
    aggregation_method='fedavg'
)

# ===== 客户端1 =====
client1 = FederatedClient('client1_model.pt', privacy_epsilon=0.1)

# 加载本地数据
train_loader1 = DataLoader(local_dataset1, batch_size=16)

# 保存训练前状态
model1 = load_model('client1_model.pt')
old_state1 = model1.state_dict()

# 训练1个epoch
loss1, acc1 = client1.train_local_epoch(
    train_loader1, model1, 
    torch.nn.CrossEntropyLoss(), 
    torch.optim.Adam(model1.parameters()),
    device='cuda'
)

# 准备更新包
new_state1 = model1.state_dict()
update1 = client1.prepare_update_package(old_state1, new_state1, len(local_dataset1))

# 发送给服务器
server.receive_client_update(client_id=1, update_package=update1)

# ===== 重复其他客户端... =====

# ===== 服务器聚合 =====
global_state = server.run_training_round(learning_rate=0.1)

# ===== 客户端应用全局更新 =====
global_gradients = server.aggregate_updates()
client1.apply_global_update(global_gradients, learning_rate=0.1)
```

---

### 示例2: 多轮联邦训练

```python
from yolov8.core.experimental.federated import FederatedClient, FederatedServer

# 初始化
server = FederatedServer('global_model.pt', num_clients=10)
clients = [FederatedClient(f'client_{i}.pt') for i in range(10)]

# 运行多轮
for round_num in range(20):
    print(f\"\\n=== 第{round_num+1}轮联邦训练 ===\")
    
    # 每个客户端本地训练
    for i, client in enumerate(clients):
        # 1. 下载全局模型
        global_state = server.get_global_state()
        
        # 2. 本地训练
        model = init_model()
        model.load_state_dict(global_state)
        
        old_state = model.state_dict()
        train_one_epoch(model, local_data[i])
        new_state = model.state_dict()
        
        # 3. 上传更新
        update = client.prepare_update_package(
            old_state, new_state, 
            num_samples=len(local_data[i])
        )
        server.receive_client_update(client_id=i, update_package=update)
    
    # 服务器聚合
    server.run_training_round(learning_rate=0.1)
    
    print(f\"第{round_num+1}轮完成，参与客户端: {len(clients)}\")

# 保存训练历史
server.save_training_history('federated_history.json')
```

---

### 示例3: 差分隐私强度对比

```python
from yolov8.core.experimental.federated import FederatedClient

# 不同隐私级别的客户端
weak_privacy_client = FederatedClient('model.pt', privacy_epsilon=1.0)    # 弱隐私保护
medium_privacy_client = FederatedClient('model.pt', privacy_epsilon=0.1)  # 中等保护
strong_privacy_client = FederatedClient('model.pt', privacy_epsilon=0.01) # 强保护

# 提取梯度
old_state = {...}
new_state = {...}

weak_grads = weak_privacy_client.extract_gradients(old_state, new_state)
medium_grads = medium_privacy_client.extract_gradients(old_state, new_state)
strong_grads = strong_privacy_client.extract_gradients(old_state, new_state)

# 隐私越强，梯度噪声越大
print(\"梯度方差对比:\")
print(f\"弱隐私 (ε=1.0): {weak_grads['layer1.weight'].var():.6f}\")
print(f\"中等隐私 (ε=0.1): {medium_grads['layer1.weight'].var():.6f}\")
print(f\"强隐私 (ε=0.01): {strong_grads['layer1.weight'].var():.6f}\")
```

---

## 注意事项

1. **隐私-准确率权衡**: `privacy_epsilon`值越小，隐私保护越强，但会增加梯度噪声，可能降低模型准确率
   
2. **样本数权重**: FedAvg算法会根据各客户端的样本数进行加权聚合，样本多的客户端影响更大

3. **模型一致性**: 所有客户端和服务器必须使用相同的模型架构

4. **网络通信**: 实际部署时需要自行实现客户端-服务器通信层（如gRPC、REST API等）

5. **安全传输**: 建议使用TLS/SSL加密传输梯度数据

---

## 性能优化建议

- 使用GPU训练: `device='cuda'`
- 批处理大小: 根据GPU显存调整
- 客户端采样: 每轮只选择部分客户端参与（减少通信开销）
- 梯度压缩: 可以实现梯度量化降低传输数据量

---

## 错误处理

```python
try:
    client = FederatedClient('model.pt')
    loss, acc = client.train_local_epoch(...)
except FileNotFoundError:
    print(\"模型文件不存在\")
except RuntimeError as e:
    print(f\"训练出错: {e}\")
```
