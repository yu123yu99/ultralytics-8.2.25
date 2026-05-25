# 交通路口检测模型训练页常见报错与处理办法

## 1. 适用范围

本速查单适用于当前项目中使用 GUI 训练交通路口目标检测模型时的常见问题排查，重点面向：

- `YOLOv8m` 第一轮训练
- 数据集：
  - [../datasets/traffic_intersection_v1/data.yaml](../datasets/traffic_intersection_v1/data.yaml)
- 显卡：
  - `NVIDIA GeForce RTX 4060 Laptop GPU`

如果你当前的训练目标只是“让模型能识别交通路口中的行人、车辆、交通灯、交通标志等目标”，这份速查单足够覆盖大多数训练阶段问题。

---

## 2. 推荐先记住的稳妥基线参数

如果训练一开始就报错，先回到这组稳妥参数：

| 参数 | 推荐值 |
|---|---:|
| 模型 | `yolov8m.pt` |
| epochs | `100` |
| batch | `8` |
| imgsz | `896` |
| learning rate | `0.01` |
| optimizer | `SGD` |
| device | `cuda:0` |
| AMP | 开启 |
| workers | `2` |

如果你改过很多参数、训练又出现异常，优先回退到这组配置重新试。

---

## 3. 最常见问题总览

### 3.1 一点开始训练就失败

优先检查：

1. 是否正确选择了数据集 YAML  
   [../datasets/traffic_intersection_v1/data.yaml](../datasets/traffic_intersection_v1/data.yaml)
2. 是否正确选择了模型权重  
   [../yolov8/weights/yolov8m.pt](../yolov8/weights/yolov8m.pt)
3. 设置页中的参数是否已经点击保存
4. 当前模型在训练页支持矩阵中是否显示“训练可用”

---

## 4. 常见报错与处理办法

## 4.1 `CUDA out of memory`

### 现象

日志里出现：

- `CUDA out of memory`
- `out of memory`
- `Tried to allocate ...`

### 原因

显存不够，最常见原因是：

- `batch` 太大
- `imgsz` 太大
- 其他程序占用了 GPU

### 处理办法

按下面顺序处理：

1. 把 `batch` 从 `8` 降到 `6`
2. 还不行就降到 `4`
3. 如果仍不行，把 `imgsz` 从 `896` 降到 `832` 或 `768`
4. 关闭其他占用 GPU 的程序
5. 保持 AMP 开启，不要先关 AMP

### 建议

对你这台 `RTX 4060 Laptop GPU 8GB`，如果后台程序较多，`batch=6` 往往会更稳。

---

## 4.2 训练时一直在用 CPU，没有调用 GPU

### 现象

- 训练很慢
- `nvidia-smi` 里 GPU 占用很低
- 日志里显示 `device=cpu`

### 原因

- 设置页里训练设备没有改成 `cuda:0`
- CUDA 环境未正确加载
- 当前 Python 环境没有走 GPU 版 PyTorch

### 处理办法

1. 打开设置页
2. 把“训练设备”改成：
   - `cuda:0`
3. 点击保存
4. 重新回到训练页再启动训练

### 进一步确认

可以在终端里执行：

```powershell
D:\Anaconda3\envs\yolov8_paddle_cu118\python.exe -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')"
```

正常应输出：

- `True`
- 类似 `NVIDIA GeForce RTX 4060 Laptop GPU`

---

## 4.3 日志提示数据集路径错误或找不到 YAML

### 现象

- `FileNotFoundError`
- `dataset yaml not found`
- `No such file or directory`

### 原因

训练页里选错了 YAML，或者手动修改后路径失效。

### 正确路径

请重新选择：

- [../datasets/traffic_intersection_v1/data.yaml](../datasets/traffic_intersection_v1/data.yaml)

### 处理办法

1. 进入训练页
2. 点击 `选择 YAML...`
3. 重新选中上面的文件
4. 不要手动输入相对路径

---

## 4.4 日志提示没有标签、标签为空或类别超范围

### 现象

- `label corrupted`
- `No labels found`
- `class index exceeds dataset class count`
- `ignoring corrupt label`

### 原因

通常是：

- 数据集标注文件损坏
- 某些样本标签为空
- 类别 ID 超出当前数据集 YAML 中定义的类别数

### 当前数据集正常类别数

当前统一数据集是 10 类：

1. `person`
2. `rider`
3. `car`
4. `truck`
5. `bus`
6. `train`
7. `motorcycle`
8. `bicycle`
9. `traffic_light`
10. `traffic_sign`

### 处理办法

1. 先不要立刻重建全数据集
2. 先看日志里点名的是哪些图片或标签文件
3. 如果只是极少数样本，可以先记录下来
4. 如果大量出现，建议重新运行统一数据集构建流程

### 注意

少量坏样本不一定会阻断训练，但会影响最终效果。

---

## 4.5 训练刚开始就卡很久，看起来像没动

### 现象

- 点了开始训练后很久没有 epoch 输出
- 界面像卡住
- CPU 占用高，磁盘在读写

### 原因

通常不是死机，而是在做：

- 数据缓存
- DataLoader 启动
- 首轮 GPU 图编译
- 大量图片索引扫描

### 处理办法

1. 先等 `2~5` 分钟再判断
2. 如果你把 `cache` 配得过激进，建议改成 `disk`
3. 把 `workers` 控制在 `2`
4. 不要同时让杀毒软件扫描整个数据集目录

### 当前建议

对这次训练，建议保持：

- `workers=2`
- `cache=disk`

---

## 4.6 训练中途报 DataLoader worker 相关错误

### 现象

- `DataLoader worker exited unexpectedly`
- `BrokenPipeError`
- `RuntimeError` 和 worker 启动有关

### 原因

Windows 下多进程数据加载更容易出这种问题，尤其是：

- `workers` 太高
- 内存压力大
- 路径/编码复杂

### 处理办法

1. 把 `workers` 改成 `2`
2. 如果还是不稳，改成 `0`
3. 重新启动 GUI 再训练

### 建议

在你这台机器上：

- 首选 `2`
- 极端不稳时临时用 `0`

---

## 4.7 AMP / 混合精度相关报错

### 现象

- `nan`
- `inf`
- loss 突然异常
- 与 `amp`、`autocast` 相关的报错

### 原因

可能是：

- 某批次样本异常
- 学习率偏大
- 显存/数值状态不稳

### 处理办法

按顺序尝试：

1. 先把 `learning rate` 从 `0.01` 降到 `0.005`
2. 如果还异常，再临时关闭 AMP
3. 检查是否存在坏标签或异常图片

### 说明

AMP 通常是值得开的，不建议一遇到问题就直接关闭。

---

## 4.8 训练能跑，但指标一直很差

### 现象

- `mAP50` 很低
- `Precision/Recall` 长时间上不去
- 可视化结果漏检很多

### 可能原因

1. 数据集机位差异太大
2. 天气样本分布不平衡
3. 某些类别样本过少
4. 统一类别映射后，部分类别定义过宽
5. 第一轮基线模型尚未收敛

### 处理办法

1. 先完整跑完 `50~100 epoch`
2. 不要只看前几轮就下结论
3. 训练后重点看：
   - `car`
   - `person`
   - `traffic_light`
   - `traffic_sign`
4. 如果这些主类已经不错，说明主链是通的
5. 第二轮再考虑：
   - 改进类别
   - 增加自采路口数据
   - 用 `YOLO26m` 做对比

---

## 4.9 Resume 后训练结果异常

### 现象

- 指标不连续
- 训练轮次看起来不对
- 明明是第一轮训练却接着上一次跑

### 原因

误勾选了 `Resume`。

### 处理办法

如果是第一轮正式训练：

- **不要勾选 Resume**

只有在：

- 训练中断
- 想接着同一实验继续跑

时才勾选。

---

## 4.10 导出时报格式不支持或按钮灰置

### 现象

- 导出按钮灰置
- 某格式不可选
- 切换格式后提示不支持

### 原因

当前 GUI 是按模型真实能力矩阵来放开导出的，不是所有模型/任务都全格式支持。

### 对这次任务的建议

你这次主模型是：

- `YOLOv8m detect`

这条导出链通常是完整的。  
如果导出异常，先不要急着怀疑模型本身，优先检查：

1. 训练是否已正常完成
2. 是否选中了正确的训练产物权重
3. 当前导出格式是否与模型能力匹配

---

## 4.11 训练页支持矩阵显示灰置

### 现象

- 训练页某项能力显示“灰置”
- 你以为模型能训，但页面不让点

### 原因

支持矩阵会根据：

- 模型家族
- 任务类型
- 本机 runtime 条件
- 导出/桥接能力

动态决定是否放开。

### 这次训练的正确状态

如果你选的是：

- `yolov8m.pt`
- 检测任务

那训练应该是可用状态。  
如果不是，请重新检查是不是误选了别的模型。

---

## 5. 训练完成后应该看什么

训练完成后，不要只看最终一行日志，建议按这个顺序检查：

1. `results.png`
2. `confusion_matrix.png`
3. `PR_curve.png`
4. `F1_curve.png`
5. `val_batch*.jpg`
6. `best.pt`

训练后整理汇报时，直接配合这两份文件：

- 结果汇报模板  
  [../support/traffic_intersection_result_report_template.md](../support/traffic_intersection_result_report_template.md)
- 训练完成后操作清单  
  [../support/traffic_intersection_post_training_checklist.md](../support/traffic_intersection_post_training_checklist.md)

---

## 6. 你这次最稳的应急策略

如果你训练时出问题，又不想现场乱调，直接按下面这套“保底回退方案”操作：

1. 模型用 `yolov8m.pt`
2. 数据集用 `traffic_intersection_v1/data.yaml`
3. `batch=6`
4. `imgsz=832`
5. `workers=2`
6. `AMP=开启`
7. `optimizer=SGD`
8. `lr=0.01`

这套通常比一味硬顶大 batch 更稳。

---

## 7. 一句话排障原则

如果你在训练页碰到问题，优先按这个顺序判断：

1. 路径对不对  
2. 模型对不对  
3. 参数是不是太激进  
4. GPU 有没有真的被用上  
5. 标签是不是有坏样本  
6. 再考虑是不是框架 bug

绝大多数训练问题，其实都落在前 4 条里。
