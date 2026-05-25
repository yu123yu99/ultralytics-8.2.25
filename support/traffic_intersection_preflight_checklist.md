# 交通路口检测模型正式开训前检查清单

## 1. 使用场景

本清单用于你在**正式开始第一轮训练前**做最后核对，确保：

- 数据集路径正确
- 模型选择正确
- GUI 参数已保存
- GPU 能正常使用
- 后续可以顺利断点继训、验证和答辩展示

建议在每次正式开训前都按这份清单过一遍。

---

## 2. 本次推荐训练目标

### 2.1 任务目标

本次任务目标是：

- 训练一个交通路口目标检测模型
- 识别：
  - 行人
  - 车辆
  - 交通灯
  - 交通标志
  - 其他统一后的交通路口目标类别

### 2.2 首轮推荐模型

- [../yolov8/weights/yolov8m.pt](../yolov8/weights/yolov8m.pt)

### 2.3 统一数据集

- [../datasets/traffic_intersection_v1/data.yaml](../datasets/traffic_intersection_v1/data.yaml)

---

## 3. 环境检查

开训前先确认下面这些基础环境项。

### 3.1 Python 环境

确认当前使用的是项目推荐环境：

- `D:\Anaconda3\envs\yolov8_paddle_cu118`

### 3.2 GPU 是否可用

建议先在终端执行一次：

```powershell
D:\Anaconda3\envs\yolov8_paddle_cu118\python.exe -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')"
```

正常情况下应看到：

- `True`
- `NVIDIA GeForce RTX 4060 Laptop GPU`

### 3.3 显存与后台占用

训练前尽量关闭：

- 大型浏览器多标签
- 游戏
- 视频剪辑软件
- 其他占用 GPU 的程序

如果后台程序太多，容易导致：

- 显存不足
- 训练变慢
- 首轮 batch 不稳定

---

## 4. 数据集检查

### 4.1 数据集 YAML 是否存在

必须确认下面这个文件存在：

- [../datasets/traffic_intersection_v1/data.yaml](../datasets/traffic_intersection_v1/data.yaml)

### 4.2 数据集是否已经统一完成

你当前使用的不是原始数据目录直接训练，而是已经统一融合后的训练集。  
所以开训时不要再直接去选：

- `BDD100K` 原始目录
- `UA-DETRAC` 原始目录
- `DAWN` 原始目录
- `ACDC` 原始目录

正式训练时，只选统一后的：

- `traffic_intersection_v1/data.yaml`

### 4.3 统一类别确认

当前统一类别为 10 类：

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

如果你后面要汇报，这份类别表要和你的报告保持一致。

---

## 5. GUI 设置页检查

进入 GUI 的**设置页**后，确认以下参数已经改好并保存。

### 5.1 推荐首轮参数

| 参数 | 推荐值 |
|---|---:|
| 训练轮次 | `100` |
| batch size | `8` |
| 训练图像尺寸 imgsz | `896` |
| 学习率 | `0.01` |
| 优化器 | `SGD` |
| 训练设备 | `cuda:0` |
| AMP | 开启 |
| workers | `2` |

### 5.2 必须确认的事

- 参数改完后，**已经点击保存**
- 不要只改不保存

如果不保存，训练页读到的仍可能是旧参数。

---

## 6. GUI 训练页检查

进入 GUI 的**训练页**后，正式点击开始训练前，按下面顺序核对。

### 6.1 模型选择

当前模型应选择：

- [../yolov8/weights/yolov8m.pt](../yolov8/weights/yolov8m.pt)

### 6.2 数据集选择

当前数据集应选择：

- [../datasets/traffic_intersection_v1/data.yaml](../datasets/traffic_intersection_v1/data.yaml)

### 6.3 支持矩阵检查

训练页中的 `YOLO 支持矩阵` 应显示：

- 家族：`YOLOv8`
- 任务：`detect`
- `训练`：可用

如果训练能力灰置：

- 先不要开始训练
- 先检查是不是模型选错了

### 6.4 Resume 本次怎么选

如果这是你的第一轮正式训练：

- **不要勾选**
  - `从断点继续训练`

只有在你已经训过一半、后面要恢复训练时，才勾选它。

### 6.5 数据增强

第一轮建议：

- 保持默认

不要一开始就大改增强参数，否则后面不好判断问题来自：

- 数据
- 模型
- 增强

---

## 7. 资源与磁盘检查

### 7.1 训练输出目录

确认项目训练输出目录所在磁盘空间足够。

通常训练结果会写到：

- `runs/...`

建议至少保证：

- 系统盘或项目所在盘剩余空间充足

### 7.2 不要把项目目录放在只读或受限路径

如果项目目录没有写权限，可能导致：

- 无法写日志
- 无法保存 `best.pt`
- 无法保存 `last.pt`

---

## 8. 断点继训准备

这个项目当前支持 GUI 断点继训。

### 8.1 如果你训练中途要停

正确做法：

1. 点击训练页的 **停止训练**
2. 等训练线程正常结束
3. 不要直接强关 GUI

### 8.2 以后继续训练时

应该选择：

- 上次训练目录里的 `last.pt`

然后：

- 勾选 `从断点继续训练`

### 8.3 不要用 `best.pt` 做恢复训练

- `best.pt` 更适合验证和演示
- `last.pt` 更适合继续训练

---

## 9. 开训前最终勾选清单

正式点击“开始训练”前，请逐项确认：

- [ ] 当前使用的是 `D:\Anaconda3\envs\yolov8_paddle_cu118`
- [ ] `torch.cuda.is_available()` 为 `True`
- [ ] GPU 是 `RTX 4060 Laptop GPU`
- [ ] 统一数据集 YAML 存在
- [ ] 训练页已选择 `traffic_intersection_v1/data.yaml`
- [ ] 训练页已选择 `yolov8m.pt`
- [ ] 设置页中的训练参数已保存
- [ ] `imgsz` 已设为 `896`
- [ ] `batch` 已设为 `8`
- [ ] `device` 已设为 `cuda:0`
- [ ] `AMP` 已开启
- [ ] 第一轮训练没有勾选 `从断点继续训练`
- [ ] 支持矩阵中“训练”显示可用
- [ ] 后台高占用程序已关闭
- [ ] 磁盘空间足够

---

## 10. 如果你想更稳

如果你担心第一轮就 OOM，或者后台软件比较多，可以直接用更保守的方案：

| 参数 | 保守值 |
|---|---:|
| batch | `6` |
| imgsz | `832` |
| workers | `2` |

这是你最稳的应急配置。

---

## 11. 开训后要重点观察什么

开训后前几分钟重点看：

- 是否真的使用了 GPU
- 是否报 `CUDA out of memory`
- 日志是否持续在滚动
- loss 是否开始下降
- 训练是否卡死在 DataLoader 阶段

如果有问题，直接配合这份速查单排查：

- [../support/traffic_intersection_training_troubleshooting_guide.md](../support/traffic_intersection_training_troubleshooting_guide.md)

---

## 12. 训练后你要接着用哪些文档

训练完成后，继续配合下面这些材料：

### GUI 训练操作指南

- [../support/traffic_intersection_gui_training_guide.md](../support/traffic_intersection_gui_training_guide.md)

### 训练结果汇报模板

- [../support/traffic_intersection_result_report_template.md](../support/traffic_intersection_result_report_template.md)

### 训练完成后操作清单

- [../support/traffic_intersection_post_training_checklist.md](../support/traffic_intersection_post_training_checklist.md)

### GUI 验证与推理演示指南

- [../support/traffic_intersection_gui_validation_inference_guide.md](../support/traffic_intersection_gui_validation_inference_guide.md)

---

## 13. 一句话总结

如果这份清单你都能勾完，就说明：

- 你已经具备正式开训条件
- 当前这个项目已经足够支撑你完成这次交通路口检测模型训练任务

这时候就可以放心点击：

- **开始训练**
