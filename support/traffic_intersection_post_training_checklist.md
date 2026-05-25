# 交通路口模型训练完成后操作清单

## 1. 这份清单是做什么的

这份清单用于在模型训练完成后，快速整理：

- 训练结果指标
- 汇报用截图
- 最终模型文件
- 结果分析所需素材

配合下面两份文件一起使用：

- 训练方案说明：
  [../support/traffic_intersection_model_report.md](../support/traffic_intersection_model_report.md)
- 训练结果汇报模板：
  [../support/traffic_intersection_result_report_template.md](../support/traffic_intersection_result_report_template.md)

---

## 2. 先找到训练结果目录

第一轮训练预设来自：

- [../tools/traffic_intersection/intersection_train_profile.yaml](../tools/traffic_intersection/intersection_train_profile.yaml)

其中配置是：

- `project: runs/traffic_intersection`
- `name: yolov8m_rtx4060_first_round`

所以训练结果默认目录通常是：

- [../runs/traffic_intersection/yolov8m_rtx4060_first_round](../runs/traffic_intersection/yolov8m_rtx4060_first_round)

如果你改过实验名，就去：

- `../runs/traffic_intersection/你的实验名/`

下面所有内容都默认从这个目录里找。

---

## 3. 训练结束后第一时间做什么

建议按这个顺序来：

1. 先记下本次实验目录
2. 确认 `weights/best.pt` 是否生成
3. 打开 `results.csv`
4. 打开 `results.png`
5. 把关键图片和模型先备份出来

不要训练一结束就立刻开下一轮覆盖目录。

---

## 4. 你必须保留的文件

### 4.1 最终模型文件

优先保留：

- `weights/best.pt`

建议同时保留：

- `weights/last.pt`

通常汇报时主模型使用：

- `best.pt`

### 4.2 训练过程主图

建议保留这些文件：

- `results.png`
- `results.csv`
- `PR_curve.png`
- `P_curve.png`
- `R_curve.png`
- `F1_curve.png`
- `confusion_matrix.png`
- `confusion_matrix_normalized.png`

如果目录里有，也建议保留：

- `labels.jpg`
- `labels_correlogram.jpg`

### 4.3 验证批次可视化图

通常会有：

- `val_batch0_labels.jpg`
- `val_batch0_pred.jpg`
- `val_batch1_labels.jpg`
- `val_batch1_pred.jpg`
- `val_batch2_labels.jpg`
- `val_batch2_pred.jpg`

这些图特别适合放在汇报里做“标签 vs 预测”的对比。

---

## 5. 指标从哪里找

### 5.1 整体指标

先看：

- `results.csv`

重点找这些列：

- `metrics/precision(B)`
- `metrics/recall(B)`
- `metrics/mAP50(B)`
- `metrics/mAP50-95(B)`

你最终汇报里一般写：

- `Precision`
- `Recall`
- `mAP50`
- `mAP50-95`

### 5.2 训练趋势

看：

- `results.png`

这张图通常能看出：

- loss 是否下降稳定
- Precision 是否上升
- Recall 是否上升
- mAP50 / mAP50-95 是否收敛

汇报时可以直接说：

- 模型是否稳定收敛
- 后期是否还有上升空间
- 是否存在明显过拟合

---

## 6. 汇报时必须截图的内容

建议最少截图下面 8 类内容。

### 6.1 训练曲线

文件：

- `results.png`

用途：

- 展示训练是否稳定
- 展示指标随 epoch 的变化

### 6.2 PR 曲线

文件：

- `PR_curve.png`

用途：

- 展示精度与召回的综合关系

### 6.3 Precision 曲线

文件：

- `P_curve.png`

用途：

- 展示预测准确性

### 6.4 Recall 曲线

文件：

- `R_curve.png`

用途：

- 展示漏检情况

### 6.5 F1 曲线

文件：

- `F1_curve.png`

用途：

- 展示 Precision 和 Recall 的平衡情况

### 6.6 混淆矩阵

文件：

- `confusion_matrix.png`
- `confusion_matrix_normalized.png`

用途：

- 看哪些类别容易混淆
- 看模型是否过于偏向主类

### 6.7 验证集预测图

文件：

- `val_batch*_pred.jpg`

用途：

- 展示模型实际检测效果
- 看漏检、误检、框偏移

### 6.8 原始标签图

文件：

- `val_batch*_labels.jpg`

用途：

- 与预测结果图做对照
- 说明模型学到了什么、没学好什么

---

## 7. 建议展示的 4 组典型案例

你最后汇报里建议至少放这 4 组图：

1. 白天正常路口
2. 夜间路口
3. 雨天 / 雾天 / 雪天
4. 目标密集场景

如果 `val_batch` 不足以体现这些场景，训练完后可以再用 `best.pt` 对几张代表性图片做单独推理，然后截图。

---

## 8. 如何填写结果汇报模板

对应文件：

- [../support/traffic_intersection_result_report_template.md](../support/traffic_intersection_result_report_template.md)

### 8.1 “整体训练结果”怎么填

填这些：

- `mAP50`
- `mAP50-95`
- `Precision`
- `Recall`

来源：

- `results.csv`
- `results.png`

### 8.2 “分类别结果分析”怎么填

来源可以是：

1. 训练验证输出日志
2. GUI 验证结果页
3. 训练后你单独跑验证得到的 per-class 指标

建议重点填这些类别：

- `person`
- `car`
- `traffic_light`
- `traffic_sign`
- `truck`
- `bus`

### 8.3 “可视化结果展示”怎么填

直接用：

- `val_batch*_pred.jpg`
- 你自己额外推理出来的典型图

### 8.4 “优点 / 不足 / 后续优化”怎么写

优点可以围绕：

- 大类识别稳定
- 天气泛化有提升
- 交通灯和交通标志已有一定识别能力

不足可以围绕：

- 小目标漏检
- 夜间 / 雾天远距离目标性能下降
- 长尾类样本偏少

后续优化可以写：

- 增加自采真实路口数据
- 做 `YOLO26m` 对比实验
- 补充行人和两轮车样本

---

## 9. 如果你做 PPT，建议这样组织

### 第 1 页：任务背景

- 交通路口多目标识别需求
- 本阶段只做检测模型

### 第 2 页：数据集与类别

- BDD100K / UA-DETRAC / DAWN / ACDC
- 统一 10 类

### 第 3 页：模型与训练参数

- `YOLOv8m`
- `imgsz=896`
- `batch=8`
- `epochs=100`

### 第 4 页：整体指标

- `mAP50`
- `mAP50-95`
- `Precision`
- `Recall`
- 加一张 `results.png`

### 第 5 页：分类别结果

- 做成表格或柱状图

### 第 6 页：可视化效果

- 白天 / 夜晚 / 恶劣天气 / 密集目标

### 第 7 页：不足与后续优化

- 小目标
- 长尾类
- 自采数据微调

---

## 10. 推荐你训练完成后照着执行的顺序

1. 打开训练输出目录
2. 复制 `weights/best.pt`
3. 复制：
   - `results.png`
   - `results.csv`
   - `PR_curve.png`
   - `P_curve.png`
   - `R_curve.png`
   - `F1_curve.png`
   - `confusion_matrix.png`
   - `confusion_matrix_normalized.png`
4. 再挑选：
   - `val_batch*_pred.jpg`
   - `val_batch*_labels.jpg`
5. 把整体指标填进结果模板
6. 把典型图插入结果模板
7. 最后写结论与不足

---

## 11. 最后一个提醒

训练结束后不要只盯着一个 `mAP` 数字看，最好同时看这 4 件事：

- 整体指标
- 分类别表现
- 天气场景表现
- 实际可视化效果

这样你最后的汇报才会完整，也更像一份真正做过实验、分析过结果的项目成果。
