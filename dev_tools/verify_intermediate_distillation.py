#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
中间层蒸馏验证脚本

验证中间层蒸馏相比基础蒸馏的性能提升
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import time
from pathlib import Path
import sys

# 添加项目根目录到Python路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from yolov8.core.intermediate_distillation import (
    IntermediateDistillationTrainer,
    LayerPair,
    FeatureExtractor
)


class SimpleTeacherModel(nn.Module):
    """简单的教师模型（大模型）"""
    
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, 3, padding=1)
        self.conv2 = nn.Conv2d(64, 128, 3, padding=1)
        self.conv3 = nn.Conv2d(128, 256, 3, padding=1)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(256, 10)
        
    def forward(self, x):
        x = torch.relu(self.conv1(x))
        x = torch.relu(self.conv2(x))
        x = torch.relu(self.conv3(x))
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x


class SimpleStudentModel(nn.Module):
    """简单的学生模型（小模型）"""
    
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(64, 10)
        
    def forward(self, x):
        x = torch.relu(self.conv1(x))
        x = torch.relu(self.conv2(x))
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x


def create_synthetic_dataset(num_samples=1000, img_size=32):
    """创建合成数据集用于测试"""
    images = torch.randn(num_samples, 3, img_size, img_size)
    labels = torch.randint(0, 10, (num_samples,))
    return TensorDataset(images, labels)


def train_baseline(student_model, train_loader, epochs=5, device='cpu'):
    """基线训练（无蒸馏）"""
    print("\n" + "="*60)
    print("基线训练（无蒸馏）")
    print("="*60)
    
    model = student_model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    
    start_time = time.time()
    
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        correct = 0
        total = 0
        
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
        
        acc = 100. * correct / total
        print(f"Epoch {epoch+1}/{epochs}: Loss={total_loss/len(train_loader):.4f}, Acc={acc:.2f}%")
    
    training_time = time.time() - start_time
    print(f"训练时间: {training_time:.2f}秒")
    
    return model, acc, training_time


def train_with_output_distillation(
    teacher_model, student_model, 
    train_loader, epochs=5, device='cpu'
):
    """输出层蒸馏训练"""
    print("\n" + "="*60)
    print("输出层蒸馏训练")
    print("="*60)
    
    teacher = teacher_model.to(device)
    student = student_model.to(device)
    
    teacher.eval()
    for param in teacher.parameters():
        param.requires_grad = False
    
    optimizer = optim.Adam(student.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    temperature = 4.0
    alpha = 0.7  # 蒸馏权重
    
    start_time = time.time()
    
    for epoch in range(epochs):
        student.train()
        total_loss = 0
        correct = 0
        total = 0
        
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            
            with torch.no_grad():
                teacher_outputs = teacher(images)
            
            student_outputs = student(images)
            
            # 硬标签损失
            hard_loss = criterion(student_outputs, labels)
            
            # 软标签蒸馏损失
            teacher_probs = torch.softmax(teacher_outputs / temperature, dim=1)
            student_log_probs = torch.log_softmax(student_outputs / temperature, dim=1)
            distill_loss = torch.nn.functional.kl_div(
                student_log_probs, teacher_probs, reduction='batchmean'
            ) * (temperature ** 2)
            
            # 总损失
            loss = (1 - alpha) * hard_loss + alpha * distill_loss
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            _, predicted = student_outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
        
        acc = 100. * correct / total
        print(f"Epoch {epoch+1}/{epochs}: Loss={total_loss/len(train_loader):.4f}, Acc={acc:.2f}%")
    
    training_time = time.time() - start_time
    print(f"训练时间: {training_time:.2f}秒")
    
    return student, acc, training_time


def train_with_intermediate_distillation(
    teacher_model, student_model, 
    train_loader, epochs=5, device='cpu'
):
    """中间层蒸馏训练"""
    print("\n" + "="*60)
    print("中间层蒸馏训练（输出层+特征层）")
    print("="*60)
    
    # 配置层对
    layer_pairs = [
        LayerPair('conv2', 'conv1', weight=1.0, match_type='mse'),
        LayerPair('conv3', 'conv2', weight=1.0, match_type='attention'),
    ]
    
    trainer = IntermediateDistillationTrainer(
        teacher_model=teacher_model,
        student_model=student_model,
        layer_pairs=layer_pairs,
        output_alpha=0.5,   # 输出蒸馏权重
        feature_beta=0.3,   # 特征蒸馏权重
        temperature=4.0,
        device=device
    )
    
    optimizer = optim.Adam(student_model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    
    start_time = time.time()
    best_acc = 0
    
    for epoch in range(epochs):
        student_model.train()
        total_loss = 0
        correct = 0
        total = 0
        
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            
            # 使用训练器的train_step
            losses = trainer.train_step(images, labels, optimizer, criterion)
            
            total_loss += losses['total_loss']
            
            # 计算准确率
            with torch.no_grad():
                outputs, _ = trainer.student_extractor(images)
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
        
        acc = 100. * correct / total
        best_acc = max(best_acc, acc)
        
        avg_loss = total_loss / len(train_loader)
        print(f"Epoch {epoch+1}/{epochs}: Loss={avg_loss:.4f}, Acc={acc:.2f}%")
        print(f"  - Hard Loss: {losses.get('hard_loss', 0):.4f}")
        print(f"  - Output Distill: {losses.get('output_distill_loss', 0):.4f}")
        print(f"  - Feature Distill: {losses.get('feature_distill_loss', 0):.4f}")
    
    training_time = time.time() - start_time
    print(f"训练时间: {training_time:.2f}秒")
    print(f"最佳准确率: {best_acc:.2f}%")
    
    return student_model, best_acc, training_time


def main():
    """主验证流程"""
    print("="*60)
    print("中间层蒸馏验证实验")
    print("="*60)
    
    # 设置设备
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"使用设备: {device}\n")
    
    # 创建数据集
    print("创建合成数据集...")
    dataset = create_synthetic_dataset(num_samples=1000, img_size=32)
    train_loader = DataLoader(dataset, batch_size=32, shuffle=True)
    
    # 创建教师模型（预训练）
    print("创建教师模型...")
    teacher = SimpleTeacherModel()
    
    # 简单预训练教师模型
    print("预训练教师模型...")
    teacher_optimizer = optim.Adam(teacher.parameters(), lr=0.001)
    teacher_criterion = nn.CrossEntropyLoss()
    teacher.to(device)
    
    for epoch in range(10):  # 预训练10个epoch
        teacher.train()
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            teacher_optimizer.zero_grad()
            outputs = teacher(images)
            loss = teacher_criterion(outputs, labels)
            loss.backward()
            teacher_optimizer.step()
    
    print(f"教师模型预训练完成\n")
    
    # 实验1: 基线训练（无蒸馏）
    student1 = SimpleStudentModel()
    model1, acc1, time1 = train_baseline(student1, train_loader, epochs=5, device=device)
    
    # 实验2: 输出层蒸馏
    student2 = SimpleStudentModel()
    model2, acc2, time2 = train_with_output_distillation(
        teacher, student2, train_loader, epochs=5, device=device
    )
    
    # 实验3: 中间层蒸馏
    student3 = SimpleStudentModel()
    model3, acc3, time3 = train_with_intermediate_distillation(
        teacher, student3, train_loader, epochs=5, device=device
    )
    
    # 结果对比
    print("\n" + "="*60)
    print("实验结果对比")
    print("="*60)
    print(f"{'方法':<25} {'准确率':<15} {'训练时间':<15} {'提升':<15}")
    print("-"*60)
    print(f"{'基线（无蒸馏）':<25} {acc1:>6.2f}% {time1:>12.2f}s {'-':>15}")
    print(f"{'输出层蒸馏':<25} {acc2:>6.2f}% {time2:>12.2f}s {f'+{acc2-acc1:.2f}%':>15}")
    print(f"{'中间层蒸馏':<25} {acc3:>6.2f}% {time3:>12.2f}s {f'+{acc3-acc1:.2f}%':>15}")
    print("="*60)
    
    # 保存结果
    results = {
        'baseline': {'accuracy': acc1, 'time': time1},
        'output_distillation': {'accuracy': acc2, 'time': time2, 'improvement': acc2 - acc1},
        'intermediate_distillation': {'accuracy': acc3, 'time': time3, 'improvement': acc3 - acc1},
    }
    
    import json
    results_file = Path('intermediate_distillation_results.json')
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n结果已保存至: {results_file}")
    
    # 结论
    print("\n结论:")
    if acc3 > acc2:
        print(f"✅ 中间层蒸馏优于输出层蒸馏 (+{acc3-acc2:.2f}%)")
    else:
        print(f"⚠️  中间层蒸馏未显示优势 ({acc3-acc2:+.2f}%)")
    
    if acc3 > acc1:
        print(f"✅ 蒸馏有效提升了学生模型性能 (+{acc3-acc1:.2f}%)")
    else:
        print(f"⚠️  蒸馏未提升学生模型性能")
    
    print("\n注意: 这是合成数据集上的快速验证实验")
    print("实际YOLO模型训练需要真实数据集和更长时间")


if __name__ == '__main__':
    main()
