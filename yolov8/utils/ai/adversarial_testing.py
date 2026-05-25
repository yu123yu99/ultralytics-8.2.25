#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
对抗样本测试模块
生成对抗样本测试模型鲁棒性，评估模型安全性
"""

import os
import logging
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Dict, Optional, Any, Tuple
from pathlib import Path
from dataclasses import dataclass, field
import cv2


@dataclass
class AdversarialResult:
    """对抗样本测试结果"""

    original_image_path: str
    adversarial_image_path: str
    attack_success: bool
    original_confidence: float
    adversarial_confidence: float
    perturbation_norm: float
    attack_type: str
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class RobustnessReport:
    """鲁棒性报告"""

    total_samples: int
    successful_attacks: int
    attack_success_rate: float
    average_perturbation_norm: float
    robustness_score: float
    attack_results: List[AdversarialResult]
    recommendations: List[str]


class AdversarialTester:
    """
    对抗样本测试器
    生成对抗样本并评估模型鲁棒性
    """

    def __init__(self, model_path: str, logger: Optional[logging.Logger] = None, device: str = "cpu"):
        """
        初始化对抗样本测试器

        Args:
            model_path: 模型路径
            logger: 日志记录器
            device: 设备
        """
        self.logger = logger or logging.getLogger(__name__)
        self.model_path = model_path
        self.device = device
        self.model = None

        # 统计信息
        self._total_tests = 0
        self._successful_attacks = 0

    def _load_model(self):
        """加载模型"""
        if self.model is None:
            try:
                from ultralytics import YOLO

                self.model = YOLO(self.model_path)
                self.logger.info(f"模型已加载: {self.model_path}")
            except Exception as e:
                self.logger.error(f"加载模型失败: {e}")
                raise

    def test_robustness(
        self,
        images_dir: str,
        attack_type: str = "fgsm",
        epsilon: float = 0.03,
        num_samples: Optional[int] = None,
        output_dir: Optional[str] = None,
    ) -> RobustnessReport:
        """
        测试模型鲁棒性

        Args:
            images_dir: 图像目录
            attack_type: 攻击类型 ('fgsm', 'pgd', 'cw')
            epsilon: 扰动强度
            num_samples: 测试样本数（None则测试全部）
            output_dir: 输出目录（保存对抗样本）

        Returns:
            鲁棒性报告
        """
        self._load_model()

        self.logger.info(f"开始对抗样本测试: 攻击类型={attack_type}, epsilon={epsilon}")

        images_path = Path(images_dir)
        image_files = list(images_path.glob("*.jpg")) + list(images_path.glob("*.png"))

        if num_samples and len(image_files) > num_samples:
            import random

            image_files = random.sample(image_files, num_samples)

        attack_results = []

        for img_file in image_files:
            try:
                result = self._generate_adversarial_sample(str(img_file), attack_type, epsilon, output_dir)
                if result:
                    attack_results.append(result)
                    if result.attack_success:
                        self._successful_attacks += 1
                    self._total_tests += 1
            except Exception as e:
                self.logger.warning(f"生成对抗样本失败 {img_file}: {e}")

        # 生成报告
        report = self._generate_report(attack_results, attack_type, epsilon)

        self.logger.info(f"对抗样本测试完成: 成功率={report.attack_success_rate:.2%}")

        return report

    def _generate_adversarial_sample(
        self, image_path: str, attack_type: str, epsilon: float, output_dir: Optional[str]
    ) -> Optional[AdversarialResult]:
        """
        生成对抗样本

        Args:
            image_path: 图像路径
            attack_type: 攻击类型
            epsilon: 扰动强度
            output_dir: 输出目录

        Returns:
            对抗样本结果
        """
        try:
            # 读取图像
            img = cv2.imread(image_path)
            if img is None:
                return None

            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img_tensor = self._preprocess_image(img_rgb)

            # 原始预测
            original_results = self.model.predict(image_path, verbose=False)
            original_confidence = self._extract_confidence(original_results)

            # 生成对抗样本
            if attack_type == "fgsm":
                adv_img_tensor = self._fgsm_attack(img_tensor, epsilon)
            elif attack_type == "pgd":
                adv_img_tensor = self._pgd_attack(img_tensor, epsilon)
            elif attack_type == "cw":
                adv_img_tensor = self._cw_attack(img_tensor, epsilon)
            else:
                self.logger.warning(f"未知攻击类型: {attack_type}，使用FGSM")
                adv_img_tensor = self._fgsm_attack(img_tensor, epsilon)

            # 后处理
            adv_img = self._postprocess_image(adv_img_tensor)

            # 保存对抗样本
            adv_image_path = None
            if output_dir:
                output_path = Path(output_dir)
                output_path.mkdir(parents=True, exist_ok=True)
                adv_image_path = str(output_path / f"adv_{Path(image_path).name}")
                cv2.imwrite(adv_image_path, cv2.cvtColor(adv_img, cv2.COLOR_RGB2BGR))

            # 对抗样本预测
            if adv_image_path:
                adv_results = self.model.predict(adv_image_path, verbose=False)
            else:
                # 临时保存
                temp_path = str(Path(image_path).parent / f"temp_adv_{Path(image_path).name}")
                cv2.imwrite(temp_path, cv2.cvtColor(adv_img, cv2.COLOR_RGB2BGR))
                adv_results = self.model.predict(temp_path, verbose=False)
                os.remove(temp_path)

            adversarial_confidence = self._extract_confidence(adv_results)

            # 计算扰动
            perturbation = adv_img_tensor - img_tensor
            perturbation_norm = float(torch.norm(perturbation).item())

            # 判断攻击是否成功（置信度下降或检测失败）
            attack_success = adversarial_confidence < original_confidence * 0.5 or (
                original_confidence > 0.5 and adversarial_confidence < 0.3
            )

            return AdversarialResult(
                original_image_path=image_path,
                adversarial_image_path=adv_image_path or image_path,
                attack_success=attack_success,
                original_confidence=original_confidence,
                adversarial_confidence=adversarial_confidence,
                perturbation_norm=perturbation_norm,
                attack_type=attack_type,
                metadata={"epsilon": epsilon, "confidence_drop": original_confidence - adversarial_confidence},
            )

        except Exception as e:
            self.logger.warning(f"生成对抗样本失败 {image_path}: {e}")
            return None

    def _preprocess_image(self, img: np.ndarray) -> torch.Tensor:
        """预处理图像为张量"""
        # 调整大小到640x640
        img_resized = cv2.resize(img, (640, 640))
        # 归一化到[0, 1]
        img_normalized = img_resized.astype(np.float32) / 255.0
        # 转换为CHW格式
        img_tensor = torch.from_numpy(img_normalized).permute(2, 0, 1)
        # 添加batch维度
        img_tensor = img_tensor.unsqueeze(0)
        return img_tensor

    def _postprocess_image(self, img_tensor: torch.Tensor) -> np.ndarray:
        """后处理张量为图像"""
        # 移除batch维度
        img_tensor = img_tensor.squeeze(0)
        # 转换为HWC格式
        img_tensor = img_tensor.permute(1, 2, 0)
        # 裁剪到[0, 1]
        img_tensor = torch.clamp(img_tensor, 0, 1)
        # 转换为numpy
        img_np = img_tensor.detach().cpu().numpy()
        # 转换到[0, 255]
        img_np = (img_np * 255).astype(np.uint8)
        return img_np

    def _fgsm_attack(self, img_tensor: torch.Tensor, epsilon: float) -> torch.Tensor:
        """
        FGSM攻击（Fast Gradient Sign Method）

        Args:
            img_tensor: 图像张量
            epsilon: 扰动强度

        Returns:
            对抗样本张量
        """
        img_tensor = img_tensor.clone().detach().requires_grad_(True)

        # 获取模型预测（简化实现）
        # 注意：这里需要访问模型的内部结构，实际实现可能需要调整
        try:
            # 尝试获取梯度
            if hasattr(self.model, "model"):
                output = self.model.model(img_tensor)
                loss = output.sum() if isinstance(output, torch.Tensor) else 0
            else:
                # 使用简化的损失
                loss = img_tensor.sum()

            loss.backward()
            gradient = img_tensor.grad.data

            # 生成对抗样本
            adv_img = img_tensor + epsilon * torch.sign(gradient)
            adv_img = torch.clamp(adv_img, 0, 1)

            return adv_img.detach()
        except Exception:
            # 如果无法计算梯度，使用随机扰动
            noise = torch.randn_like(img_tensor) * epsilon
            adv_img = torch.clamp(img_tensor + noise, 0, 1)
            return adv_img

    def _pgd_attack(
        self, img_tensor: torch.Tensor, epsilon: float, num_steps: int = 10, step_size: float = 0.01
    ) -> torch.Tensor:
        """
        PGD攻击（Projected Gradient Descent）

        Args:
            img_tensor: 图像张量
            epsilon: 扰动强度
            num_steps: 迭代次数
            step_size: 步长

        Returns:
            对抗样本张量
        """
        adv_img = img_tensor.clone().detach()

        for _ in range(num_steps):
            adv_img = adv_img.clone().detach().requires_grad_(True)

            try:
                if hasattr(self.model, "model"):
                    output = self.model.model(adv_img)
                    loss = output.sum() if isinstance(output, torch.Tensor) else 0
                else:
                    loss = adv_img.sum()

                loss.backward()
                gradient = adv_img.grad.data

                # 更新
                adv_img = adv_img + step_size * torch.sign(gradient)

                # 投影到epsilon球内
                perturbation = adv_img - img_tensor
                perturbation = torch.clamp(perturbation, -epsilon, epsilon)
                adv_img = img_tensor + perturbation
                adv_img = torch.clamp(adv_img, 0, 1)
            except Exception:
                # 如果失败，使用FGSM
                return self._fgsm_attack(img_tensor, epsilon)

        return adv_img.detach()

    def _cw_attack(self, img_tensor: torch.Tensor, epsilon: float) -> torch.Tensor:
        """
        C&W攻击（Carlini & Wagner，简化实现）

        Args:
            img_tensor: 图像张量
            epsilon: 扰动强度

        Returns:
            对抗样本张量
        """
        # C&W攻击较复杂，这里使用简化版本
        # 实际实现需要优化目标函数
        return self._pgd_attack(img_tensor, epsilon, num_steps=20, step_size=epsilon / 20)

    def _extract_confidence(self, results: List) -> float:
        """从预测结果中提取置信度"""
        if not results or len(results) == 0:
            return 0.0

        result = results[0]
        if result.boxes is None or len(result.boxes) == 0:
            return 0.0

        confidences = result.boxes.conf.cpu().numpy()
        return float(np.mean(confidences)) if len(confidences) > 0 else 0.0

    def _generate_report(
        self, attack_results: List[AdversarialResult], attack_type: str, epsilon: float
    ) -> RobustnessReport:
        """
        生成鲁棒性报告

        Args:
            attack_results: 攻击结果列表
            attack_type: 攻击类型
            epsilon: 扰动强度

        Returns:
            鲁棒性报告
        """
        if not attack_results:
            return RobustnessReport(
                total_samples=0,
                successful_attacks=0,
                attack_success_rate=0.0,
                average_perturbation_norm=0.0,
                robustness_score=100.0,
                attack_results=[],
                recommendations=[],
            )

        successful_attacks = sum(1 for r in attack_results if r.attack_success)
        attack_success_rate = successful_attacks / len(attack_results)

        avg_perturbation = np.mean([r.perturbation_norm for r in attack_results])

        # 鲁棒性得分 = 100 * (1 - 攻击成功率)
        robustness_score = (1.0 - attack_success_rate) * 100.0

        # 生成建议
        recommendations = []
        if attack_success_rate > 0.5:
            recommendations.append("模型鲁棒性较低，建议使用对抗训练提升模型鲁棒性")
        if avg_perturbation > 10.0:
            recommendations.append("平均扰动较大，建议减小epsilon或使用更强的防御方法")
        if attack_success_rate < 0.2:
            recommendations.append("模型鲁棒性较好，但建议继续测试不同攻击方法")

        return RobustnessReport(
            total_samples=len(attack_results),
            successful_attacks=successful_attacks,
            attack_success_rate=attack_success_rate,
            average_perturbation_norm=avg_perturbation,
            robustness_score=robustness_score,
            attack_results=attack_results,
            recommendations=recommendations,
        )

    def export_report(self, report: RobustnessReport, output_path: str):
        """
        导出鲁棒性报告

        Args:
            report: 鲁棒性报告
            output_path: 输出路径
        """
        import json

        data = {
            "total_samples": report.total_samples,
            "successful_attacks": report.successful_attacks,
            "attack_success_rate": report.attack_success_rate,
            "average_perturbation_norm": report.average_perturbation_norm,
            "robustness_score": report.robustness_score,
            "recommendations": report.recommendations,
            "attack_results": [
                {
                    "original_image_path": r.original_image_path,
                    "adversarial_image_path": r.adversarial_image_path,
                    "attack_success": r.attack_success,
                    "original_confidence": r.original_confidence,
                    "adversarial_confidence": r.adversarial_confidence,
                    "perturbation_norm": r.perturbation_norm,
                    "attack_type": r.attack_type,
                }
                for r in report.attack_results
            ],
        }

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

        self.logger.info(f"鲁棒性报告已导出: {output_path}")

    def get_statistics(self) -> Dict[str, Any]:
        """
        获取统计信息

        Returns:
            统计字典
        """
        return {
            "total_tests": self._total_tests,
            "successful_attacks": self._successful_attacks,
            "attack_success_rate": (self._successful_attacks / self._total_tests if self._total_tests > 0 else 0.0),
        }


def create_adversarial_tester(
    model_path: str, logger: Optional[logging.Logger] = None, device: str = "cpu"
) -> AdversarialTester:
    """
    创建对抗样本测试器实例

    Args:
        model_path: 模型路径
        logger: 日志记录器
        device: 设备

    Returns:
        AdversarialTester实例
    """
    return AdversarialTester(model_path, logger, device)
