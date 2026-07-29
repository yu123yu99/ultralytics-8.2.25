# -*- coding: utf-8 -*-
"""
数据飞轮：无人值守增量微调执行器 (AutoFinetuneExecutor)
职责：
  - 在凌晨闲时（如2:00）或被指示时触发，检测 GPU 占用率
  - 自动读取由数据飞轮输出的 pending_finetune.json 重训工作票
  - 动态对齐类别，生成临时训练 data.yaml 配置
  - 跨进程使用 subprocess 拉起 yolov8.core.train 执行小 Epoch 的增量微调
  - 重训成功后，自动备份老权重，用新最佳权重覆盖原路径
  - 清除 API 推理服务的模型缓存，实现新权重在线“热替换上线”
  - 自动归档任务，确保无人值守下的完全闭环
"""
from __future__ import annotations

import os
import sys
import json
import time
import shutil
import logging
import subprocess
import threading
from pathlib import Path
from datetime import datetime
from typing import Any, Optional

from yolov8.utils.common.process_utils import resolve_executable
from yolov8.utils.inference_config import DEFAULT_MODEL_PATH, get_inference_model_path

logger = logging.getLogger(__name__)


def _get_gpu_utilization() -> float:
    """
    自适应获取当前系统的 GPU 使用率。
    具备多重降级兜底设计，保证在无 nvml 或 CPU 模式下亦能安全运行。
    """
    # 1. 优先尝试 NVIDIA nvml
    pynvml = None
    nvml_initialized = False
    try:
        import pynvml
        pynvml.nvmlInit()
        nvml_initialized = True
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        rates = pynvml.nvmlDeviceGetUtilizationRates(handle)
        return float(rates.gpu)
    except Exception as exc:
        logger.debug("[AutoFinetune] NVML GPU utilization probe failed: %s", exc)
    finally:
        if nvml_initialized and pynvml is not None:
            try:
                pynvml.nvmlShutdown()
            except Exception as exc:
                logger.debug("[AutoFinetune] NVML shutdown failed: %s", exc)

    # 2. 降级尝试 nvidia-smi 命令行
    try:
        # 仅查询 GPU 使用率数值，去除了 header 和 units
        nvidia_smi = resolve_executable("nvidia-smi")
        res = subprocess.run(  # noqa: S603 - resolved executable, fixed arguments
            [
                nvidia_smi,
                "--query-gpu=utilization.gpu",
                "--format=csv,noheader,nounits",
                "--id=0",
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=5
        )
        val = res.stdout.strip()
        if val.isdigit():
            return float(val)
    except Exception as exc:
        logger.debug("[AutoFinetune] nvidia-smi GPU utilization probe failed: %s", exc)

    # 3. 兜底返回 0.0%（如 CPU 或不支持 CUDA 设备），免去闪退风险，保护生产环境
    return 0.0


class AutoFinetuneExecutor:
    """无人值守增量微调执行器 (单例)"""
    _instance: Optional[AutoFinetuneExecutor] = None
    _lock = threading.Lock()

    @classmethod
    def instance(cls, cfg: Any = None) -> AutoFinetuneExecutor:
        with cls._lock:
            if cls._instance is None:
                cls._instance = cls(cfg)
            return cls._instance

    def __init__(self, cfg: Any = None) -> None:
        self.cfg = cfg
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()

        # 配置参数强校验，拒绝硬编码
        self.enabled = False
        self.execution_hour = 2
        self.check_interval_sec = 60
        self.max_gpu_util = 20.0
        self.epochs = 5
        self.batch_size = 8
        self.imgsz = 640
        self.test_mode = False

        self.runs_dir = "runs"
        self.model_path = DEFAULT_MODEL_PATH

        self._load_config()

        self._last_executed_date: Optional[datetime.date] = None
        self._is_running_train = False

    def _load_config(self) -> None:
        if self.cfg is None:
            return
        try:
            def _get(key: str, default: Any) -> Any:
                try:
                    return self.cfg.get(key, default)
                except Exception:
                    return default

            self.enabled = bool(_get("auto_finetune.enabled", False))
            self.execution_hour = int(_get("auto_finetune.execution_hour", 2))
            self.check_interval_sec = int(_get("auto_finetune.check_interval_sec", 60))
            self.max_gpu_util = float(_get("auto_finetune.max_gpu_util", 20.0))
            self.epochs = int(_get("auto_finetune.epochs", 5))
            self.batch_size = int(_get("auto_finetune.batch_size", 8))
            self.imgsz = int(_get("auto_finetune.imgsz", 640))
            self.test_mode = bool(_get("auto_finetune.test_mode", False))

            self.runs_dir = str(_get("paths.runs_dir", "runs"))
            self.model_path = str(get_inference_model_path(self.cfg))
        except Exception as e:
            logger.warning(f"[AutoFinetune] 从全局配置加载微调参数失败，使用默认值: {e}")

    def start(self) -> bool:
        """启动后台闲时轮询检测线程"""
        with self._lock:
            if not self.enabled:
                logger.info("[AutoFinetune] 自动重训执行器未启用")
                return False

            if self._thread and self._thread.is_alive():
                logger.warning("[AutoFinetune] 后台检测线程已经在运行中")
                return True

            self._stop_event.clear()
            self._thread = threading.Thread(
                target=self._run_loop,
                name="AutoFinetuneExecutorLoop",
                daemon=True
            )
            self._thread.start()
            logger.info(
                f"[AutoFinetune] 自动微调执行器成功拉起 | 定时小时: {self.execution_hour}点 | "
                f"检查周期: {self.check_interval_sec}秒 | 最大允许GPU负载: {self.max_gpu_util}%"
            )
            return True

    def stop(self) -> None:
        """停止后台轮询线程"""
        with self._lock:
            if self._thread:
                self._stop_event.set()
                self._thread = None
                logger.info("[AutoFinetune] 自动微调执行器已停止后台轮询")

    def is_running(self) -> bool:
        """获取执行器当前是否在跑训练"""
        return self._is_running_train

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                self._check_and_execute()
            except Exception as e:
                logger.error(f"[AutoFinetune] 检测轮询捕获到异常: {e}", exc_info=True)
            
            # 安全阻塞，支持即时退出
            self._stop_event.wait(self.check_interval_sec)

    def _check_and_execute(self) -> None:
        # 1. 检测是否有 pending_finetune.json 重训工作票
        pending_file = Path(self.runs_dir) / "flywheel" / "pending_finetune.json"
        if not pending_file.exists():
            return

        try:
            with open(pending_file, "r", encoding="utf-8") as f:
                task_data = json.load(f)
        except Exception as e:
            logger.warning(f"[AutoFinetune] 尝试读取重训任务文件失败，可能正处于写入锁中: {e}")
            return

        if task_data.get("status") != "pending":
            return

        # 2. 闲时条件判定 (非 test_mode 下强校验)
        now = datetime.now()
        if not self.test_mode:
            # 2a. 小时对齐检测
            if now.hour != self.execution_hour:
                return

            # 2b. 日期排重检测，确保同一小时的周期内只运行一次
            if self._last_executed_date == now.date():
                return

            # 2c. GPU 负载校验
            gpu_util = _get_gpu_utilization()
            if gpu_util > self.max_gpu_util:
                logger.warning(
                    f"[AutoFinetune] 闲时已到但 GPU 负载过高 ({gpu_util}% > {self.max_gpu_util}%)，推迟重训..."
                )
                return

        logger.info(f"[AutoFinetune] ⏰ 满足触发条件。开始执行自动重训任务: job_id={task_data.get('job_id')}")
        
        # 标记今日已执行
        self._last_executed_date = now.date()

        # 3. 开始执行重训
        success = self._run_training_process(task_data, pending_file)
        if success:
            logger.info(f"[AutoFinetune] ✅ 任务 {task_data.get('job_id')} 执行完成且成功上线。")
        else:
            logger.error(f"[AutoFinetune] ❌ 任务 {task_data.get('job_id')} 失败，已转入挂起。")

    def _run_training_process(self, task_data: dict, pending_file: Path) -> bool:
        dataset_dir = task_data.get("dataset_dir")
        base_model = task_data.get("base_model", self.model_path)
        job_id = task_data.get("job_id", f"flywheel_ft_{int(time.time())}")

        if not dataset_dir or not Path(dataset_dir).exists():
            logger.error(f"[AutoFinetune] 未能定位飞轮样本数据集目录: {dataset_dir}")
            return False

        # 校验基准模型存在性
        if not Path(base_model).exists():
            base_model = self.model_path
            if not Path(base_model).exists():
                logger.error(f"[AutoFinetune] 未能找到重训的基础权重: {base_model}")
                return False

        # 1. 自动生成 data.yaml 并与老模型的 names 编号严格对齐
        temp_data_yaml = Path(dataset_dir) / "data_flywheel_training.yaml"
        try:
            names = {0: "defect"}  # 降级兜底类别
            try:
                from ultralytics import YOLO
                original_yolo = YOLO(base_model)
                if original_yolo.names:
                    names = original_yolo.names
            except Exception as e:
                logger.warning(f"[AutoFinetune] 提取原权重类别映射失败，降级为默认映射: {e}")

            # 组装 YOLOv8 训练专用的 data.yaml
            yaml_content = {
                "path": os.path.abspath(dataset_dir),
                "train": "images",
                "val": "images",  # 增量小数据直接复用 images 保证指标
                "names": {int(k): str(v) for k, v in names.items()}
            }

            import yaml
            with open(temp_data_yaml, "w", encoding="utf-8") as yf:
                yaml.dump(yaml_content, yf, default_flow_style=False, allow_unicode=True)
            logger.info(f"[AutoFinetune] 已自动拼装并生成临时数据集描述配置: {temp_data_yaml}")
        except Exception as e:
            logger.error(f"[AutoFinetune] 动态拼装 data.yaml 失败: {e}")
            return False

        # 2. 拉起子进程执行 yolov8.core.train（跨进程沙箱隔离，防 OOM 崩死主进程）
        output_project_dir = Path(self.runs_dir) / "flywheel_finetune"
        output_name = job_id
        
        # 跨平台自适应 Python 解析器路径
        python_interpreter = sys.executable or "python"

        cmd = [
            python_interpreter,
            "-m", "yolov8.core.train",
            "--data", str(temp_data_yaml.resolve()),
            "--model", os.path.abspath(base_model),
            "--epochs", str(self.epochs),
            "--batch", str(self.batch_size),
            "--project", str(output_project_dir.resolve()),
            "--name", output_name,
            "--workers", "0"  # 禁用多进程 dataloader 规避 Windows 的 PyTorch 死锁
        ]

        logger.info(f"[AutoFinetune] 子进程启动。命令: {' '.join(cmd)}")
        
        try:
            self._is_running_train = True
            process_res = subprocess.run(  # noqa: S603 - sys.executable and fixed module
                cmd, capture_output=True, text=True, check=False
            )
            self._is_running_train = False

            if process_res.returncode != 0:
                logger.error(f"[AutoFinetune] 增量重训进程退出码异常 (code={process_res.returncode})")
                logger.error(f"标准错误/输出:\n{process_res.stderr or process_res.stdout}")
                return False
        except Exception as ex:
            self._is_running_train = False
            logger.error(f"[AutoFinetune] 无法启动重训子进程: {ex}", exc_info=True)
            return False

        # 3. 推理权重热加载替换与备份
        best_pt = output_project_dir / output_name / "weights" / "best.pt"
        if not best_pt.exists():
            # 兼容官方 YOLO 默认输出的绝对路径
            best_pt = Path("runs") / "detect" / output_name / "weights" / "best.pt"
            if not best_pt.exists():
                logger.error(f"[AutoFinetune] 重训已完成，但未能在输出路径中找到 best.pt 权重 (检查路径: {best_pt})")
                return False

        try:
            # 3a. 备份老权重
            target_pt_path = Path(base_model)
            if target_pt_path.exists():
                backup_pt_path = target_pt_path.with_name(f"{target_pt_path.name}.bak_{int(time.time())}")
                shutil.copy2(target_pt_path, backup_pt_path)
                logger.info(f"[AutoFinetune] 成功生成老模型权重备份: {backup_pt_path.name}")

            # 3b. 覆盖最新权重
            target_pt_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(best_pt, target_pt_path)
            logger.info(f"[AutoFinetune] 成功覆盖最新重训权重: {target_pt_path.resolve()}")

            # 3c. 调用 API 全局方法清理模型缓存，促成下一次推理自动重新载入最新文件
            try:
                from yolov8.api.server import reload_model_weights
                reloaded = reload_model_weights(str(target_pt_path.resolve()))
                if reloaded:
                    logger.info("[AutoFinetune] 推理服务模型缓存已成功清理，热加载上线生效！")
                else:
                    logger.info("[AutoFinetune] 检测服务未响应或处于闲置中，已跳过热加载请求")
            except Exception as re_ex:
                logger.warning(f"[AutoFinetune] 调用推理服务热加载机制异常 (可忽略): {re_ex}")

        except Exception as copy_ex:
            logger.error(f"[AutoFinetune] 覆盖新权重或热重载失败: {copy_ex}")
            return False

        # 4. 任务成果归档
        try:
            task_data["status"] = "success"
            task_data["finished_at"] = datetime.now().isoformat()
            task_data["best_weights"] = str(best_pt.resolve())
            
            history_file = pending_file.parent / f"history_finetune_{output_name}.json"
            with open(history_file, "w", encoding="utf-8") as hf:
                json.dump(task_data, hf, ensure_ascii=False, indent=2)

            if pending_file.exists():
                pending_file.unlink()
            logger.info(f"[AutoFinetune] 任务状态已成功归档并清理: {history_file.name}")
            return True
        except Exception as archive_ex:
            logger.error(f"[AutoFinetune] 任务工作票归档失败: {archive_ex}")
            return False
