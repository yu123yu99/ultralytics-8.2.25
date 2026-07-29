# -*- coding: utf-8 -*-
import json
import pytest
from unittest.mock import MagicMock, patch
from yolov8.data.auto_finetune_executor import AutoFinetuneExecutor, _get_gpu_utilization

class MockConfig:
    def __init__(self, data):
        self.data = data
    def get(self, key, default=None):
        keys = key.split('.')
        val = self.data
        for k in keys:
            if isinstance(val, dict) and k in val:
                val = val[k]
            else:
                return default
        return val


@pytest.fixture
def temp_workspace(tmp_path):
    # 创建临时 runs/flywheel 目录
    flywheel_dir = tmp_path / "runs" / "flywheel"
    flywheel_dir.mkdir(parents=True, exist_ok=True)
    
    # 创建临时数据集目录
    dataset_dir = tmp_path / "dataset"
    dataset_dir.mkdir(parents=True, exist_ok=True)
    (dataset_dir / "images").mkdir(exist_ok=True)
    (dataset_dir / "labels").mkdir(exist_ok=True)
    
    # 创建 Mock 原模型权重
    weight_path = tmp_path / "yolov8n.pt"
    weight_path.write_text("mock model weights", encoding="utf-8")
    
    return {
        "root": tmp_path,
        "flywheel_dir": flywheel_dir,
        "dataset_dir": dataset_dir,
        "weight_path": weight_path
    }


def test_gpu_utilization_detection():
    # 1. 模拟 pynvml 成功
    mock_pynvml = MagicMock()
    mock_rates = MagicMock()
    mock_rates.gpu = 15
    mock_pynvml.nvmlDeviceGetUtilizationRates.return_value = mock_rates
    
    with patch.dict("sys.modules", {"pynvml": mock_pynvml}):
        assert _get_gpu_utilization() == 15.0
        mock_pynvml.nvmlInit.assert_called_once()
        mock_pynvml.nvmlShutdown.assert_called_once()

    # 2. 模拟 pynvml 导入失败，降级 nvidia-smi 成功
    with patch.dict("sys.modules", {"pynvml": None}), \
         patch("yolov8.data.auto_finetune_executor.resolve_executable", return_value="/trusted/nvidia-smi"), \
         patch("subprocess.run") as mock_run:
        
        mock_run.return_value = MagicMock(returncode=0, stdout=" 35 \n")
        assert _get_gpu_utilization() == 35.0
        mock_run.assert_called_once()

    # 3. 模拟全部失败，兜底为 0.0
    with patch.dict("sys.modules", {"pynvml": None}), \
         patch("yolov8.data.auto_finetune_executor.resolve_executable", return_value="/trusted/nvidia-smi"), \
         patch("subprocess.run", side_effect=RuntimeError):
        
        assert _get_gpu_utilization() == 0.0


def test_gpu_utilization_releases_nvml_after_probe_failure():
    mock_pynvml = MagicMock()
    mock_pynvml.nvmlDeviceGetUtilizationRates.side_effect = RuntimeError("probe failed")

    with patch.dict("sys.modules", {"pynvml": mock_pynvml}), \
         patch("yolov8.data.auto_finetune_executor.resolve_executable", return_value="/trusted/nvidia-smi"), \
         patch("subprocess.run", side_effect=RuntimeError("fallback failed")):
        assert _get_gpu_utilization() == 0.0

    mock_pynvml.nvmlShutdown.assert_called_once()


def test_executor_disabled_by_default():
    cfg = MockConfig({"auto_finetune": {"enabled": False}})
    AutoFinetuneExecutor._instance = None
    executor = AutoFinetuneExecutor.instance(cfg)
    assert executor.enabled is False
    assert executor.start() is False


def test_executor_check_and_execute_flow(temp_workspace):
    # 模拟 test_mode 开启，使得时间与 GPU 负载检测直接通过
    cfg_data = {
        "auto_finetune": {
            "enabled": True,
            "test_mode": True,
            "epochs": 2,
            "batch_size": 4
        },
        "paths": {
            "runs_dir": str(temp_workspace["root"] / "runs")
        },
        "model": {
            "path": str(temp_workspace["weight_path"])
        }
    }
    cfg = MockConfig(cfg_data)
    
    AutoFinetuneExecutor._instance = None
    executor = AutoFinetuneExecutor(cfg)
    
    # 1. 没有任务文件，不应该触发
    executor._check_and_execute()
    assert executor.is_running() is False
    
    # 2. 写入 pending_finetune.json
    pending_file = temp_workspace["flywheel_dir"] / "pending_finetune.json"
    task_info = {
        "job_id": "test_job_123",
        "dataset_dir": str(temp_workspace["dataset_dir"]),
        "base_model": str(temp_workspace["weight_path"]),
        "status": "pending"
    }
    with open(pending_file, "w", encoding="utf-8") as f:
        json.dump(task_info, f)
        
    # 模拟 YOLO 类的 names 提取以及 subprocess.run 运行成功
    mock_yolo_instance = MagicMock()
    mock_yolo_instance.names = {0: "defect_class"}
    
    # 我们需要在 runs/flywheel_finetune/test_job_123/weights/best.pt 模拟生成 best.pt 权重
    best_weights_dir = temp_workspace["root"] / "runs" / "flywheel_finetune" / "test_job_123" / "weights"
    
    def fake_subprocess_run(*args, **kwargs):
        # 模拟生成最佳权重
        best_weights_dir.mkdir(parents=True, exist_ok=True)
        (best_weights_dir / "best.pt").write_text("new trained best weights", encoding="utf-8")
        return MagicMock(returncode=0, stdout="success", stderr="")

    with patch("ultralytics.YOLO", return_value=mock_yolo_instance), \
         patch("subprocess.run", side_effect=fake_subprocess_run) as mock_run, \
         patch("yolov8.api.server.reload_model_weights") as mock_reload:
        
        mock_reload.return_value = True
        
        # 触发检测与重训
        executor._check_and_execute()
        
        # 验证 subprocess 被调用
        mock_run.assert_called_once()
        # 验证 API 热加载方法被调用，清除该路径的缓存
        mock_reload.assert_called_once_with(str(temp_workspace["weight_path"].resolve()))
        
        # 验证 pending 文件已被删除，并生成了 history 文件
        assert not pending_file.exists()
        history_files = list(temp_workspace["flywheel_dir"].glob("history_finetune_*.json"))
        assert len(history_files) == 1
        
        # 验证 history 里的 status 变为 success
        with open(history_files[0], "r", encoding="utf-8") as hf:
            history_data = json.load(hf)
            assert history_data["status"] == "success"
            assert "finished_at" in history_data
            
        # 验证新权重已覆盖老模型权重
        new_weight_content = temp_workspace["weight_path"].read_text(encoding="utf-8")
        assert new_weight_content == "new trained best weights"
        
        # 验证备份了老权重
        backup_files = list(temp_workspace["root"].glob("yolov8n.pt.bak_*"))
        assert len(backup_files) == 1
        assert backup_files[0].read_text(encoding="utf-8") == "mock model weights"
