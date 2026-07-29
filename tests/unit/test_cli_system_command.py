# -*- coding: utf-8 -*-
"""
YOLOv8 & VLM System Command and Profiler Unit Tests
职责：
  - 覆盖 SystemProfiler 系统诊断指标采集与分支评估。
  - 覆盖 SystemCommand 的不同指令派发与外部 Mock 调用逻辑。
"""
from __future__ import annotations
import argparse
import sys
import urllib.error
from unittest.mock import MagicMock, patch, mock_open

from yolov8.tools.system_profiler import SystemProfiler
from yolov8.commands.system import SystemCommand

# ==================== SystemProfiler 单元测试 ====================

def test_system_profiler_diag_cpu():
    profiler = SystemProfiler()
    with patch("psutil.cpu_percent", return_value=45.2) as mock_percent, \
         patch("psutil.cpu_count", return_value=8) as mock_count:
        cpu_report = profiler._diag_cpu()
        assert cpu_report["percent"] == 45.2
        assert cpu_report["cores"] == 8
        if sys.platform != "win32":
            assert isinstance(cpu_report["load_avg"], tuple) or isinstance(cpu_report["load_avg"], list)
        else:
            assert cpu_report["load_avg"] == [0, 0, 0]
        mock_percent.assert_called_once()
        mock_count.assert_called_once()

def test_system_profiler_diag_memory():
    profiler = SystemProfiler()
    mock_mem = MagicMock()
    mock_mem.total = 16 * 1024**3
    mock_mem.available = 8 * 1024**3
    mock_mem.percent = 50.0
    with patch("psutil.virtual_memory", return_value=mock_mem):
        mem_report = profiler._diag_memory()
        assert mem_report["total_gb"] == 16.0
        assert mem_report["available_gb"] == 8.0
        assert mem_report["percent"] == 50.0

def test_system_profiler_diag_gpu_nvml():
    profiler = SystemProfiler()
    
    mock_handle = MagicMock()
    mock_name = b"NVIDIA GeForce RTX 4090"
    mock_mem = MagicMock()
    mock_mem.total = 24 * 1024**3
    mock_mem.free = 12 * 1024**3
    mock_mem.used = 12 * 1024**3
    mock_util = MagicMock()
    mock_util.gpu = 65
    
    mock_pynvml = MagicMock()
    mock_pynvml.nvmlDeviceGetCount.return_value = 1
    mock_pynvml.nvmlDeviceGetHandleByIndex.return_value = mock_handle
    mock_pynvml.nvmlDeviceGetName.return_value = mock_name
    mock_pynvml.nvmlDeviceGetTemperature.return_value = 72
    mock_pynvml.nvmlDeviceGetMemoryInfo.return_value = mock_mem
    mock_pynvml.nvmlDeviceGetUtilizationRates.return_value = mock_util
    
    with patch.dict("sys.modules", {"pynvml": mock_pynvml}):
        gpu_report = profiler._diag_gpu()
        assert gpu_report["available"] is True
        assert len(gpu_report["devices"]) == 1
        dev = gpu_report["devices"][0]
        assert dev["name"] == "NVIDIA GeForce RTX 4090"
        assert dev["temperature"] == 72
        assert dev["vram_total_gb"] == 24.0
        assert dev["vram_free_gb"] == 12.0
        assert dev["vram_percent"] == 50.0
        assert dev["utilization_percent"] == 65
        mock_pynvml.nvmlShutdown.assert_called_once()


def test_system_profiler_diag_gpu_releases_nvml_after_partial_failure():
    profiler = SystemProfiler()
    mock_pynvml = MagicMock()
    mock_pynvml.nvmlDeviceGetCount.side_effect = RuntimeError("device query failed")

    with patch.dict("sys.modules", {"pynvml": mock_pynvml}), \
         patch("yolov8.tools.system_profiler.resolve_executable", side_effect=FileNotFoundError):
        gpu_report = profiler._diag_gpu()

    assert gpu_report == {"available": False, "devices": []}
    mock_pynvml.nvmlShutdown.assert_called_once()


def test_system_profiler_diag_io_uses_configured_runs_directory(tmp_path):
    runs_dir = tmp_path / "diagnostics"
    report = SystemProfiler(runs_dir=str(runs_dir))._diag_io()

    assert report["status"] in {"normal", "slow (I/O Bottleneck Risk)", "critical (Severe Disk I/O Latency)"}
    assert not (runs_dir / "profiler_io_test").exists()

def test_system_profiler_diag_gpu_nvidia_smi_fallback():
    profiler = SystemProfiler()
    
    mock_res = MagicMock()
    mock_res.stdout = "NVIDIA GeForce RTX 3080, 68, 45\n"
    
    mock_pynvml = MagicMock()
    mock_pynvml.nvmlInit.side_effect = Exception("NVML Load Failed")
    
    with patch.dict("sys.modules", {"pynvml": mock_pynvml}), \
         patch("yolov8.tools.system_profiler.resolve_executable", return_value="/trusted/nvidia-smi"), \
         patch("subprocess.run", return_value=mock_res) as mock_run:
        
        gpu_report = profiler._diag_gpu()
        assert gpu_report["available"] is True
        assert len(gpu_report["devices"]) == 1
        dev = gpu_report["devices"][0]
        assert dev["name"] == "NVIDIA GeForce RTX 3080"
        assert dev["temperature"] == 68.0
        assert dev["utilization_percent"] == 45.0
        assert dev["vram_total_gb"] == 0.0
        mock_run.assert_called_once()

def test_system_profiler_diag_io_normal():
    profiler = SystemProfiler()
    
    time_seq = []
    for i in range(10):
        time_seq.append(float(i))
        time_seq.append(float(i) + 0.005)
        
    with patch("time.perf_counter", side_effect=time_seq), \
         patch("pathlib.Path.mkdir"), \
         patch("builtins.open", mock_open()), \
         patch("os.fsync"), \
         patch("pathlib.Path.unlink"), \
         patch("pathlib.Path.rmdir"):
        
        io_report = profiler._diag_io()
        assert io_report["status"] == "normal"
        assert io_report["avg_write_latency_ms"] == 5.0
        assert io_report["max_write_latency_ms"] == 5.0

def test_system_profiler_diag_io_slow():
    profiler = SystemProfiler()
    
    time_seq = []
    for i in range(10):
        time_seq.append(float(i))
        time_seq.append(float(i) + 0.060)
        
    with patch("time.perf_counter", side_effect=time_seq), \
         patch("pathlib.Path.mkdir"), \
         patch("builtins.open", mock_open()), \
         patch("os.fsync"), \
         patch("pathlib.Path.unlink"), \
         patch("pathlib.Path.rmdir"):
        
        io_report = profiler._diag_io()
        assert "slow" in io_report["status"]
        assert io_report["avg_write_latency_ms"] == 60.0

def test_system_profiler_diag_api_healthy():
    profiler = SystemProfiler()
    
    mock_resp = MagicMock()
    mock_resp.status = 200
    mock_resp.__enter__.return_value = mock_resp
    
    time_seq = [10.0, 10.012]
    
    with patch("time.perf_counter", side_effect=time_seq), \
         patch("urllib.request.urlopen", return_value=mock_resp), \
         patch("yolov8.utils.config.get_config", return_value={"watchdog": {"health_url": "http://127.0.0.1:8000/health"}}):
        
        api_report = profiler._diag_api()
        assert api_report["status"] == "healthy"
        assert api_report["rtt_ms"] == 12.0

def test_system_profiler_diag_api_unreachable():
    profiler = SystemProfiler()
    
    with patch("urllib.request.urlopen", side_effect=urllib.error.URLError("Connection refused")), \
         patch("yolov8.utils.config.get_config", return_value={"watchdog": {"health_url": "http://127.0.0.1:8000/health"}}):
        
        api_report = profiler._diag_api()
        assert api_report["status"] == "unreachable"
        assert api_report["rtt_ms"] == -1.0

def test_system_profiler_run_diagnostics():
    profiler = SystemProfiler()
    
    with patch.object(profiler, "_diag_cpu", return_value={"percent": 10.0}) as m1, \
         patch.object(profiler, "_diag_memory", return_value={"percent": 20.0}) as m2, \
         patch.object(profiler, "_diag_gpu", return_value={"available": False}) as m3, \
         patch.object(profiler, "_diag_io", return_value={"status": "normal"}) as m4, \
         patch.object(profiler, "_diag_api", return_value={"status": "healthy"}) as m5:
        
        report = profiler.run_diagnostics()
        assert "timestamp" in report
        assert report["cpu"]["percent"] == 10.0
        assert report["memory"]["percent"] == 20.0
        assert report["gpu"]["available"] is False
        assert report["io_performance"]["status"] == "normal"
        assert report["api_latency"]["status"] == "healthy"
        assert isinstance(report["thread_count"], int)
        for diagnostic in (m1, m2, m3, m4, m5):
            diagnostic.assert_called_once_with()

# ==================== SystemCommand 单元测试 ====================

def test_system_command_profile():
    cmd = SystemCommand()
    parser = argparse.ArgumentParser()
    cmd.add_arguments(parser)
    args = parser.parse_args(["--action", "profile"])
    
    mock_report = {
        "timestamp": 1234567.89,
        "cpu": {"percent": 10.0, "cores": 4},
        "memory": {"percent": 40.0, "total_gb": 16.0, "available_gb": 9.6},
        "gpu": {"available": False, "devices": []},
        "io_performance": {"status": "normal", "avg_write_latency_ms": 5.0, "max_write_latency_ms": 6.0, "min_write_latency_ms": 4.0},
        "api_latency": {"status": "healthy", "rtt_ms": 10.0}
    }
    
    with patch("yolov8.utils.config.get_config", return_value={}), \
         patch("yolov8.tools.system_profiler.SystemProfiler.run_diagnostics", return_value=mock_report) as mock_run, \
         patch("yolov8.tools.system_profiler.SystemProfiler.print_terminal_report") as mock_print:
        
        res = cmd.execute(args)
        assert res == 0
        mock_run.assert_called_once()
        mock_print.assert_called_once_with(mock_report)

def test_system_command_watchdog_success():
    cmd = SystemCommand()
    parser = argparse.ArgumentParser()
    cmd.add_arguments(parser)
    args = parser.parse_args(["--action", "watchdog", "--config", "config.yaml"])
    
    with patch("yolov8.utils.config.get_config", return_value={}), \
         patch("os.path.exists", return_value=True), \
         patch("subprocess.run") as mock_run:
        
        res = cmd.execute(args)
        assert res == 0
        mock_run.assert_called_once()
        call_args = mock_run.call_args[0][0]
        assert "watchdog_daemon.py" in call_args[1]

def test_system_command_watchdog_missing_script():
    cmd = SystemCommand()
    parser = argparse.ArgumentParser()
    cmd.add_arguments(parser)
    args = parser.parse_args(["--action", "watchdog"])
    
    with patch("yolov8.utils.config.get_config", return_value={}), \
         patch("os.path.exists", return_value=False):
        
        res = cmd.execute(args)
        assert res == 1

def test_system_command_diagnose_success():
    cmd = SystemCommand()
    parser = argparse.ArgumentParser()
    cmd.add_arguments(parser)
    args = parser.parse_args(["--action", "diagnose"])
    
    mock_resp = MagicMock()
    mock_resp.status = 200
    mock_resp.__enter__.return_value = mock_resp
    
    with patch("yolov8.utils.config.get_config", return_value={"watchdog": {"health_url": "http://127.0.0.1:8000/health"}}), \
         patch("urllib.request.urlopen", return_value=mock_resp):
        
        res = cmd.execute(args)
        assert res == 0

def test_system_command_diagnose_failure():
    cmd = SystemCommand()
    parser = argparse.ArgumentParser()
    cmd.add_arguments(parser)
    args = parser.parse_args(["--action", "diagnose"])
    
    with patch("yolov8.utils.config.get_config", return_value={"watchdog": {"health_url": "http://127.0.0.1:8000/health"}}), \
         patch("urllib.request.urlopen", side_effect=urllib.error.URLError("Connection timed out")):
        
        res = cmd.execute(args)
        assert res == 1

def test_system_command_reset_cam_success():
    cmd = SystemCommand()
    parser = argparse.ArgumentParser()
    cmd.add_arguments(parser)
    args = parser.parse_args(["--action", "reset-cam"])
    
    mock_cm = MagicMock()
    
    with patch("yolov8.utils.config.get_config", return_value={}), \
         patch("yolov8.utils.common.env_config.get_config_manager", return_value=mock_cm):
        
        res = cmd.execute(args)
        assert res == 0
        mock_cm.set.assert_any_call("vision.camera.pitch_degrees", 10.0)
        mock_cm.set.assert_any_call("vision.camera.height_m", 1.0)
        mock_cm.save.assert_called_once()
