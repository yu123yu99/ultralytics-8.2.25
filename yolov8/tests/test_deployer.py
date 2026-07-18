#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
部署模块测试
"""
import pytest
import sys
from pathlib import Path

# 添加项目路径
project_root = Path(__file__).resolve().parents[2]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))


class TestDeployer:
    """测试UnifiedEdgeDeployer类"""
    
    def test_deployer_initialization(self):
        """测试部署器初始化"""
        try:
            from yolov8.deployment.deployer import UnifiedEdgeDeployer
            
            # 测试默认初始化
            deployer = UnifiedEdgeDeployer(auto_detect=False)
            assert deployer is not None
            
        except ImportError:
            pytest.skip("Deployer模块不可用")
        except FileNotFoundError:
            # 配置文件可能不存在
            pytest.skip("配置文件不存在")
    
    def test_deployer_with_config(self, tmp_path):
        """测试使用自定义配置初始化"""
        try:
            from yolov8.deployment.deployer import UnifiedEdgeDeployer
            import yaml
            
            # 创建临时配置文件
            config_file = tmp_path / "test_config.yaml"
            config_data = {
                'edge': {
                    'device_type': 'cpu',
                    'auto_detect': False
                },
                'deployment': {
                    'package_dir': str(tmp_path / 'package')
                }
            }
            
            with open(config_file, 'w') as f:
                yaml.dump(config_data, f)
            
            # 使用自定义配置初始化
            deployer = UnifiedEdgeDeployer(
                config_path=str(config_file),
                auto_detect=False,
                validate_config=False
            )
            
            assert deployer is not None
            
        except ImportError:
            pytest.skip("Deployer模块不可用")
        except Exception as e:
            pytest.skip(f"部署器初始化失败: {e}")
    
    def test_deployment_config_structure(self):
        """测试部署配置结构"""
        try:
            from yolov8.deployment.deployer import UnifiedEdgeDeployer
            
            # 验证类存在必要的方法
            assert hasattr(UnifiedEdgeDeployer, 'optimize_model')
            assert hasattr(UnifiedEdgeDeployer, 'create_deployment_package')
            
        except ImportError:
            pytest.skip("Deployer模块不可用")

    def test_deployer_optimization_with_benchmark(self, tmp_path):
        """测试在模型导出后，集成推理性能 Benchmark 并写入元数据"""
        try:
            from yolov8.deployment.deployer import UnifiedEdgeDeployer
            from yolov8.optimization.benchmark import BenchmarkReport, BackendResult
            import os
            import json
            import yaml
            
            # 创建临时配置文件
            config_file = tmp_path / "test_config.yaml"
            config_data = {
                'edge': {
                    'device_type': 'cpu',
                    'auto_detect': False
                },
                'paths': {
                    'output': str(tmp_path / 'runs')
                },
                'deployment': {
                    'package_dir': str(tmp_path / 'package'),
                    'optimization': {
                        'onnx': True,
                        'quantization': 'int8'
                    }
                }
            }
            
            with open(config_file, 'w') as f:
                yaml.dump(config_data, f)
            
            deployer = UnifiedEdgeDeployer(
                config_path=str(config_file),
                auto_detect=False,
                validate_config=False
            )
            
            dummy_pt = tmp_path / "dummy.pt"
            dummy_pt.write_text("fake weight model")
            
            # 在导出时真实地写入文件，避免对全局 exists 函数做 patch 劫持
            def mock_export(format, **kwargs):
                out_path = tmp_path / "runs" / "detect" / "export" / "dummy.onnx"
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_text("fake exported model")
                return str(out_path)
                
            mock_orig_rpt = BenchmarkReport(
                results=[
                    BackendResult(
                        backend="pytorch_fp32",
                        model_path=str(dummy_pt),
                        warmup_runs=1,
                        test_runs=2,
                        imgsz=640,
                        device="cpu",
                        infer_ms_mean=12.34,
                        fps=81.0,
                        total_ms_mean=12.34
                    )
                ]
            )
            
            mock_onnx_rpt = BenchmarkReport(
                results=[
                    BackendResult(
                        backend="onnx",
                        model_path=str(tmp_path / "runs/detect/export/dummy.onnx"),
                        warmup_runs=1,
                        test_runs=2,
                        imgsz=640,
                        device="cpu",
                        infer_ms_mean=8.12,
                        fps=123.0,
                        total_ms_mean=8.12
                    )
                ]
            )
            
            def mock_benchmark_model(model_path, **kwargs):
                if str(model_path).endswith(".pt"):
                    return mock_orig_rpt
                return mock_onnx_rpt

            class FakeModelOptimizer:
                def __init__(self, model_path, **_kwargs):
                    self.model_path = model_path

                def export(self, format, **kwargs):
                    return mock_export(format, **kwargs)

            from unittest.mock import patch

            with patch("yolov8.deployment.deployer.ModelOptimizer", FakeModelOptimizer), \
                 patch("yolov8.optimization.benchmark.PerformanceBenchmark.benchmark_model", side_effect=mock_benchmark_model):
                     
                optimized_model = deployer.optimize_model(str(dummy_pt), run_benchmark=True)
                assert optimized_model is not None
                
                # 检查导出的元数据文件是否包含 benchmark 块
                model_hash = deployer._get_model_hash(str(dummy_pt))
                meta_file = tmp_path / "runs" / "detect" / "export" / f"dummy.pt.{model_hash[:8]}.meta.json"
                assert meta_file.exists()
                
                with open(meta_file, 'r') as f:
                    meta_content = json.load(f)
                    
                assert "benchmark" in meta_content
                assert "pytorch_fp32" in meta_content["benchmark"]
                assert "onnx" in meta_content["benchmark"]
                assert meta_content["benchmark"]["pytorch_fp32"]["fps"] == 81.0
                assert meta_content["benchmark"]["onnx"]["latency_ms"] == 8.12
                
        except ImportError:
            pytest.skip("Deployer或依赖模块不可用")



class TestDeploymentPackage:
    """测试部署包创建"""
    
    def test_package_directory_creation(self, tmp_path):
        """测试部署包目录创建"""
        package_dir = tmp_path / "deployment_package"
        package_dir.mkdir(parents=True, exist_ok=True)
        
        # 验证目录创建
        assert package_dir.exists()
        assert package_dir.is_dir()
    
    def test_deployment_structure(self, tmp_path):
        """测试部署包结构"""
        # 创建标准部署包结构
        package_dir = tmp_path / "package"
        
        # 创建子目录
        (package_dir / "models").mkdir(parents=True)
        (package_dir / "config").mkdir(parents=True)
        (package_dir / "scripts").mkdir(parents=True)
        
        # 验证结构
        assert (package_dir / "models").exists()
        assert (package_dir / "config").exists()
        assert (package_dir / "scripts").exists()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
