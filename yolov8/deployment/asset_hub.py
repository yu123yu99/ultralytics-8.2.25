import os
import json
import hashlib
import logging
import requests
from pathlib import Path
from ultralytics import YOLO
from typing import Dict, List, Any, Optional

logger = logging.getLogger(__name__)

class AssetHub:
    """模型资产热更新系统 (Asset Hub)"""
    
    def __init__(self, target_path: str = "yolov8/weights", logger_override: Optional[logging.Logger] = None):
        self.logger = logger_override or logger
        self.target_path = (Path(os.getcwd()) / target_path)
        self.manifest_path = (Path(self.target_path) / "manifest.json")
        self.cloud_manifest_url = "https://raw.githubusercontent.com/ultralytics/assets/main/manifest.json" # 假定 URL
        
        if not os.path.exists(self.target_path):
            os.makedirs(self.target_path)

    def get_local_inventory(self) -> Dict[str, str]:
        """计算本地模型指纹清单"""
        inventory = {}
        for file in os.listdir(self.target_path):
            if file.endswith(".pt") or file.endswith(".engine"):
                file_path = (Path(self.target_path) / file)
                inventory[file] = self._calculate_sha256(file_path)
        return inventory

    def check_for_updates(self) -> List[str]:
        """检查模型更新与缺失项"""
        local_inv = self.get_local_inventory()
        updates_needed = []
        
        # 模拟从云端获取清单
        # 在真实场景下：response = requests.get(self.cloud_manifest_url).json()
        # 这里模拟一个由于 yolov8/weights/yolov8n.pt 是系统核心，我们确保它存在
        core_models = ["yolov8n.pt", "yolov8s.pt"]
        for model in core_models:
            if model not in local_inv:
                updates_needed.append(model)
                
        return updates_needed

    def hot_sync(self, models_to_sync: List[str]):
        """执行热同步"""
        for model_name in models_to_sync:
            cwd = os.getcwd()
            try:
                self.logger.info("Hot-syncing model asset: %s", model_name)
                # 切换目录确保 YOLO 下载至正确路径
                os.chdir(self.target_path)
                model = YOLO(model_name)
                del model
                self.logger.info("Model asset sync successful: %s", model_name)
            except Exception as e:
                self.logger.error("Model asset sync failed: %s (%s)", model_name, e, exc_info=True)
            finally:
                os.chdir(cwd)

    def _calculate_sha256(self, file_path: str) -> str:
        sha256_hash = hashlib.sha256()
        with open(file_path, "rb") as f:
            for byte_block in iter(lambda: f.read(4096), b""):
                sha256_hash.update(byte_block)
        return sha256_hash.hexdigest()

# 使用示例
if __name__ == "__main__":
    hub = AssetHub()
    missing = hub.check_for_updates()
    if missing:
        hub.hot_sync(missing)
