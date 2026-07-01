#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
【数据版本控制与快照打片打标管理 - Backend】
如 Git 一样管理图像数据集。提供 zip 打包、版本元数据 json 写入，可轻松回溯一周前未污染的底库状态。
"""

import os
import json
import time
import shutil
import zipfile
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

class DatasetVersionManager:
    """管理针对某一根文件夹的 Zip 快照系统"""
    
    def __init__(self, root_dataset_path: str, snapshot_repo_dir: str = "dataset_snapshots"):
        self.root_data = Path(root_dataset_path)
        self.repo_dir = Path(snapshot_repo_dir)
        self.repo_dir.mkdir(parents=True, exist_ok=True)

    def _new_version_id(self) -> str:
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        base_id = f"v_{timestamp}"
        version_id = base_id
        suffix = 1
        while (self.repo_dir / f"{version_id}.zip").exists() or (self.repo_dir / f"{version_id}.json").exists():
            version_id = f"{base_id}_{suffix}"
            suffix += 1
        return version_id
        
    def create_snapshot(self, message: str = "Auto-snapshot"):
        """将当前目录压成 zip，并记录 Meta"""
        if not self.root_data.exists():
            return {"error": f"底层图库 {self.root_data} 不存在。"}
            
        version_id = self._new_version_id()
        
        zip_path = self.repo_dir / f"{version_id}.zip"
        meta_path = self.repo_dir / f"{version_id}.json"
        
        logger.info(f"[VersionManager] 正在对海量卷进行 Snapshot 打包 ({version_id}) -> {zip_path}")
        
        try:
            # 打包 zip
            with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
                for root_dir, dirs, files in os.walk(self.root_data):
                    for file in files:
                        abs_file = os.path.join(root_dir, file)
                        rel_file = os.path.relpath(abs_file, self.root_data)
                        zipf.write(abs_file, rel_file)
                        
            # 打包完成，测算大体信息
            file_count = sum([len(files) for _, _, files in os.walk(self.root_data)])
            size_mb = zip_path.stat().st_size / (1024 * 1024)
            
            meta = {
                "version_id": version_id,
                "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "message": message,
                "file_count": file_count,
                "zip_size_mb": round(size_mb, 2),
                "original_path": str(self.root_data)
            }
            
            with open(meta_path, 'w', encoding='utf-8') as f:
                json.dump(meta, f, indent=4, ensure_ascii=False)
                
            return meta
            
        except Exception as e:
            if zip_path.exists(): zip_path.unlink()
            return {"error": f"打包快照过程中崩溃: {e}"}

    def list_snapshots(self):
        """列出所有历史版本"""
        metas = []
        for mf in self.repo_dir.glob("*.json"):
            try:
                with open(mf, 'r', encoding='utf-8') as f:
                    metas.append(json.load(f))
            except Exception:
                pass
                
        return sorted(metas, key=lambda x: x['version_id'], reverse=True)
        
    def rollback_to(self, version_id: str):
        """破坏性恢复: 完全清空并利用对应版本的快照还原底库"""
        zip_path = self.repo_dir / f"{version_id}.zip"
        if not zip_path.exists():
            return {"error": f"在仓库中未找到对应载体: {zip_path}"}
            
        logger.warning(f"[VersionManager] 执行高危回滚动作! 目标版本: {version_id}")
        
        try:
            # 清理场地
            if self.root_data.exists():
                shutil.rmtree(self.root_data)
            self.root_data.mkdir(parents=True)
            
            # 释放快照
            with zipfile.ZipFile(zip_path, 'r') as zipf:
                zipf.extractall(self.root_data)
                
            return {"success": True, "message": f"成功回滚至 {version_id}"}
        except Exception as e:
            return {"error": f"回滚期间发生致命解压错误，图库可能已受损: {e}"}
