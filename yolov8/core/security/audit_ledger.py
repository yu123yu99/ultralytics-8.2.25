#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
分布式审计账本 (Audit Ledger)
实现基于哈希链的防篡改决策日志系统。
"""

import hashlib
import json
import logging
import time
from typing import Dict, List, Any, Optional
from pathlib import Path

logger = logging.getLogger(__name__)

class AuditLedger:
    """分布式防篡改审计账本"""
    
    def __init__(self, cfg=None, ledger_path: str = None):
        if cfg:
            path_str = cfg.get("security.audit_log_path", "logs/audit_ledger.jsonl")
            if not path_str.endswith(".jsonl"):
                path_str += "/audit_ledger.jsonl"
            self.ledger_path = Path(path_str)
        else:
            self.ledger_path = Path(ledger_path or "logs/audit_ledger.jsonl")
            
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        self.previous_hash = "0" * 64  # Genesis hash
        
        if self.ledger_path.exists():
            self._load_last_hash()

    def _load_last_hash(self):
        """加载最后一条记录的哈希值"""
        try:
            with open(self.ledger_path, 'r', encoding='utf-8') as f:
                lines = f.readlines()
                if lines:
                    last_record = json.loads(lines[-1])
                    self.previous_hash = last_record.get("hash", self.previous_hash)
        except Exception as _e:
            logger.debug("[AuditLedger] failed to load last hash: %s", _e, exc_info=True)
    def append_record(self, event_type: str, payload: Dict[str, Any]) -> str:
        """
        追加审计记录并生成哈希链
        Returns: 当前记录的哈希值
        """
        record = {
            "timestamp": time.time(),
            "event_type": event_type,
            "payload": payload,
            "prev_hash": self.previous_hash
        }
        
        # 计算当前记录哈希
        record_str = json.dumps(record, sort_keys=True, ensure_ascii=False)
        current_hash = hashlib.sha256(record_str.encode()).hexdigest()
        record["hash"] = current_hash
        
        # 持久化
        with open(self.ledger_path, 'a', encoding='utf-8') as f:
            f.write(json.dumps(record, ensure_ascii=False) + '\n')
            
        self.previous_hash = current_hash
        return current_hash

    def verify_integrity(self) -> bool:
        """验证整条链的完整性"""
        if not self.ledger_path.exists():
            return True
            
        prev_hash = "0" * 64
        with open(self.ledger_path, 'r', encoding='utf-8') as f:
            for line in f:
                record = json.loads(line)
                if record.get("prev_hash") != prev_hash:
                    return False
                    
                # 重新计算哈希验证
                stored_hash = record.pop("hash")
                computed_hash = hashlib.sha256(
                    json.dumps(record, sort_keys=True, ensure_ascii=False).encode()
                ).hexdigest()
                
                if stored_hash != computed_hash:
                    return False
                    
                prev_hash = stored_hash
                
        return True
