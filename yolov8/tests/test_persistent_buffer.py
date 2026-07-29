# -*- coding: utf-8 -*-
"""
yolov8/tests/test_persistent_buffer.py — 单元测试

覆盖测试：
  - PersistentBuffer 的初始化与本地目录创建
  - 任务追加写入与 read_all 获取
  - 最大容量溢出丢弃机制 (max_size)
  - 文件清除（clear）与 __len__
"""

import logging
from pathlib import Path
from typing import Any

from yolov8.utils.persistent_buffer import PersistentBuffer

def test_persistent_buffer_lifecycle(tmp_path: Path) -> None:
    # 1. Mock 一个简单的配置管理器
    class MockConfig:
        def get(self, key: str, default: Any = None) -> Any:
            if key == "paths.temp":
                return str(tmp_path)
            if key == "test_prefix.offline_buffer_max_size":
                return 3
            return default

    cfg = MockConfig()
    filename = "test_buffer_lifecycle.jsonl"
    buf = PersistentBuffer(key_prefix="test_prefix", cfg=cfg, filename=filename)

    # 2. 检查初始状态
    assert len(buf) == 0
    assert not buf.file_path.exists()
    # 3. 测试追加任务
    buf.append({"id": 1, "val": "A"})
    assert len(buf) == 1
    assert buf.file_path.exists()

    buf.append({"id": 2, "val": "B"})
    buf.append({"id": 3, "val": "C"})
    assert len(buf) == 3

    # 4. 测试读取任务
    items = buf.read_all()
    assert len(items) == 3
    assert items[0]["id"] == 1
    assert items[2]["val"] == "C"

    # 5. 测试超限处理（最大限制为 3 条，新增第 4 条时应丢弃 id=1）
    buf.append({"id": 4, "val": "D"})
    assert len(buf) == 3
    
    items_after = buf.read_all()
    assert items_after[0]["id"] == 2  # id=1 已被丢弃
    assert items_after[2]["id"] == 4

    # 6. 测试清除机制
    buf.clear()
    assert len(buf) == 0
    assert not buf.file_path.exists()


def test_persistent_buffer_reports_and_skips_malformed_records(tmp_path: Path, caplog) -> None:
    class MockConfig:
        def get(self, key: str, default: Any = None) -> Any:
            if key == "paths.temp":
                return str(tmp_path)
            return default

    file_path = tmp_path / "malformed_buffer.jsonl"
    file_path.write_text('{"id": 1}\nnot-json\n{"id": 2}\n', encoding="utf-8")

    with caplog.at_level(logging.WARNING, logger="yolov8.utils.persistent_buffer"):
        buffer = PersistentBuffer(
            key_prefix="test_prefix",
            cfg=MockConfig(),
            filename=file_path.name,
        )

    assert buffer.read_all() == [{"id": 1}, {"id": 2}]
    assert "Ignored 1 malformed records" in caplog.text
