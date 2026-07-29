#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Dataset split, merge, and deduplication worker threads."""

from __future__ import annotations

from typing import Any

from yolov8.data.dataset_merger import DatasetMerger
from yolov8.data.dataset_split_config import DatasetSplitSettings
from yolov8.data.deduplicator import Deduplicator
from yolov8.data.splitter import DatasetSplitter, resolve_dataset_source_dirs
from yolov8.gui.widgets.dataset_page_workers_common import Path, QThread, Signal, logger


class _SplitMergeThread(QThread):
    log_msg = Signal(str)
    progress = Signal(int)
    finished_ok = Signal()
    cancelled = Signal(str)
    error_occurred = Signal(str)

    def __init__(
        self,
        mode: str,
        dir_a: str,
        dir_b: str,
        out_dir: str,
        train_r: float,
        val_r: float,
        test_r: float,
        parent=None,
        *,
        cfg: Any = None,
    ):
        super().__init__(parent)
        if mode not in {"split", "merge"}:
            raise ValueError(f"Unsupported dataset operation: {mode}")
        self._mode = mode
        self._dir_a = Path(dir_a)
        self._dir_b = Path(dir_b) if dir_b else None
        self._out_dir = Path(out_dir) if out_dir else None
        self._train_r = train_r
        self._val_r = val_r
        self._test_r = test_r
        self._cfg = cfg

    def run(self) -> None:
        try:
            if self._mode == "split":
                self._do_split()
                return
            self._do_merge()
        except Exception as exc:
            logger.exception("SplitMerge worker failed: %s", exc)
            self._report_failure(str(exc))

    def _report_failure(self, message: str) -> None:
        if self.isInterruptionRequested() and "cancel" in message.casefold():
            self.cancelled.emit("数据集操作已取消")
            return
        self.error_occurred.emit(message)

    def _default_split_output(
        self,
        dataset_dir: Path,
        image_dir: Path,
        label_dir: Path,
        settings: DatasetSplitSettings,
    ) -> Path:
        root = dataset_dir.resolve()
        if image_dir.resolve() == root and label_dir.resolve() == root:
            return root.parent / f"{root.name}{settings.gui_output_dirname}"
        if root.name.casefold() == "images":
            return root.parent / settings.gui_output_dirname
        return root / settings.gui_output_dirname

    def _on_split_progress(self, current: int, total: int, stage: str) -> None:
        if total <= 0:
            return
        base, span = (0, 45) if stage == "index" else (45, 54)
        self.progress.emit(base + int(current / total * span))

    def _do_split(self) -> None:
        settings = DatasetSplitSettings.from_config(self._cfg)
        image_dir, label_dir = resolve_dataset_source_dirs(
            self._dir_a,
            cfg=self._cfg,
        )
        output_dir = self._out_dir or self._default_split_output(
            self._dir_a,
            image_dir,
            label_dir,
            settings,
        )
        splitter = DatasetSplitter(
            str(image_dir),
            str(label_dir),
            str(output_dir),
            use_hardlinks=settings.use_hardlinks,
            cfg=self._cfg,
            overwrite=settings.overwrite,
        )
        result = splitter.split_dataset(
            self._train_r,
            self._val_r,
            self._test_r,
            random_seed=settings.random_seed,
            overwrite=settings.overwrite,
            should_cancel=self.isInterruptionRequested,
            progress=self._on_split_progress,
        )
        if not result.get("success"):
            self._report_failure(str(result.get("error") or "数据集切分失败"))
            return
        counts = result.get("split_counts", {})
        for split_name in ("train", "val", "test"):
            self.log_msg.emit(
                f"{split_name}: {int(counts.get(split_name, 0))} 对样本"
            )
        if result.get("status") == "unchanged":
            self.log_msg.emit("输入与现有切分结果一致，已复用验证通过的输出。")
        self.log_msg.emit(f"切分输出: {result.get('output_dir', output_dir)}")
        self.log_msg.emit(f"清单文件: {result.get('manifest_file', '')}")
        self.progress.emit(100)
        self.finished_ok.emit()

    def _do_merge(self) -> None:
        output_dir = self._out_dir
        if output_dir is None or self._dir_b is None:
            self.error_occurred.emit("合并模式需要同时提供数据集 B 和输出目录")
            return
        result = DatasetMerger(
            self._dir_a,
            self._dir_b,
            output_dir,
            cfg=self._cfg,
        ).merge(should_cancel=self.isInterruptionRequested)
        if not result.get("success"):
            self._report_failure(str(result.get("error") or "数据集合并失败"))
            return
        for split_name, count in result.get("split_counts", {}).items():
            self.log_msg.emit(f"{split_name}: {int(count)} 对样本")
        if result.get("status") == "unchanged":
            self.log_msg.emit("输入与现有合并结果一致，已复用验证通过的输出。")
        if not result.get("data_yaml_created"):
            self.log_msg.emit("源数据集未提供类别元数据，因此未生成 data.yaml。")
        self.log_msg.emit(f"合并输出: {result.get('output_dir', output_dir)}")
        self.log_msg.emit(f"清单文件: {result.get('manifest_file', '')}")
        self.finished_ok.emit()


class _DeduplicationThread(QThread):
    progress = Signal(int)
    finished_ok = Signal(list)
    cancelled = Signal(str)
    error_occurred = Signal(str)

    def __init__(
        self,
        img_dir: str,
        threshold: int | None = None,
        parent=None,
        *,
        cfg: Any = None,
    ) -> None:
        super().__init__(parent)
        self._img_dir = Path(img_dir)
        self._threshold = threshold
        self._cfg = cfg

    def _on_progress(self, current: int, total: int, stage: str) -> None:
        if total <= 0:
            return
        base, span = (0, 60) if stage == "decode" else (60, 39)
        self.progress.emit(base + int(current / total * span))

    def run(self) -> None:
        try:
            result = Deduplicator(str(self._img_dir), cfg=self._cfg).find_duplicates(
                phash_threshold=self._threshold,
                progress=self._on_progress,
                should_cancel=self.isInterruptionRequested,
            )
            if not result.get("success"):
                message = str(result.get("error") or "重复图片扫描失败")
                if self.isInterruptionRequested() and "cancel" in message.casefold():
                    self.cancelled.emit("重复图片扫描已取消")
                else:
                    self.error_occurred.emit(message)
                return
            self.progress.emit(100)
            self.finished_ok.emit(list(result.get("duplicate_groups", [])))
        except Exception as exc:
            logger.exception("Deduplication worker failed: %s", exc)
            message = str(exc)
            if self.isInterruptionRequested() and "cancel" in message.casefold():
                self.cancelled.emit("重复图片扫描已取消")
            else:
                self.error_occurred.emit(message)


class _DedupRemovalThread(QThread):
    finished_ok = Signal(dict)
    cancelled = Signal(str)
    error_occurred = Signal(str)

    def __init__(
        self,
        img_dir: str,
        selected: list[str],
        parent=None,
        *,
        labels_dir: str | None = None,
        cfg: Any = None,
    ) -> None:
        super().__init__(parent)
        self._img_dir = img_dir
        self._selected = list(selected)
        self._labels_dir = labels_dir
        self._cfg = cfg

    def run(self) -> None:
        try:
            result = Deduplicator(
                self._img_dir,
                cfg=self._cfg,
            ).quarantine_duplicates(
                self._selected,
                self._labels_dir,
                should_cancel=self.isInterruptionRequested,
            )
            if not result.get("success"):
                message = str(result.get("error") or "重复图片隔离失败")
                if self.isInterruptionRequested() and "cancel" in message.casefold():
                    self.cancelled.emit("重复图片隔离已取消")
                else:
                    self.error_occurred.emit(message)
                return
            self.finished_ok.emit(result)
        except Exception as exc:
            logger.exception("Dedup removal worker failed: %s", exc)
            message = str(exc)
            if self.isInterruptionRequested() and "cancel" in message.casefold():
                self.cancelled.emit("重复图片隔离已取消")
            else:
                self.error_occurred.emit(message)


class _DedupRestoreThread(QThread):
    finished_ok = Signal(dict)
    cancelled = Signal(str)
    error_occurred = Signal(str)

    def __init__(
        self,
        img_dir: str,
        quarantine_dir: str,
        parent=None,
        *,
        labels_dir: str | None = None,
        cfg: Any = None,
    ) -> None:
        super().__init__(parent)
        self._img_dir = img_dir
        self._quarantine_dir = quarantine_dir
        self._labels_dir = labels_dir
        self._cfg = cfg

    def run(self) -> None:
        try:
            result = Deduplicator(
                self._img_dir,
                cfg=self._cfg,
            ).restore_quarantine(
                self._quarantine_dir,
                self._labels_dir,
                should_cancel=self.isInterruptionRequested,
            )
            if not result.get("success"):
                message = str(result.get("error") or "重复图片恢复失败")
                if self.isInterruptionRequested() and "cancel" in message.casefold():
                    self.cancelled.emit("重复图片恢复已取消")
                else:
                    self.error_occurred.emit(message)
                return
            self.finished_ok.emit(result)
        except Exception as exc:
            logger.exception("Dedup restore worker failed: %s", exc)
            message = str(exc)
            if self.isInterruptionRequested() and "cancel" in message.casefold():
                self.cancelled.emit("重复图片恢复已取消")
            else:
                self.error_occurred.emit(message)


__all__ = [
    "_SplitMergeThread",
    "_DeduplicationThread",
    "_DedupRemovalThread",
    "_DedupRestoreThread",
]
