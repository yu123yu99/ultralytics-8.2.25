from __future__ import annotations

import sqlite3


class DetectionRecorderStorageMixin:
    def _get_connection(self):
        """
        获取数据库连接（增强版：新增连接池支持）

        Returns:
            数据库连接
        """
        if self._connection_pool:
            return self._connection_pool.pop()
        return sqlite3.connect(self.db_path)

    def _return_connection(self, conn):
        """
        归还数据库连接到池中（增强版：新增功能）

        Args:
            conn: 数据库连接
        """
        if len(self._connection_pool) < self._max_pool_size:
            self._connection_pool.append(conn)
        else:
            conn.close()

    def _init_database(self):
        """初始化数据库表结构"""
        conn = self._get_connection()
        cursor = conn.cursor()

        # 创建检测记录表
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS detections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                source_type TEXT NOT NULL,
                source_path TEXT,
                image_path TEXT,
                model_path TEXT,
                model_name TEXT,
                conf_threshold REAL,
                iou_threshold REAL,
                total_detections INTEGER,
                detection_data TEXT,
                processing_time REAL,
                fps REAL,
                device TEXT,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
        """
        )

        # 创建检测详情表（存储每个检测框的详细信息）
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS detection_details (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                detection_id INTEGER NOT NULL,
                class_id INTEGER,
                class_name TEXT,
                confidence REAL,
                bbox_x REAL,
                bbox_y REAL,
                bbox_w REAL,
                bbox_h REAL,
                area REAL,
                FOREIGN KEY (detection_id) REFERENCES detections(id)
            )
        """
        )

        # 创建索引以提升查询性能
        cursor.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_timestamp ON detections(timestamp)
        """
        )
        cursor.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_source_type ON detections(source_type)
        """
        )
        cursor.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_model_name ON detections(model_name)
        """
        )
        cursor.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_created_at ON detections(created_at)
        """
        )

        # ✅ 增强：创建统计表（用于快速查询统计信息）
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS detection_stats (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                stat_date TEXT NOT NULL,
                total_detections INTEGER DEFAULT 0,
                total_images INTEGER DEFAULT 0,
                avg_confidence REAL DEFAULT 0.0,
                top_classes TEXT,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                UNIQUE(stat_date)
            )
        """
        )
        cursor.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_detection_id ON detection_details(detection_id)
        """
        )
        cursor.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_class_name ON detection_details(class_name)
        """
        )

        conn.commit()
        self._return_connection(conn)
        self.logger.debug(f"数据库初始化完成: {self.db_path}")

    def _close_all_connections(self):
        """关闭所有数据库连接（增强版：新增功能）"""
        while self._connection_pool:
            conn = self._connection_pool.pop()
            try:
                conn.close()
            except Exception as _e:
                self.logger.debug("Detection recorder connection close failed: %s", _e, exc_info=True)

    def __enter__(self):
        """上下文管理器入口（增强版：新增功能）"""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """上下文管理器出口（增强版：新增功能）"""
        # 确保数据库连接被正确关闭
        self._close_all_connections()
        return False



__all__ = ["DetectionRecorderStorageMixin"]
