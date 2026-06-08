def test_legacy_config_snapshot_import_path_exports_manager():
    from yolov8.utils.config_snapshot import ConfigSnapshotManager
    from yolov8.utils.system.config_snapshot import ConfigSnapshotManager as SystemConfigSnapshotManager

    assert ConfigSnapshotManager is SystemConfigSnapshotManager
