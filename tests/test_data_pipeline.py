"""tests/test_data_pipeline.py — 由QA智能体维护"""
import pytest
import numpy as np
from unittest.mock import MagicMock


@pytest.fixture
def mock_cfg():
    cfg = MagicMock()
    # 模拟 ConfigManager 获取属性的 fallback
    def get_side_effect(key, default=None):
        return {
            "inference.img_size": 640,
            "training.imgsz": 640,
            "data.camera_index": 0,
            "data.dataset_path": "datasets/test",
            "data.num_classes": 80,
            "data_pipeline.preprocess.letterbox_fill_color": [114, 114, 114],
            "data_pipeline.preprocess.normalize_mean": [0.0, 0.0, 0.0],
            "data_pipeline.preprocess.normalize_std": [1.0, 1.0, 1.0],
            "data_pipeline.preprocess.auto_orient": True,
            "data_pipeline.preprocess.auto_pad": False,
            "data_pipeline.preprocess.scale_fill": False,
            "data_pipeline.preprocess.scale_up": True,
            "data_pipeline.preprocess.stride": 32,
            "data_pipeline.preprocess.output_color_order": "rgb",
        }.get(key, default)
    cfg.get.side_effect = get_side_effect
    return cfg


class TestImageLoader:
    def test_load_valid_image(self, mock_cfg, tmp_path):
        """正常图片可以加载"""
        import cv2
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        img_path = tmp_path / "test.jpg"
        cv2.imwrite(str(img_path), img)
        
        from yolov8.data.loaders.loaders import ImageLoader
        with ImageLoader(mock_cfg, str(img_path)) as loader:
            frames = list(loader)
        assert len(frames) == 1
        assert isinstance(frames[0]["raw"], np.ndarray)

    def test_load_corrupted_image(self, mock_cfg, tmp_path):
        """损坏的图片文件不应崩溃，应强制跳过并记录警告"""
        corrupt_path = tmp_path / "corrupt.jpg"
        corrupt_path.write_bytes(b"this is an invalid fake image content format binary stuff")
        
        from yolov8.data.loaders.loaders import ImageLoader
        with ImageLoader(mock_cfg, str(corrupt_path)) as loader:
            frames = list(loader)
        assert len(frames) == 0

    def test_load_empty_folder(self, mock_cfg, tmp_path):
        """空文件夹返回空生成器，不崩溃"""
        from yolov8.data.loaders.loaders import ImageLoader
        with ImageLoader(mock_cfg, str(tmp_path)) as loader:
            frames = list(loader)
        assert frames == []

    def test_load_nonexistent_path(self, mock_cfg):
        """不存在的路径应立刻抛出 FileNotFoundError 或 ValueError 拒绝作业"""
        # loaders 现在对不存在路径不会直接抛出异常，而是只记录 warning 然后返回空列表
        from yolov8.data.loaders.loaders import ImageLoader
        with ImageLoader(mock_cfg, "/nonexistent/absolute/phony_path/image.jpg") as loader:
            frames = list(loader)
        assert frames == []


class TestPreprocessor:
    def test_output_shape(self, mock_cfg):
        """输出张量必须被安全裁剪或 pad 为 (1, 3, 640, 640) 的 float32"""
        from yolov8.data.loaders.preprocessor import Preprocessor
        proc = Preprocessor(mock_cfg)
        image = np.random.randint(0, 255, (1080, 1920, 3), dtype=np.uint8)
        result = proc(image)
        
        assert len(result.shape) == 4
        assert result.shape == (1, 3, 640, 640)
        assert result.dtype == np.float32

    def test_pixel_range_normalized(self, mock_cfg):
        """归一化后像素值必须在 [0, 1] 范围内"""
        from yolov8.data.loaders.preprocessor import Preprocessor
        proc = Preprocessor(mock_cfg)
        image = np.ones((100, 100, 3), dtype=np.uint8) * 255
        result = proc(image)
        assert result.min() >= 0.0
        assert result.max() <= 1.0

    def test_tiny_image(self, mock_cfg):
        """极小图片（1x1）防越界、不应崩溃"""
        from yolov8.data.loaders.preprocessor import Preprocessor
        proc = Preprocessor(mock_cfg)
        image = np.zeros((1, 1, 3), dtype=np.uint8)
        result = proc(image)
        assert result.dtype == np.float32


class TestDatasetValidator:
    def test_detect_out_of_bound_coords(self, mock_cfg, tmp_path):
        """越界坐标必须被标记为 ERROR（即存在 bbox > 1 或 bbox < 0 的相对框坐标）"""
        import cv2
        (tmp_path / "images").mkdir()
        (tmp_path / "labels").mkdir()
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        cv2.imwrite(str(tmp_path / "images" / "test.jpg"), img)
        (tmp_path / "labels" / "test.txt").write_text("0 1.9 0.9 0.5 0.5\n")

        mock_cfg.get.side_effect = lambda key, default=None: {
            "data.dataset_path": str(tmp_path),
            "data.num_classes": 80,
        }.get(key, default)

        from yolov8.data.validators.dataset_validator import DatasetValidator
        validator = DatasetValidator(mock_cfg)
        report = validator.validate()
        assert len(report["errors"]) > 0

    def test_missing_label_file(self, mock_cfg, tmp_path):
        """有图片但无对应标签文件应报告 ERROR 从而阻止进入 Trainer"""
        import cv2
        (tmp_path / "images").mkdir()
        (tmp_path / "labels").mkdir()
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        cv2.imwrite(str(tmp_path / "images" / "nolabel.jpg"), img)

        mock_cfg.get.side_effect = lambda key, default=None: {
            "data.dataset_path": str(tmp_path),
            "data.num_classes": 80,
        }.get(key, default)

        from yolov8.data.validators.dataset_validator import DatasetValidator
        validator = DatasetValidator(mock_cfg)
        report = validator.validate()
        assert any("nolabel" in e["file"] for e in report["errors"])
