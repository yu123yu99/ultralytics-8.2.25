"""
yolov8/core/validator.py
"""
import logging
from yolov8.core.val import YOLOValidator as _YOLOValidator
from yolov8.utils.common.path import get_path_helper

logger = logging.getLogger(__name__)

class YOLOValidator(_YOLOValidator):
    def __init__(self, cfg) -> None:
        super().__init__(cfg)
        
    def run(self) -> None:
        """Entrypoint for main.py"""
        logger.info("[YOLOValidator Wrapper] Calling evaluate()")
        path_helper = get_path_helper()
        model_path = self.config.get("model.weights_path", default=None) or self.config.get("model.paths.val", default=None)
        model_path = model_path or str(path_helper.get_model_path("val"))
        data_config = (
            self.config.get("validation.data_config", default=None)
            or self.config.get("training.data_config", default=None)
            or str(path_helper.get_dataset_config())
        )
        self.evaluate(model_path, data_config=data_config)
