"""yolov8/cli/cli_parser.py"""
import argparse
import sys
import logging

from yolov8.utils.config import get_config

logger = logging.getLogger(__name__)

def parse_args():
    parser = argparse.ArgumentParser(description="YOLOv8 AI Engine CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # Train Command
    train_parser = subparsers.add_parser("train", help="Train the YOLO model")
    train_parser.add_argument("--data", type=str, help="Path to dataset config file")
    train_parser.add_argument("--epochs", type=int, help="Number of training epochs")
    train_parser.add_argument("--batch", type=int, help="Batch size")

    # Val Command
    val_parser = subparsers.add_parser("val", help="Validate the YOLO model")
    val_parser.add_argument("--data", type=str, help="Path to dataset config file")

    # Predict Command
    predict_parser = subparsers.add_parser("predict", help="Run inference")
    predict_parser.add_argument("--source", type=str, required=True, help="Input source (image/video/camera)")
    predict_parser.add_argument("--conf", type=float, help="Confidence threshold")

    # AutoML Command
    automl_parser = subparsers.add_parser("automl", help="Run AutoML hp search")

    # Parse args
    args = parser.parse_args()

    # Load configuration manager
    cfg = get_config()

    # Dispatch to specific module based on command
    if args.command == "train":
        if args.data:
            cfg._cfg["data"]["dataset_path"] = args.data
        if args.epochs:
            cfg._cfg["training"]["epochs"] = args.epochs
        if args.batch:
            cfg._cfg["training"]["batch_size"] = args.batch
            
        from yolov8.core.trainer import YOLOTrainer
        logger.info("Dispatching to YOLOTrainer...")
        trainer = YOLOTrainer(cfg)
        trainer.run()

    elif args.command == "val":
        if args.data:
            cfg._cfg["training"]["data_config"] = args.data
            
        from yolov8.core.validator import YOLOValidator
        logger.info("Dispatching to YOLOValidator...")
        validator = YOLOValidator(cfg)
        validator.run()

    elif args.command == "predict":
        if args.conf:
            cfg._cfg["inference"]["conf_threshold"] = args.conf
            
        from yolov8.core.inference_engine import InferenceEngine
        logger.info("Dispatching to InferenceEngine...")
        engine = InferenceEngine(cfg)
        # Assuming single image for demo
        import cv2
        img = cv2.imread(args.source)
        if img is not None:
            results = engine.predict(img)
            print("Predictions:", results)
        else:
            logger.error("Failed to load source image.")

    elif args.command == "automl":
        from yolov8.optimization.automl import create_automl_tuner
        logger.info("Dispatching to AutoMLTuner...")
        tuner = create_automl_tuner(cfg=cfg)
        best = tuner.search()
        tuner.apply_best_params_to_config("config.yaml")
        print("AutoML Best Params:", best.get("best_params"))

    else:
        parser.print_help()
        sys.exit(1)

if __name__ == "__main__":
    parse_args()
