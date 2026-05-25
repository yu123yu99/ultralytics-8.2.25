import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from yolov8.core.inference.inference_engine import InferenceEngine
from yolov8.utils.config import get_config

print("1. Getting Config...")
cfg = get_config("config.yaml")

print("2. Instantiating Engine...")
engine = InferenceEngine(cfg)

print("3. Loading Model (yolov8n.pt)...")
engine.load("yolov8n.pt")

print("4. Done!")
