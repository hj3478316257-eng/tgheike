# tgheike 🚀 AGPL-3.0 License
"""推理引擎。"""

from .model import Model, YOLO
from .predictor import DetectionPredictor

__all__ = ("Model", "YOLO", "DetectionPredictor")
