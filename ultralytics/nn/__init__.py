# tgheike 🚀 AGPL-3.0 License
"""网络构建入口。"""

from .tasks import BaseModel, DetectionModel, attempt_load, parse_model

__all__ = ("BaseModel", "DetectionModel", "attempt_load", "parse_model")
