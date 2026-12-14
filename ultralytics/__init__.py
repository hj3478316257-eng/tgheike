# tgheike 🚀 AGPL-3.0 License
"""tgheike —— 一套从零重写的 YOLO11 检测实现。

对外 API 刻意与原版 Ultralytics 保持一致，因此：

    from ultralytics import YOLO

写法可以不改；但内部实现（网络构件、图构建器、推理引擎、后处理）都是本项目
自己的代码，便于按需裁剪、加日志、改结构。
"""

__version__ = "0.1.0"

from ultralytics.engine.model import Model, YOLO  # noqa: E402
from ultralytics.nn.tasks import DetectionModel  # noqa: E402

__all__ = ("__version__", "YOLO", "Model", "DetectionModel")
