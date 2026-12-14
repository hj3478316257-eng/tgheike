# tgheike 🚀 AGPL-3.0 License
"""预处理 / 数据增强：只实现推理链路必需的 letterbox 与图像读写缩放。

训练用的 mosaic、mixup、随机透视等还没重写（见 README 的进度表）。
"""

from __future__ import annotations

import cv2
import numpy as np


class LetterBox:
    """保持长宽比缩放到 imgsz，只补最小必要的边（对齐到 stride），不做正方形填充。

    auto=True（默认）时按 stride 取余补边：竖图只会左右补少量像素，
    这样比强行补成 640x640 少算很多无效区域，速度和精度都更好。
    """

    def __init__(self, new_shape=(640, 640), color=(114, 114, 114), auto: bool = True, scale_fill: bool = False, scaleup: bool = True, stride: int = 32):
        self.new_shape = new_shape
        self.color = color
        self.auto = auto
        self.scale_fill = scale_fill
        self.scaleup = scaleup
        self.stride = stride

    def __call__(self, labels: dict) -> dict:
        """labels 里需要 'img'（HWC BGR uint8），返回带 'ratio_pad' 的 labels。"""
        img = labels["img"]
        shape = img.shape[:2]  # (h, w)

        new_shape = self.new_shape
        if isinstance(new_shape, int):
            new_shape = (new_shape, new_shape)

        r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
        if not self.scaleup:  # 小图不放大
            r = min(r, 1.0)

        ratio = r, r
        new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))
        dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]

        if self.auto:  # 最小填充：只补到 stride 的整数倍
            dw, dh = dw % self.stride, dh % self.stride
        elif self.scale_fill:  # 直接拉伸
            dw, dh = 0.0, 0.0
            new_unpad = (new_shape[1], new_shape[0])
            ratio = new_shape[1] / shape[1], new_shape[0] / shape[0]

        dw, dh = dw / 2, dh / 2

        if shape[::-1] != new_unpad:  # resize
            img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)
        top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
        left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
        img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=self.color)

        labels["img"] = img
        labels["ratio_pad"] = (ratio, (left, top))
        return labels


def imread(path: str) -> np.ndarray:
    """读图，支持中文路径（cv2.imread 在 Windows 上对非 ASCII 路径不友好）。"""
    data = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"无法读取图像：{path}")
    return img


def imwrite(path: str, img: np.ndarray) -> bool:
    """写图，同样支持中文路径。"""
    ext = "." + str(path).rsplit(".", 1)[-1] if "." in str(path) else ".jpg"
    ok, buf = cv2.imencode(ext, img)
    if ok:
        buf.tofile(str(path))
    return ok
