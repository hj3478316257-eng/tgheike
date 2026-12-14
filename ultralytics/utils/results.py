# tgheike 🚀 AGPL-3.0 License
"""推理结果容器：Boxes / Results，以及最简绘图与保存。"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch

from .augment import imwrite


class Boxes:
    """检测框集合。data 形状为 (N, 6)：[x1, y1, x2, y2, conf, cls]，坐标为原图像素。"""

    def __init__(self, data: torch.Tensor, orig_shape: tuple[int, int]):
        self.data = data  # (N, 6)
        self.orig_shape = orig_shape  # (h, w)

    @property
    def xyxy(self) -> torch.Tensor:
        return self.data[:, :4]

    @property
    def conf(self) -> torch.Tensor:
        return self.data[:, 4]

    @property
    def cls(self) -> torch.Tensor:
        return self.data[:, 5]

    def __len__(self) -> int:
        return self.data.shape[0]

    def __repr__(self) -> str:
        return f"Boxes(n={len(self)}, data={self.data.shape})"


class Results:
    """单张图像的推理结果。

    Attributes:
        orig_img: 原图 (H, W, 3) BGR。
        path: 图像路径。
        names: {cls_id: name}
        boxes: Boxes 或 None。
        speed: {"preprocess": ms, "inference": ms, "postprocess": ms}
    """

    def __init__(self, orig_img, path: str | Path, names: dict, boxes: Boxes | None = None, speed: dict | None = None):
        self.orig_img = orig_img
        self.orig_shape = orig_img.shape[:2]
        self.path = str(path)
        self.names = names
        self.boxes = boxes
        self.speed = speed or {}

    def __len__(self) -> int:
        return 0 if self.boxes is None else len(self.boxes)

    def __repr__(self) -> str:
        return f"Results(path={Path(self.path).name}, boxes={len(self)})"

    # ------------------------------------------------------------------ 输出
    def verbose(self) -> str:
        """生成一段可读的检测摘要。"""
        if not len(self):
            return f"{Path(self.path).name}: 未检测到目标"
        lines = [f"{Path(self.path).name}: {len(self)} 个目标, {self.orig_shape[1]}x{self.orig_shape[0]} (WxH)"]
        for box in self.boxes.data.tolist():
            x1, y1, x2, y2, conf, cls = box
            lines.append(f"  {self.names.get(int(cls), int(cls)):<20} {conf:.3f}  [{x1:.1f}, {y1:.1f}, {x2:.1f}, {y2:.1f}]")
        return "\n".join(lines)

    def plot(self, line_width: int | None = None) -> np.ndarray:
        """在图像上画框和类别，返回新图（不修改 orig_img）。"""
        img = self.orig_img.copy()
        if not len(self):
            return img
        h, w = self.orig_shape
        line_width = line_width or max(round(sum(img.shape) / 2 * 0.003), 2)
        rng = np.random.default_rng(0)
        colors = rng.integers(64, 255, size=(max(len(self.names), 1), 3))  # 每个类别固定颜色

        for *xyxy, conf, cls in self.boxes.data.tolist():
            c = colors[int(cls) % len(colors)].tolist()
            p1, p2 = (int(xyxy[0]), int(xyxy[1])), (int(xyxy[2]), int(xyxy[3]))
            cv2.rectangle(img, p1, p2, c, thickness=line_width, lineType=cv2.LINE_AA)
            label = f"{self.names.get(int(cls), int(cls))} {conf:.2f}"
            t = max(line_width - 1, 1)
            (tw, th), _ = cv2.getTextSize(label, 0, fontScale=t / 3, thickness=t)
            y0 = max(p1[1] - th - 4, 0)
            cv2.rectangle(img, (p1[0], y0), (p1[0] + tw + 2, y0 + th + 4), c, -1, cv2.LINE_AA)
            cv2.putText(img, label, (p1[0] + 1, y0 + th), 0, t / 3, (255, 255, 255), thickness=t, lineType=cv2.LINE_AA)
        return img

    def save(self, filename: str | Path | None = None) -> str:
        """把可视化结果写到磁盘。"""
        filename = str(filename or Path(self.path).with_name(Path(self.path).stem + "_pred.jpg"))
        Path(filename).parent.mkdir(parents=True, exist_ok=True)
        imwrite(filename, self.plot())
        return filename
