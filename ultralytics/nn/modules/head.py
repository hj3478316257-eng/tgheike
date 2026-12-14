# tgheike 🚀 AGPL-3.0 License
"""检测头 Detect。

YOLO11 是 anchor-free + DFL 的：每个尺度输出 (4*reg_max + nc) 通道，
box 分支预测 ltrb 的离散分布，cls 分支是 sigmoid 分数。
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from ...utils.tal import dist2bbox, make_anchors
from .block import DFL
from .conv import Conv, DWConv


class Detect(nn.Module):
    """YOLO 检测头，输出三个尺度（P3/8, P4/16, P5/32）的预测。"""

    export = False  # 导出模式：只返回解码后的张量
    dynamic = False  # 输入尺寸变化时重建 anchor
    shape = None
    anchors = torch.empty(0)
    strides = torch.empty(0)

    def __init__(self, nc: int = 80, reg_max: int = 16, end2end: bool = False, ch: tuple[int, ...] = ()):
        super().__init__()
        if end2end:
            # 免 NMS 的双头（YOLO26 风格）还没重写，这里只接受参数以兼容 YAML
            import warnings

            warnings.warn("end2end=True 尚未实现，已按常规双阶段 NMS 处理", stacklevel=2)
        self.end2end = False
        self.nc = nc  # 类别数
        self.nl = len(ch)  # 检测层数
        self.reg_max = reg_max  # DFL 的 bin 数
        self.no = nc + self.reg_max * 4  # 每个 anchor 的输出通道
        self.stride = torch.zeros(self.nl)  # 由 DetectionModel 在构建时填

        # 回归分支通道取 max(16, ch/4, 4*reg_max)；分类分支取 max(ch, min(nc,100))
        c2 = max((16, ch[0] // 4, self.reg_max * 4))
        c3 = max(ch[0], min(self.nc, 100))
        self.cv2 = nn.ModuleList(nn.Sequential(Conv(x, c2, 3), Conv(c2, c2, 3), nn.Conv2d(c2, 4 * self.reg_max, 1)) for x in ch)
        # 分类分支用深度可分离卷积堆叠，省参数（与官方 v11 权重结构一致）
        self.cv3 = nn.ModuleList(
            nn.Sequential(
                nn.Sequential(DWConv(x, x, 3), Conv(x, c3, 1)),
                nn.Sequential(DWConv(c3, c3, 3), Conv(c3, c3, 1)),
                nn.Conv2d(c3, self.nc, 1),
            )
            for x in ch
        )
        self.dfl = DFL(self.reg_max) if self.reg_max > 1 else nn.Identity()

    def forward(self, x: list[torch.Tensor]):
        """训练时返回三个尺度的原始预测；推理时返回解码后的 (B, 4+nc, A)。"""
        feats = [torch.cat((self.cv2[i](x[i]), self.cv3[i](x[i])), 1) for i in range(self.nl)]
        if self.training:
            return feats

        shape = feats[0].shape
        if self.dynamic or self.shape != shape:
            self.anchors, self.strides = (t.transpose(0, 1) for t in make_anchors(feats, self.stride, 0.5))
            self.shape = shape
        x_cat = torch.cat([xi.view(shape[0], self.no, -1) for xi in feats], 2)
        box, cls = x_cat.split((self.reg_max * 4, self.nc), 1)
        dbox = self.decode_bboxes(self.dfl(box), self.anchors.unsqueeze(0)) * self.strides
        y = torch.cat((dbox, cls.sigmoid()), 1)
        return y if self.export else (y, feats)

    def decode_bboxes(self, bboxes: torch.Tensor, anchors: torch.Tensor) -> torch.Tensor:
        """把 ltrb 距离解码成 (cx, cy, w, h)，以 stride 为单位。"""
        return dist2bbox(bboxes, anchors, xywh=True, dim=1)

    def bias_init(self) -> None:
        """按「图像中约有 5 个目标、80 类」的先验初始化分类偏置，需要 stride 已就绪。"""
        for a, b, s in zip(self.cv2, self.cv3, self.stride):
            a[-1].bias.data[:] = 2.0
            b[-1].bias.data[: self.nc] = math.log(5 / self.nc / (640 / s) ** 2)
