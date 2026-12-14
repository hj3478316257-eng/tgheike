# tgheike 🚀 AGPL-3.0 License
"""Anchor / 距离解码工具（Task Alignment 相关的最小必要部分）。

YOLO11 是 anchor-free 的：每个特征图格子中心作为一个 anchor point，
检测头输出的是「到格子中心的 ltrb 距离分布」，这里负责把分布解成真实坐标。
"""

from __future__ import annotations

import torch


def make_anchors(feats, strides, grid_cell_offset: float = 0.5):
    """由多尺度特征图生成 anchor 中心点与对应的 stride。

    Args:
        feats: list[Tensor]，每项形状 (b, c, h, w)。
        strides: 每个尺度对应的下采样倍数。
        grid_cell_offset: 格子内偏移，0.5 表示取格子中心。

    Returns:
        (anchor_points (N,2) 的 xy，stride_tensor (N,1))
    """
    assert feats is not None
    dtype, device = feats[0].dtype, feats[0].device
    anchor_points, stride_tensor = [], []
    for i, stride in enumerate(strides):
        h, w = feats[i].shape[2:]
        sx = torch.arange(w, device=device) + grid_cell_offset
        sy = torch.arange(h, device=device) + grid_cell_offset
        sy, sx = torch.meshgrid(sy, sx, indexing="ij")
        anchor_points.append(torch.stack((sx, sy), -1).view(-1, 2))
        stride_tensor.append(torch.full((h * w, 1), stride, dtype=dtype, device=device))
    return torch.cat(anchor_points), torch.cat(stride_tensor)


def dist2bbox(distance: torch.Tensor, anchor_points: torch.Tensor, xywh: bool = True, dim: int = -1):
    """ltrb 距离 -> 框坐标（默认 xywh，dim=1 时按通道切分）。"""
    lt, rb = distance.chunk(2, dim)
    x1y1 = anchor_points - lt
    x2y2 = anchor_points + rb
    if xywh:
        c_xy = (x1y1 + x2y2) / 2
        wh = x2y2 - x1y1
        return torch.cat([c_xy, wh], dim)
    return torch.cat((x1y1, x2y2), dim)


def bbox2dist(anchor_points: torch.Tensor, bbox: torch.Tensor, reg_max: int | None = None):
    """框坐标 -> ltrb 距离（训练时用，这里保留接口）。"""
    x1y1, x2y2 = bbox.chunk(2, -1)
    if reg_max is not None:
        x2y2 = x2y2.clamp(max=reg_max - 0.01)
    return torch.cat((anchor_points - x1y1, x2y2 - anchor_points), -1).clamp(0, reg_max - 0.01 if reg_max else None)
