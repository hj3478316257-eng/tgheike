# tgheike 🚀 AGPL-3.0 License
"""卷积基础构件。

设计约束（重要）：模块里的子层命名必须与上游 checkpoint 的 state_dict 键一致
（conv / bn / act），否则预训练权重无法直接加载。所以这里的命名不是随意起的。
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


def autopad(k, p=None, d: int = 1):
    """根据 kernel/dilation 自动计算 same padding，支持 int 与 (h, w) 元组。"""
    if d > 1:
        k = d * (k - 1) + 1 if isinstance(k, int) else [d * (x - 1) + 1 for x in k]
    if p is None:
        p = k // 2 if isinstance(k, int) else [x // 2 for x in k]
    return p


class Conv(nn.Module):
    """Conv2d + BatchNorm2d + 激活，YOLO 里最常用的单元。"""

    default_act = nn.SiLU()  # 全局默认激活，可在 parse_model 中按 yaml 覆盖

    def __init__(self, c1: int, c2: int, k=1, s=1, p=None, g: int = 1, d: int = 1, act=True):
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, autopad(k, p, d), groups=g, dilation=d, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = self.default_act if act is True else act if isinstance(act, nn.Module) else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))

    def forward_fuse(self, x: torch.Tensor) -> torch.Tensor:
        """融合 BN 后的推理路径（export / fuse 时使用）。"""
        return self.act(self.conv(x))


class DWConv(Conv):
    """深度可分离卷积：groups = gcd(c1, c2)。"""

    def __init__(self, c1: int, c2: int, k=1, s=1, d: int = 1, act=True):
        super().__init__(c1, c2, k, s, g=math.gcd(c1, c2), d=d, act=act)


class Concat(nn.Module):
    """按通道维拼接多个张量。"""

    def __init__(self, dimension: int = 1):
        super().__init__()
        self.d = dimension

    def forward(self, x: list[torch.Tensor]) -> torch.Tensor:
        return torch.cat(x, self.d)
