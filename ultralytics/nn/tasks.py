# tgheike 🚀 AGPL-3.0 License
"""YAML -> nn.Sequential 的模型构建器，以及 BaseModel / DetectionModel。

这是整个库的核心：把几行 YAML 展开成一个带跳连（from/save 机制）的前向图。
与「动态子图」的实现方式不同，这里用 torch.nn.Sequential + 输出缓存，
好处是导出/推理都简单，代价是需要显式维护 save 列表。
"""

from __future__ import annotations

import contextlib
from copy import deepcopy

import torch
import torch.nn as nn

from ultralytics.nn.modules import (  # noqa: F401
    Attention,
    Bottleneck,
    C2PSA,
    C2f,
    C3,
    C3k,
    C3k2,
    DFL,
    PSABlock,
    SPPF,
    Concat,
    Conv,
    Detect,
    DWConv,
)
from ultralytics.utils import LOGGER, ROOT, make_divisible, yaml_load

# 参与 width/depth 缩放的「基础模块」
BASE_MODULES = frozenset({Conv, DWConv, Bottleneck, SPPF, C2PSA, C2f, C3, C3k, C3k2})
# 构造函数第二参数为 repeats 的模块
REPEAT_MODULES = frozenset({C2f, C3k2, C2PSA, C3, C3k})


def yaml_model_load(path: str | dict) -> dict:
    """加载模型 yaml；支持只给名字（如 'yolo11n.yaml'）时自动到 cfg/models 下找。"""
    from pathlib import Path

    if isinstance(path, dict):
        return deepcopy(path)
    p = Path(str(path))
    if not p.exists():  # 只给了名字，按 11/yolo11.yaml 这种约定去搜：逐字去掉尾部的 scale 字母
        stem = p.stem
        for cut in range(len(stem), 2, -1):
            hits = sorted((ROOT / "cfg" / "models").rglob(f"{stem[:cut]}.yaml"))
            if hits:
                p = hits[0]
                break
        else:
            raise FileNotFoundError(f"找不到模型配置文件：{path}")
    d = yaml_load(p)
    # 文件名里的尾字母即 scale，例如 yolo11n -> n
    scale = p.stem[-1]
    if d.get("scales") and scale in d["scales"]:
        d["scale"] = scale
    return d


def parse_model(d: dict, ch: int = 3, verbose: bool = True):
    """把模型 dict 展开成 (nn.Sequential, save_list)。

    Args:
        d: 模型配置（含 backbone / head / nc / scales）。
        ch: 输入通道数。
        verbose: 是否打印逐层信息。

    Returns:
        (model, save)：save 是所有被后续层引用的层索引（升序）。
    """
    import ast

    max_channels = float("inf")
    nc = d.get("nc")
    reg_max = d.get("reg_max", 16)
    end2end = d.get("end2end", False)
    depth, width = d.get("depth_multiple", 1.0), d.get("width_multiple", 1.0)
    scale = d.get("scale")
    if d.get("scales"):
        if not scale:
            scale = next(iter(d["scales"]))
            LOGGER.warning(f"未指定 scale，默认使用 '{scale}'")
        depth, width, max_channels = d["scales"][scale]

    if verbose:
        LOGGER.info(f"{'':>3}{'from':>12}{'n':>3}{'params':>10}  {'module':<42}{'arguments':<26}")

    ch = [ch]
    layers, save = [], []
    c2 = ch[-1]
    for i, (f, n, m, args) in enumerate(d["backbone"] + d["head"]):
        # 1) 解析模块名：nn.xxx 走 torch.nn，其余走本模块的全局名字
        m = getattr(torch.nn, m[3:]) if m.startswith("nn.") else globals()[m]
        if not (isinstance(m, type) and issubclass(m, nn.Module)):
            raise TypeError(f"模块 '{m}' 不是合法的网络层")

        # 2) 参数里的字符串尝试求值（例如 "nearest" 保持字符串，"False" 转 bool）
        for j, a in enumerate(args):
            if isinstance(a, str):
                with contextlib.suppress(ValueError):
                    args[j] = locals()[a] if a in locals() else ast.literal_eval(a)

        # 3) 深度缩放：只对 repeats>1 的层生效
        n_ = max(round(n * depth), 1) if n > 1 else n

        if m in BASE_MODULES:
            c1, c2 = ch[f], args[0]
            c2 = make_divisible(min(c2, max_channels) * width, 8)
            args = [c1, c2, *args[1:]]
            if m in REPEAT_MODULES:
                args.insert(2, n_)  # 把 repeats 传进构造函数
                n = 1
            if m is C3k2 and scale in {"m", "l", "x"}:
                args[3:4] = [True]  # 大模型用 C3k 内部块
        elif m is Concat:
            c2 = sum(ch[x] for x in f)
        elif m is Detect:
            args.extend([reg_max, end2end, [ch[x] for x in f]])
        elif m is torch.nn.BatchNorm2d:
            args = [ch[f]]
        else:  # nn.Upsample / nn.Identity 等不改变通道
            c2 = ch[f]

        # 4) 实例化（n>1 时套 Sequential）
        m_ = nn.Sequential(*(m(*args) for _ in range(n))) if n > 1 else m(*args)
        if m is SPPF and len(args) <= 3:
            # 兼容老 YAML（未显式给出激活配置）时，cv1 用默认激活
            for blk in (m_ if n > 1 else [m_]):
                blk.cv1.act = Conv.default_act

        m_.np = sum(p.numel() for p in m_.parameters())
        m_.i, m_.f, m_.type = i, f, str(m)[8:-2].replace("__main__.", "")

        if verbose:
            LOGGER.info(f"{i:>3}{f!s:>12}{n_:>3}{m_.np:>10.0f}  {m_.type:<42}{args!s:<26}")

        save.extend(x % i for x in ([f] if isinstance(f, int) else f) if x != -1)
        layers.append(m_)
        if i == 0:
            ch = []
        ch.append(c2)

    return nn.Sequential(*layers), sorted(set(save))


# ------------------------------------------------------------------------------------
# 模型基类
# ------------------------------------------------------------------------------------
class BaseModel(nn.Module):
    """所有模型的基类，负责按 save 列表做前向传播。"""

    def forward(self, x, profile: bool = False):
        """逐层前向，把 save 列表里的层输出缓存下来供跳连取用。"""
        y, dt = [], []
        for m in self.model:
            if m.f != -1:  # 需要跳连
                x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]
            x = m(x)
            y.append(x if m.i in self.save else None)
        return x

    def _apply(self, fn):
        """重写 _apply，保证 stride / anchors 等非参数张量也跟随设备迁移。"""
        self = super()._apply(fn)
        m = self.model[-1]
        if isinstance(m, Detect):
            m.stride = fn(m.stride)
            m.anchors = fn(m.anchors)
        return self

    def info(self, verbose: bool = True):
        """打印模型规模。"""
        n_p = sum(p.numel() for p in self.parameters())
        n_g = sum(p.numel() for p in self.parameters() if p.requires_grad)
        if verbose:
            LOGGER.info(f"模型: {len(self.model)} 层, {n_p:,} 参数, {n_g:,} 可训练")
        return n_p, n_g


class DetectionModel(BaseModel):
    """检测模型：加载 yaml、建图、推 stride、初始化权重。"""

    def __init__(self, cfg: str | dict = "yolo11.yaml", ch: int = 3, nc: int | None = None, verbose: bool = True):
        super().__init__()
        self.yaml = cfg if isinstance(cfg, dict) else yaml_model_load(cfg)
        self.yaml["channels"] = ch
        if nc and nc != self.yaml.get("nc"):
            LOGGER.info(f"覆盖 yaml 中的 nc={self.yaml.get('nc')} 为 nc={nc}")
            self.yaml["nc"] = nc
        self.model, self.save = parse_model(deepcopy(self.yaml), ch=ch, verbose=verbose)
        self.names = {i: f"{i}" for i in range(self.yaml["nc"])}
        self.inplace = self.yaml.get("inplace", True)

        # 推 stride：输入 256x256 走一遍前向，检测层特征图尺寸即 256/stride
        m = self.model[-1]
        if isinstance(m, Detect):
            s = 256
            self.model.eval()
            m.training = True  # 训练模式才会返回三尺度特征
            with torch.no_grad():
                feats = self.forward(torch.zeros(1, ch, s, s))
            m.stride = torch.tensor([s / x.shape[-2] for x in feats])
            self.stride = m.stride
            m.bias_init()
        else:
            self.stride = torch.tensor([32.0])
        self.model.train()

        _initialize_weights(self)
        self.info(verbose=verbose)


def _initialize_weights(model: nn.Module) -> None:
    """BN 的 eps/momentum 与 YOLO 约定对齐，并把 inplace 激活打开省显存。"""
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.eps = 1e-3
            m.momentum = 0.03
        elif isinstance(m, (nn.Hardswish, nn.LeakyReLU, nn.ReLU, nn.ReLU6, nn.SiLU)):
            m.inplace = True


def attempt_load(weights: str, device="cpu"):
    """加载本实现保存的 .pt 权重，返回 DetectionModel。"""
    ckpt = torch.load(weights, map_location=device, weights_only=False)
    model = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    if isinstance(model, DetectionModel):
        return model.float().to(device).eval()
    raise TypeError(f"{weights} 里没有可用的 DetectionModel（拿到的是 {type(model)}）")
