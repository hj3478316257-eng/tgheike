# tgheike 🚀 AGPL-3.0 License
"""基础工具：日志、YAML、路径、设备、量化对齐等公共小工具。

这里刻意不依赖任何重量级第三方库（除了 numpy/torch 本身），保证模型构建阶段
可以只 import torch 就完成。
"""

from __future__ import annotations

import logging
import math
import os
import platform
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

# ------------------------------------------------------------------------------------
# 常量
# ------------------------------------------------------------------------------------
FILE = Path(__file__).resolve()
ROOT = FILE.parents[1]  # ultralytics/
PKG_NAME = ROOT.name  # "ultralytics"
DEFAULT_CFG_PATH = ROOT / "cfg" / "default.yaml"
NUM_THREADS = min(8, max(1, os.cpu_count() - 1)) if os.cpu_count() else 1
RANK = int(os.getenv("RANK", -1))

__all__ = (
    "ROOT",
    "PKG_NAME",
    "DEFAULT_CFG_PATH",
    "LOGGER",
    "yaml_load",
    "yaml_save",
    "IterableSimpleNamespace",
    "make_divisible",
    "select_device",
    "increment_path",
    "set_seed",
    "colorstr",
)


# ------------------------------------------------------------------------------------
# 日志
# ------------------------------------------------------------------------------------
def _init_logger() -> logging.Logger:
    """构造一个带统一前缀的 logger，避免和用户工程的 logger 冲突。"""
    logger = logging.getLogger("tgheike")
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


LOGGER = _init_logger()


def colorstr(*input: str) -> str:
    """给终端输出加 ANSI 颜色（不支持时自动退化为纯文本）。"""
    if not sys.stdout.isatty() or platform.system() == "Windows":
        return " ".join(input)
    colors = {"blue": "\033[34m", "bold": "\033[1m", "reset": "\033[0m", "green": "\033[32m", "yellow": "\033[33m"}
    return "".join(colors.get(x, "") for x in input[0].split(".")) + " ".join(input[1:]) + colors["reset"]


# ------------------------------------------------------------------------------------
# YAML
# ------------------------------------------------------------------------------------
def yaml_load(file: str | Path) -> dict:
    """读取 YAML 文件为 dict。"""
    with open(file, encoding="utf-8", errors="ignore") as f:
        return yaml.safe_load(f) or {}


def yaml_save(file: str | Path, data: dict) -> None:
    """把 dict 写成 YAML 文件（保持可读的顺序）。"""
    with open(file, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False, allow_unicode=True)


class IterableSimpleNamespace:
    """把 dict 包成可用属性访问的对象，支持 dict 式取值与迭代（超参容器）。"""

    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)

    def __iter__(self):
        return iter(self.__dict__)

    def __getitem__(self, key):
        return self.__dict__[key]

    def get(self, key, default=None):
        return self.__dict__.get(key, default)

    def items(self):
        return self.__dict__.items()

    def keys(self):
        return self.__dict__.keys()

    def values(self):
        return self.__dict__.values()

    def __repr__(self):
        return str(self.__dict__)


# ------------------------------------------------------------------------------------
# 数值 / 设备
# ------------------------------------------------------------------------------------
def make_divisible(x: float, divisor: int = 8) -> int:
    """把通道数向上对齐到 divisor 的整数倍（YOLO 通道缩放规则）。"""
    return math.ceil(x / divisor) * divisor


def select_device(device: str | int | None = "", verbose: bool = True) -> torch.device:
    """选择推理设备。支持 ''/'cpu'/'mps'/'0'/'0,1'/torch.device。"""
    if isinstance(device, torch.device):
        return device

    cpu = str(device).lower() in {"cpu", ""} or (device is None and not torch.cuda.is_available())
    if torch.cuda.is_available() and not cpu and str(device).lower() != "cpu":
        if isinstance(device, int):
            device = str(device)
        arg = "0" if device == "" else str(device)
        os.environ["CUDA_VISIBLE_DEVICES"] = arg
        count = torch.cuda.device_count()
        if verbose:
            LOGGER.info(f"device: {count} x CUDA ({torch.cuda.get_device_name(0)})")
        return torch.device("cuda:0")

    if str(device).lower() == "mps" and getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    if verbose:
        LOGGER.info("device: CPU")
    return torch.device("cpu")


def increment_path(path: str | Path, exist_ok: bool = False, sep: str = "", mkdir: bool = False) -> Path:
    """生成不冲突的实验目录，例如 runs/detect/train -> runs/detect/train2。"""
    path = Path(path)
    if path.exists() and not exist_ok:
        suffix = path.suffix
        stem = path.with_suffix("")
        for n in range(2, 9999):
            candidate = Path(f"{stem}{sep}{n}{suffix}")
            if not candidate.exists():
                path = candidate
                break
    if mkdir:
        path.mkdir(parents=True, exist_ok=True)
    return path


def set_seed(seed: int = 0) -> None:
    """固定随机种子，尽量保证可复现。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_default_cfg(overrides: dict[str, Any] | None = None) -> IterableSimpleNamespace:
    """读取 cfg/default.yaml，并用 overrides 覆盖（值非 None 才覆盖）。"""
    cfg = yaml_load(DEFAULT_CFG_PATH)
    for k, v in (overrides or {}).items():
        if v is not None:
            cfg[k] = v
    return IterableSimpleNamespace(**cfg)
