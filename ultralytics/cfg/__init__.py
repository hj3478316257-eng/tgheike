# tgheike 🚀 AGPL-3.0 License
"""配置目录（yaml 为主），这里只提供最常用的读取函数。"""

from ultralytics.utils import DEFAULT_CFG_PATH, IterableSimpleNamespace, yaml_load

CFG_PATH = DEFAULT_CFG_PATH


def get_cfg(overrides: dict | None = None) -> IterableSimpleNamespace:
    """读取默认配置并覆盖。"""
    cfg = yaml_load(CFG_PATH)
    for k, v in (overrides or {}).items():
        if v is not None:
            cfg[k] = v
    return IterableSimpleNamespace(**cfg)


__all__ = ("CFG_PATH", "get_cfg")
