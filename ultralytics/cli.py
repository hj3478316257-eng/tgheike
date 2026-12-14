# tgheike 🚀 AGPL-3.0 License
"""命令行入口，兼容 `key=value` 形式的参数写法。

    yolo predict model=yolo11n.yaml source=assets/bus.jpg imgsz=640 conf=0.3
    tgheike predict model=runs/best.pt source=images/
"""

from __future__ import annotations

import argparse
import ast
import sys

from .engine.model import YOLO


def _parse_overrides(pairs: list[str]) -> dict:
    """把 ['imgsz=640', 'conf=0.3'] 解析成 dict，并尽量还原字面量类型。"""
    out = {}
    for p in pairs:
        if "=" not in p:
            raise SystemExit(f"参数格式应为 key=value，收到：{p}")
        k, v = p.split("=", 1)
        try:
            out[k] = ast.literal_eval(v)
        except (ValueError, SyntaxError):
            out[k] = v
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="yolo", description="tgheike YOLO11 推理命令行")
    parser.add_argument("mode", nargs="?", default="predict", choices=["predict"], help="模式（当前只支持 predict）")
    parser.add_argument("overrides", nargs="*", help="key=value 形式的参数，如 model=... source=... conf=0.3")
    args = parser.parse_args(argv)

    overrides = _parse_overrides(args.overrides)
    model_path = overrides.pop("model", "yolo11n.yaml")
    source = overrides.pop("source", None)
    overrides.pop("mode", None)
    if source is None:
        parser.error("缺少 source=... 参数")

    model = YOLO(model_path)
    results = model.predict(source, **overrides)
    n = sum(len(r) for r in results)
    print(f"\n完成：{len(results)} 张图，共 {n} 个检测框")
    return 0


if __name__ == "__main__":
    sys.exit(main())
