# tgheike 🚀 AGPL-3.0 License
"""最小可运行示例：加载权重 -> 检测 -> 打印 -> 保存可视化。

    python examples/predict_demo.py --model yolo11n.pt --source bus.jpg
    python examples/predict_demo.py --model yolo11n.yaml --source images/   # 随机权重也能跑通链路
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # 允许不安装直接跑

from ultralytics import YOLO


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolo11n.pt", help=".pt 权重或 .yaml 结构")
    ap.add_argument("--source", default="bus.jpg", help="图片 / 目录 / 视频")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.45)
    ap.add_argument("--out", default="runs/detect/predict", help="保存目录")
    args = ap.parse_args()

    model = YOLO(args.model)
    results = model.predict(args.source, imgsz=args.imgsz, conf=args.conf, iou=args.iou, save=True, project=args.out, name="demo")

    for r in results:
        print(r.verbose())
        print(f"  耗时：预处理 {r.speed['preprocess']:.1f}ms  推理 {r.speed['inference']:.1f}ms  "
              f"后处理 {r.speed['postprocess']:.1f}ms")
    print(f"\n共 {len(results)} 张，合计 {sum(len(r) for r in results)} 个框，可视化已写入 {args.out}/demo")
    return 0


if __name__ == "__main__":
    sys.exit(main())
