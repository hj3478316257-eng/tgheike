# tgheike 🚀 AGPL-3.0 License
"""与参考实现做逐位等价性校验。

思路：在参考仓库目录里起一个子进程，用它自己的模型导出一份 state_dict 和一次前向输出，
然后回到本进程用我们的实现严格加载权重、重跑前向，比较最大绝对误差。

用法：
    python scripts/check_parity.py --ref C:/path/to/ultralytics-main
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

REF_SNIPPET = r"""
import torch
from ultralytics.nn.tasks import DetectionModel

torch.manual_seed(0)
m = DetectionModel("ultralytics/cfg/models/11/yolo11.yaml", ch=3, nc=80, verbose=False).eval()
x = torch.randn(1, 3, 320, 320)
with torch.no_grad():
    y = m(x)[0]
torch.save({"sd": m.state_dict(), "x": x, "y": y}, r"%OUT%")
print("REF_OK", y.shape)
"""


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ref", required=True, help="参考仓库根目录（含 ultralytics/ 包）")
    parser.add_argument("--imgsz", type=int, default=320)
    args = parser.parse_args()

    ref = Path(args.ref).resolve()
    if not (ref / "ultralytics" / "nn" / "tasks.py").exists():
        raise SystemExit(f"{ref} 看起来不是参考仓库根目录")

    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "ref_bundle.pt"
        subprocess.run(
            [sys.executable, "-c", REF_SNIPPET.replace("%OUT%", str(out))],
            cwd=ref,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        bundle = torch.load(out, map_location="cpu", weights_only=False)

    # 允许在仓库根目录之外直接运行本脚本
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

    from ultralytics import YOLO

    mine = YOLO("yolo11n.yaml", verbose=False).model.eval()
    report = mine.load_state_dict(bundle["sd"], strict=True)

    with torch.no_grad():
        y = mine(bundle["x"])[0]

    diff = float((y - bundle["y"]).abs().max())
    print(f"state_dict 严格加载：{report}")
    print(f"前向输出：ref {tuple(bundle['y'].shape)} / mine {tuple(y.shape)}")
    print(f"最大绝对误差：{diff:.3e}")

    ok = diff == 0.0 and report.missing_keys == [] and report.unexpected_keys == []
    print("结论：", "逐位完全一致 ✅" if ok else "存在差异 ❌")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
