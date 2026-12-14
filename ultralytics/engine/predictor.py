# tgheike 🚀 AGPL-3.0 License
"""推理引擎：预处理 -> 前向 -> NMS -> 还原坐标 -> Results。

流式与批量两种用法都收敛到同一个 `__call__`，方便直接替换上游实现。
"""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np
import torch

from ..utils import LOGGER
from ..utils.augment import LetterBox, imread
from ..utils.ops import non_max_suppression, scale_boxes
from ..utils.results import Boxes, Results

IMG_FORMATS = {".bmp", ".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp"}


class DetectionPredictor:
    """检测推理器。一个实例可重复调用，内部会缓存 letterbox 与预热结果。"""

    def __init__(
        self,
        model: torch.nn.Module,
        names: dict | None = None,
        device="cpu",
        imgsz: int = 640,
        conf: float = 0.25,
        iou: float = 0.45,
        max_det: int = 300,
        classes: list[int] | None = None,
        agnostic_nms: bool = False,
        verbose: bool = True,
    ):
        self.model = model.to(device).eval()
        self.device = device
        self.imgsz = (imgsz, imgsz) if isinstance(imgsz, int) else tuple(imgsz)
        self.conf, self.iou, self.max_det = conf, iou, max_det
        self.classes, self.agnostic_nms = classes, agnostic_nms
        self.verbose = verbose
        self.names = names or getattr(model, "names", {})
        self.letterbox = LetterBox(self.imgsz)
        self._warmup()

    # ------------------------------------------------------------------ 预热
    def _warmup(self) -> None:
        """跑一次空输入，把 Detect 的 anchors/strides 固定下来。"""
        dummy = torch.zeros(1, 3, *self.imgsz, device=self.device)
        with torch.no_grad():
            self.model(dummy)

    # ------------------------------------------------------------------ 读入
    def _iter_sources(self, source):
        """把各种输入统一成 (原图 BGR ndarray, 路径字符串) 的迭代器。"""
        if isinstance(source, torch.Tensor):
            # 已是网络输入张量：BCHW float，按 batch 拆开，不再做 letterbox
            t = source if source.dim() == 4 else source.unsqueeze(0)
            for i in range(t.shape[0]):
                yield (t[i : i + 1], "tensor")
            return
        if isinstance(source, np.ndarray):
            yield (source, "array")
            return
        if isinstance(source, (list, tuple)):
            for s in source:
                yield from self._iter_sources(s)
            return

        p = Path(str(source))
        if p.is_dir():
            files = sorted(f for f in p.rglob("*") if f.suffix.lower() in IMG_FORMATS)
            if not files:
                raise FileNotFoundError(f"目录中没有图像：{p}")
            for f in files:
                yield (imread(str(f)), str(f))
        elif p.is_file() and p.suffix.lower() in IMG_FORMATS:
            yield (imread(str(p)), str(p))
        elif p.is_file():
            # 视频：逐帧推理，这里只处理首个文件头的合法性，帧循环交给 cv2
            cap = cv2.VideoCapture(str(p))
            if not cap.isOpened():
                raise ValueError(f"无法打开视频：{p}")
            n = 0
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                n += 1
                yield (frame, f"{p}#frame{n}")
            cap.release()
        else:
            raise FileNotFoundError(f"找不到输入：{source}")

    # ------------------------------------------------------------------ 预处理
    def preprocess(self, im0: np.ndarray):
        """BGR HWC uint8 -> BCHW float32，返回 (tensor, ratio_pad)。"""
        lb = self.letterbox({"img": im0})
        img = lb["img"]
        ratio_pad = lb["ratio_pad"]
        t = img[:, :, ::-1].transpose(2, 0, 1)  # BGR->RGB, HWC->CHW
        t = np.ascontiguousarray(t)
        t = torch.from_numpy(t).to(self.device).float() / 255.0
        return t.unsqueeze(0), ratio_pad

    # ------------------------------------------------------------------ 后处理
    def postprocess(self, pred, orig_shape, ratio_pad, input_shape=None) -> torch.Tensor:
        """NMS + 坐标还原到原图。"""
        det = non_max_suppression(
            pred,
            conf_thres=self.conf,
            iou_thres=self.iou,
            classes=self.classes,
            agnostic=self.agnostic_nms,
            max_det=self.max_det,
            nc=len(self.names),
        )[0]
        if det.shape[0]:
            det[:, :4] = scale_boxes(input_shape or self.imgsz, det[:, :4], orig_shape, ratio_pad=ratio_pad)
        return det

    # ------------------------------------------------------------------ 主流程
    def __call__(self, source, save: bool = False, save_dir: str | Path | None = None) -> list[Results]:
        results = []
        for im0, path in self._iter_sources(source):
            t0 = time.time()
            if isinstance(im0, torch.Tensor):
                # 已经是网络输入：只做归一化，坐标不需要 letterbox 还原
                inp = im0.float().to(self.device)
                if inp.max() > 1:  # 0-255 的输入顺手归一化
                    inp = inp / 255.0
                orig_shape = tuple(inp.shape[-2:])
                ratio_pad = ((1.0, 1.0), (0, 0))
            else:
                inp, ratio_pad = self.preprocess(im0)
                orig_shape = im0.shape[:2]
            t1 = time.time()

            with torch.no_grad():
                out = self.model(inp)
            pred = out[0] if isinstance(out, tuple) else out
            t2 = time.time()

            det = self.postprocess(pred, orig_shape, ratio_pad, input_shape=tuple(inp.shape[-2:]))
            t3 = time.time()

            speed = {"preprocess": (t1 - t0) * 1e3, "inference": (t2 - t1) * 1e3, "postprocess": (t3 - t2) * 1e3}
            img = im0 if isinstance(im0, np.ndarray) else np.zeros((*orig_shape, 3), dtype=np.uint8)
            r = Results(orig_img=img, path=path, names=self.names, boxes=Boxes(det.cpu(), orig_shape), speed=speed)
            if save:
                out_dir = Path(save_dir or "runs/detect/predict")
                out_dir.mkdir(parents=True, exist_ok=True)
                r.save(out_dir / (Path(path).stem + ".jpg"))
            if self.verbose:
                LOGGER.info(r.verbose() + f"  ({speed['inference']:.1f}ms)")
            results.append(r)
        return results
