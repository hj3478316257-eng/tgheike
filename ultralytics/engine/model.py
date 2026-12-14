# tgheike 🚀 AGPL-3.0 License
"""对外高层 API：Model / YOLO。

用法与上游保持一致：

    from ultralytics import YOLO
    model = YOLO("yolo11n.yaml")           # 从结构文件新建
    model = YOLO("yolo11n.pt")             # 从权重加载
    results = model.predict("bus.jpg", conf=0.3)
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import torch
import torch.nn as nn

from ..nn.tasks import DetectionModel
from ..utils import LOGGER, increment_path, load_default_cfg, select_device
from .predictor import DetectionPredictor

# getattr 兜底：这些能力在核心重写完成前会明确报「未实现」，而不是静默跑错
_NOT_IMPLEMENTED = {
    "train": "训练闭环（损失函数、数据加载、优化器调度、DDP）尚未重写，见 README 路线图。",
    "val": "mAP 评估（COCO 指标、TIDE 分析）尚未重写，见 README 路线图。",
    "export": "导出（ONNX/TensorRT/CoreML）尚未重写，见 README 路线图。",
    "track": "多目标跟踪（ByteTrack/BoT-SORT）尚未重写，见 README 路线图。",
    "benchmark": "benchmark 套件尚未重写，见 README 路线图。",
}


class Model:
    """YOLO 模型的高层封装，负责权重加载、设备管理、预测调度。"""

    def __init__(self, model: str | Path | nn.Module = "yolo11n.yaml", task: str | None = None, verbose: bool = True):
        self.verbose = verbose
        self.task = task or "detect"
        self.device = torch.device("cpu")
        self.predictor: DetectionPredictor | None = None
        self.ckpt: dict | None = None

        if isinstance(model, (str, Path)):
            model = str(model)
            if model.endswith(".yaml"):
                self._new(model)
            elif model.endswith(".pt"):
                self._load(model)
            else:
                raise ValueError(f"无法识别的模型文件（需要 .yaml 或 .pt）：{model}")
        elif isinstance(model, DetectionModel):
            self.model = model
        else:
            raise TypeError(f"不支持的模型类型：{type(model)}")

    # ------------------------------------------------------------------ 构建
    def _new(self, cfg: str) -> None:
        """按 yaml 新建一个随机初始化的模型。"""
        self.model = DetectionModel(cfg, verbose=self.verbose)

    def _load(self, weights: str, verbose: bool = True) -> None:
        """从 .pt 加载。

        两条路径：
        1) 本实现保存的权重：直接取出模型对象；
        2) 官方 checkpoint：用里面的 yaml 重建结构，再灌 state_dict（键名一致所以能对上）。
        """
        try:
            ckpt = torch.load(weights, map_location="cpu", weights_only=False)
        except Exception as e:  # 官方 .pt 是 pickle 的模型对象，类路径对不上时会失败
            raise RuntimeError(
                f"无法反序列化 {weights}：{e}\n"
                "官方 .pt 里存的是模型对象而不只是权重。若报缺少某个类，通常意味着该 checkpoint "
                "用到了本实现还没重写的模块（例如 yolo26 的端到端头）。"
            ) from e
        inner = ckpt.get("model") if isinstance(ckpt, dict) else ckpt
        cfg = getattr(inner, "yaml", None)

        if cfg is not None and isinstance(inner, nn.Module):
            self.model = DetectionModel(deepcopy(cfg), verbose=False)
            missing, unexpected = self.model.load_state_dict(inner.state_dict(), strict=False)
            if missing or unexpected:
                LOGGER.warning(
                    f"权重与结构并非完全对应：缺失 {len(missing)} 个键，多余 {len(unexpected)} 个键"
                    f"{'（例如 ' + missing[0] + '）' if missing else ''}"
                )
        elif isinstance(inner, DetectionModel):
            self.model = inner
        else:
            raise TypeError(f"{weights} 中不含 DetectionModel：{type(inner)}")

        self.ckpt = ckpt if isinstance(ckpt, dict) else {"model": inner}
        # 类别名：优先用模型对象自带的，其次用 checkpoint 顶层的
        names = getattr(inner, "names", None) or (self.ckpt.get("names") if isinstance(self.ckpt, dict) else None)
        if names:
            self.model.names = {int(k): v for k, v in names.items()} if isinstance(names, dict) else dict(enumerate(names))
        self.model.float()
        if verbose:
            LOGGER.info(f"已加载权重：{weights}")

    # ------------------------------------------------------------------ 属性
    @property
    def names(self) -> dict:
        return getattr(self.model, "names", {})

    @property
    def stride(self) -> torch.Tensor:
        return getattr(self.model, "stride", torch.tensor([32.0]))

    def info(self, verbose: bool = True):
        return self.model.info(verbose=verbose)

    def to(self, device):
        """迁移设备。"""
        self.device = select_device(device, verbose=False)
        self.model.to(self.device)
        if self.predictor is not None:
            self.predictor.device = self.device
            self.predictor.model = self.model
        return self

    # ------------------------------------------------------------------ 推理
    def predict(
        self,
        source=None,
        conf: float | None = None,
        iou: float | None = None,
        imgsz: int = 640,
        device=None,
        max_det: int | None = None,
        classes: list[int] | None = None,
        agnostic_nms: bool | None = None,
        save: bool = False,
        project: str | None = None,
        name: str | None = None,
        exist_ok: bool = False,
        verbose: bool | None = None,
    ):
        """对图像 / 目录 / 视频 / ndarray / tensor 做检测。

        Returns:
            list[Results]；`source=None` 时返回 predictor 实例本身（与上游习惯一致）。
        """
        cfg = load_default_cfg(
            {
                "conf": conf,
                "iou": iou,
                "imgsz": imgsz,
                "max_det": max_det,
                "classes": classes if classes is not None else [],
                "agnostic_nms": agnostic_nms,
                "verbose": verbose,
            }
        )
        self.device = select_device(device if device is not None else cfg.device, verbose=False)
        self.model.to(self.device)

        if self.predictor is None:
            self.predictor = DetectionPredictor(
                self.model,
                names=self.names,
                device=self.device,
                imgsz=cfg.imgsz,
                conf=cfg.conf,
                iou=cfg.iou,
                max_det=cfg.max_det,
                classes=list(cfg.classes) or None,
                agnostic_nms=cfg.agnostic_nms,
                verbose=bool(cfg.verbose),
            )
        else:  # 复用实例时同步本次参数
            p = self.predictor
            p.conf, p.iou, p.max_det = cfg.conf, cfg.iou, cfg.max_det
            p.classes, p.agnostic_nms = list(cfg.classes) or None, cfg.agnostic_nms
            p.verbose = bool(cfg.verbose)
            if isinstance(cfg.imgsz, int) and (cfg.imgsz, cfg.imgsz) != p.imgsz:
                from ..utils.augment import LetterBox

                p.imgsz = (cfg.imgsz, cfg.imgsz)
                p.letterbox = LetterBox(p.imgsz)
                p._warmup()

        if source is None:
            return self.predictor  # 预构建以加速首次调用

        save_dir = None
        if save:
            save_dir = increment_path(Path(project or cfg.project) / (name or cfg.name), exist_ok=exist_ok, mkdir=True)
        return self.predictor(source, save=save, save_dir=save_dir)

    # ------------------------------------------------------------------ 保存
    def save(self, filename: str = "model.pt") -> str:
        """把当前模型（含结构、权重、类别名）存成 .pt。"""
        Path(filename).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"model": self.model, "yaml": self.model.yaml, "names": self.names}, filename)
        LOGGER.info(f"已保存：{filename}")
        return filename

    # ------------------------------------------------------------------ 未实现
    def train(self, *args, **kwargs):
        raise NotImplementedError(_NOT_IMPLEMENTED["train"])

    def val(self, *args, **kwargs):
        raise NotImplementedError(_NOT_IMPLEMENTED["val"])

    def export(self, *args, **kwargs):
        raise NotImplementedError(_NOT_IMPLEMENTED["export"])

    def track(self, *args, **kwargs):
        raise NotImplementedError(_NOT_IMPLEMENTED["track"])


class YOLO(Model):
    """与上游同名的入口类，当前只覆盖检测任务。"""

    def __init__(self, model: str | Path | nn.Module = "yolo11n.yaml", task: str | None = None, verbose: bool = True):
        super().__init__(model, task=task or "detect", verbose=verbose)
