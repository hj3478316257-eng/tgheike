# tgheike 🚀 AGPL-3.0 License
"""检测后处理所需的张量操作：坐标变换、NMS、尺度还原。

全部用 torch 实现，不依赖 cv2，保证可以在没有图形库的服务器上跑。
"""

from __future__ import annotations

import torch
import torchvision


# ------------------------------------------------------------------------------------
# 坐标格式转换
# ------------------------------------------------------------------------------------
def xyxy2xywh(x: torch.Tensor) -> torch.Tensor:
    """(x1, y1, x2, y2) -> (cx, cy, w, h)，保持原地语义（会修改输入）。"""
    y = x.clone() if isinstance(x, torch.Tensor) else x
    y[..., 0] = (x[..., 0] + x[..., 2]) / 2
    y[..., 1] = (x[..., 1] + x[..., 3]) / 2
    y[..., 2] = x[..., 2] - x[..., 0]
    y[..., 3] = x[..., 3] - x[..., 1]
    return y


def xywh2xyxy(x: torch.Tensor) -> torch.Tensor:
    """(cx, cy, w, h) -> (x1, y1, x2, y2)。"""
    y = x.clone() if isinstance(x, torch.Tensor) else x
    dw, dh = x[..., 2] / 2, x[..., 3] / 2
    y[..., 0] = x[..., 0] - dw
    y[..., 1] = x[..., 1] - dh
    y[..., 2] = x[..., 0] + dw
    y[..., 3] = x[..., 1] + dh
    return y


def clip_boxes(boxes: torch.Tensor, shape: tuple[int, int]) -> torch.Tensor:
    """把 (x1, y1, x2, y2) 裁剪到图像范围内，shape=(h, w)。"""
    h, w = shape
    boxes[..., 0] = boxes[..., 0].clamp(0, w)
    boxes[..., 1] = boxes[..., 1].clamp(0, h)
    boxes[..., 2] = boxes[..., 2].clamp(0, w)
    boxes[..., 3] = boxes[..., 3].clamp(0, h)
    return boxes


def scale_boxes(img1_shape, boxes, img0_shape, ratio_pad=None, padding: bool = True) -> torch.Tensor:
    """把 letterbox 坐标还原到原图坐标。

    Args:
        img1_shape: 网络输入尺寸 (h, w)。
        boxes: (N, 4+) 的 xyxy 张量。
        img0_shape: 原图尺寸 (h, w)。
        ratio_pad: 若给出 (ratio, pad) 则直接使用，否则按 padding 规则反推。
    """
    if ratio_pad is None:  # 由 img1 与 img0 反推
        gain = min(img1_shape[0] / img0_shape[0], img1_shape[1] / img0_shape[1])
        pad = (
            round((img1_shape[1] - img0_shape[1] * gain) / 2 - 0.1),
            round((img1_shape[0] - img0_shape[0] * gain) / 2 - 0.1),
        )
    else:
        gain = ratio_pad[0][0] if isinstance(ratio_pad[0], (tuple, list)) else ratio_pad[0]
        pad = ratio_pad[1]

    if padding:
        boxes[..., [0, 2]] -= pad[0]
        boxes[..., [1, 3]] -= pad[1]
    boxes[..., :4] /= gain
    return clip_boxes(boxes, img0_shape[:2])


# ------------------------------------------------------------------------------------
# NMS
# ------------------------------------------------------------------------------------
def box_iou(box1: torch.Tensor, box2: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """计算两组框的 IoU，(N,4) x (M,4) -> (N,M)。"""
    (a1, a2), (b1, b2) = box1.unsqueeze(1).chunk(2, 2), box2.unsqueeze(0).chunk(2, 2)
    inter = (torch.min(a2, b2) - torch.max(a1, b1)).clamp_(0).prod(2)
    area1 = (a2 - a1).prod(2)
    area2 = (b2 - b1).prod(2)
    return inter / (area1 + area2 - inter + eps)


def non_max_suppression(
    prediction,
    conf_thres: float = 0.25,
    iou_thres: float = 0.45,
    classes: list[int] | None = None,
    agnostic: bool = False,
    multi_label: bool = False,
    max_det: int = 300,
    nc: int = 0,
    max_wh: int = 7680,
    max_nms: int = 30000,
    in_place: bool = False,
):
    """标准 YOLO NMS。

    Args:
        prediction: (B, 4 + nc, A) 的原始解码输出，或模型输出 tuple/list（取第 0 项）。
        conf_thres: 置信度阈值。
        iou_thres: NMS 的 IoU 阈值。
        classes: 只保留这些类别。
        agnostic: 是否跨类别做 NMS。
        multi_label: 每个框是否允许多个正类标签。
        max_det: 每张图最多保留多少框。
        nc: 类别数，0 表示由通道数推断。
        max_wh: 类别偏移量，保证不同类别的框在 agnostic=False 时互不抑制。

    Returns:
        list[Tensor]：长度为 batch 的列表，每项为 (n, 6) 的 [x1, y1, x2, y2, conf, cls]。
    """
    if isinstance(prediction, (list, tuple)):
        prediction = prediction[0]
    if not isinstance(prediction, torch.Tensor):
        raise TypeError(f"non_max_suppression 需要 Tensor 输入，收到 {type(prediction)}")

    bs = prediction.shape[0]
    nc = nc or (prediction.shape[1] - 4)
    nm = prediction.shape[1] - nc - 4  # mask 通道数，本实现不支持分割，保留位
    mi = 4 + nc
    xc = prediction[:, 4:mi].amax(1) > conf_thres  # 候选筛选

    prediction = prediction.transpose(-1, -2)  # (B, A, 4+nc)
    if not in_place:
        prediction = prediction.clone()
    prediction[..., :4] = xywh2xyxy(prediction[..., :4])

    output = [torch.zeros((0, 6 + nm), device=prediction.device)] * bs
    for xi, x in enumerate(prediction):
        x = x[xc[xi]]  # 置信度筛选
        if not x.shape[0]:
            continue

        box, cls, mask = x.split((4, nc, nm), 1)
        if multi_label:
            i, j = torch.where(cls > conf_thres)
            x = torch.cat((box[i], x[i, 4 + j, None], j[:, None].float(), mask[i]), 1)
        else:  # 只取分数最高的类别
            conf, j = cls.max(1, keepdim=True)
            x = torch.cat((box, conf, j.float(), mask), 1)[conf.view(-1) > conf_thres]

        if classes is not None:
            x = x[(x[:, 5:6] == torch.tensor(classes, device=x.device)).any(1)]

        n = x.shape[0]
        if not n:
            continue
        if n > max_nms:  # 候选过多时先按置信度截断
            x = x[x[:, 4].argsort(descending=True)[:max_nms]]

        c = x[:, 5:6] * (0 if agnostic else max_wh)
        boxes, scores = x[:, :4] + c, x[:, 4]
        keep = torchvision.ops.nms(boxes, scores, iou_thres)[:max_det]
        output[xi] = x[keep]

    return output
