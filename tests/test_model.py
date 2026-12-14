# tgheike 🚀 AGPL-3.0 License
"""结构一致性测试：这些数字来自官方 yolo11n 的公开指标，改坏了会立刻失败。"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from ultralytics import YOLO
from ultralytics.utils.ops import non_max_suppression


@pytest.fixture(scope="module")
def model_n():
    return YOLO("yolo11n.yaml", verbose=False).model


def test_architecture_matches_yolo11n(model_n):
    """yolo11n 必须是 24 个顶层层、2,624,080 个参数、stride [8,16,32]。"""
    assert len(model_n.model) == 24
    assert sum(p.numel() for p in model_n.parameters()) == 2_624_080
    assert model_n.stride.tolist() == [8.0, 16.0, 32.0]
    assert model_n.model[-1].stride.tolist() == [8.0, 16.0, 32.0]


@pytest.mark.parametrize("scale", ["n", "s", "m", "l", "x"])
def test_all_scales_build(scale):
    """五个 scale 都要能建起来，且参数量随 scale 单调增加。"""
    m = YOLO(f"yolo11{scale}.yaml", verbose=False).model
    assert sum(p.numel() for p in m.parameters()) > 0
    assert m.stride.tolist() == [8.0, 16.0, 32.0]


def test_scales_monotonic():
    params = [sum(p.numel() for p in YOLO(f"yolo11{s}.yaml", verbose=False).model.parameters()) for s in "nsmlx"]
    assert params == sorted(params), params


def test_forward_output_shape(model_n):
    """推理模式下输出 (B, 4+nc, A)，A = 40*40 + 20*20 + 10*10。"""
    model_n.eval()
    with torch.no_grad():
        y, feats = model_n(torch.zeros(1, 3, 320, 320))
    assert y.shape == (1, 84, 2100)
    # feats 是检测头拼接后的三尺度特征，通道数 = 4*reg_max + nc
    assert [f.shape[1] for f in feats] == [144, 144, 144]


def test_backbone_channels(model_n):
    """骨干三个输出尺度的通道数（n 档宽度 0.25）：P3=128, P4=128, P5=256。"""
    model_n.eval()
    grabbed = {}

    def make_hook(idx):
        return lambda mod, inp, out: grabbed.__setitem__(idx, out.shape[1])

    handles = [model_n.model[i].register_forward_hook(make_hook(i)) for i in (4, 6, 10)]
    with torch.no_grad():
        model_n(torch.zeros(1, 3, 320, 320))
    for h in handles:
        h.remove()
    assert [grabbed[i] for i in (4, 6, 10)] == [128, 128, 256]


def test_nms_shapes():
    """NMS 输入输出形状与字段约定。"""
    pred = torch.zeros(1, 84, 100)
    pred[0, 0:4, :10] = torch.tensor([100.0, 100.0, 50.0, 50.0]).unsqueeze(1)  # 10 个完全重合的框
    pred[0, 4, :10] = 0.9
    out = non_max_suppression(pred, conf_thres=0.25, iou_thres=0.45, nc=80)
    assert len(out) == 1
    assert out[0].shape[1] == 6
    assert out[0].shape[0] == 1  # 重合框只留一个


def test_predict_on_tensor(model_n):
    """端到端 API：tensor 输入应返回 Results 列表，坐标在原图范围内。"""
    m = YOLO("yolo11n.yaml", verbose=False)
    results = m.predict(torch.zeros(1, 3, 320, 320), verbose=False)
    assert len(results) == 1
    r = results[0]
    assert r.boxes is not None
    data = r.boxes.data.numpy()
    assert data.ndim == 2 and data.shape[1] == 6
    if len(data):
        assert (data[:, :4] >= -1).all() and (data[:, :4] <= max(r.orig_shape) + 1).all()


def test_predict_on_ndarray(model_n):
    """ndarray 输入走 letterbox 路径。"""
    m = YOLO("yolo11n.yaml", verbose=False)
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    results = m.predict(img, verbose=False)
    assert results[0].orig_shape == (480, 640)


def test_letterbox_keeps_aspect():
    from ultralytics.utils.augment import LetterBox

    img = np.zeros((1080, 810, 3), dtype=np.uint8)  # 竖图
    out = LetterBox((640, 640))({"img": img})
    h, w = out["img"].shape[:2]
    assert max(h, w) == 640
    assert h % 32 == 0 and w % 32 == 0
    assert out["ratio_pad"][1][1] == 0  # 竖图不应该有上下补边
