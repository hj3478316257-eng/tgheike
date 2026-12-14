# tgheike 🚀

一套**从零重写**的 YOLO11 目标检测实现。对外 API 与原版 Ultralytics 保持一致
（`from ultralytics import YOLO`），内部网络构件、YAML 图构建器、推理引擎、后处理
全部是本项目自己的代码，方便按需裁剪、加日志、改结构。

```
tgheike  →  发行包名（pip install -e . 装的就是这个名字）
ultralytics  →  导入包名（保持不变，老代码不用改 import）
```

## 现在能做什么

| 能力 | 状态 | 说明 |
|---|---|---|
| YOLO11 结构构建（n/s/m/l/x） | ✅ | 与官方**逐位一致**：24 层 / 2,624,080 参数 / stride 8-16-32 |
| 加载官方 `yolo11*.pt` | ✅ | `state_dict` 严格匹配，无需转换 |
| 图片 / 目录 / 视频 / ndarray / tensor 推理 | ✅ | 最小填充 letterbox + NMS + 坐标还原 |
| 可视化与保存 | ✅ | 画框、写 `*_pred.jpg` |
| CLI（`yolo predict key=value`） | ✅ | 同时提供 `tgheike` 命令 |
| 训练闭环（loss / dataloader / 优化器 / DDP） | ⬜ | 接口已占位，调用会明确报未实现 |
| mAP 评估 / 导出 ONNX / 跟踪 | ⬜ | 同上 |

> 没有实现的功能不会静默跑错，而是抛 `NotImplementedError` 并说明原因。

## 安装

```bash
cd tgheike
pip install -e .          # 只依赖 torch / torchvision / numpy / opencv / pyyaml
```

## 三行用法

```python
from ultralytics import YOLO

model = YOLO("yolo11n.pt")                       # 官方权重直接加载
results = model.predict("bus.jpg", conf=0.3)     # 也支持目录、视频、np.ndarray、torch.Tensor

for box in results[0].boxes.data.tolist():
    x1, y1, x2, y2, conf, cls = box
    print(results[0].names[int(cls)], round(conf, 3))
```

从结构文件新建（随机权重，用来验证结构或自己接着训练）：

```python
model = YOLO("yolo11n.yaml")
print(model.info())      # 24 层, 2,624,080 参数
```

命令行：

```bash
yolo predict model=yolo11n.pt source=bus.jpg conf=0.3 save=True
tgheike predict model=yolo11s.yaml source=images/ imgsz=640
```

## 目录结构

```
tgheike/
├── ultralytics/                # 导入包名（与官方一致）
│   ├── __init__.py             # 导出 YOLO / Model / DetectionModel
│   ├── cli.py                  # key=value 风格命令行
│   ├── cfg/
│   │   ├── default.yaml        # 推理默认超参
│   │   └── models/11/yolo11.yaml
│   ├── nn/
│   │   ├── tasks.py            # parse_model：YAML → nn.Sequential + save 表
│   │   └── modules/
│   │       ├── conv.py         # Conv / DWConv / Concat / autopad
│   │       ├── block.py        # Bottleneck / C3 / C3k / C2f / C3k2 / SPPF / PSA / DFL
│   │       └── head.py         # Detect（DFL 解码 + bias 初始化）
│   ├── engine/
│   │   ├── model.py            # Model / YOLO 高层 API
│   │   └── predictor.py        # 预处理 → 前向 → NMS → Results
│   └── utils/
│       ├── augment.py          # LetterBox + 中文路径安全读写图
│       ├── ops.py              # xyxy/xywh、NMS、scale_boxes
│       ├── results.py          # Boxes / Results（画框、保存、摘要）
│       └── tal.py              # make_anchors / dist2bbox
├── tests/test_model.py         # 13 项结构与行为测试
├── scripts/check_parity.py     # 与参考实现逐位比对
└── examples/predict_demo.py
```

## 等价性是怎么验证的

不是"看起来一样"，而是三条硬指标：

1. **结构指纹**：`yolo11n` 必须 24 个顶层层、2,624,080 参数、stride `[8,16,32]`（`tests/test_model.py`）。
2. **权重严格加载**：用参考实现导出的 `state_dict` 做 `strict=True` 加载 → `All keys matched successfully`。
3. **前向逐位一致**：同一输入张量，两边输出最大绝对误差 `0.000e+00`。

```bash
python scripts/check_parity.py --ref /path/to/reference/ultralytics-main
# state_dict 严格加载：<All keys matched successfully>
# 最大绝对误差：0.000e+00
# 结论： 逐位完全一致 ✅
```

官方 `yolo11n.pt` + `bus.jpg` 的端到端结果对照（conf=0.25）：

| 目标 | 本项目 | 参考实现 |
|---|---|---|
| bus | 0.9402 @ (3.82, 229.36, 796.20, 728.41) | 0.9403 @ (3.84, 229.36, 796.18, 728.40) |
| person | 0.8884 … | 0.8882 … |
| person | 0.8782 … | 0.8782 … |

差异在 1e-4 量级，来自 NMS 实现与浮点累加顺序，不是逻辑差异。

## 几个设计取舍

- **前向图**：用 `nn.Sequential` + `save[]` 输出缓存实现跳连，而不是手工维护 `nn.ModuleList` 的 if/else 分支。代价是必须严格维护 `from`/`save` 索引，收益是导出和调试都直观。
- **letterbox 用最小填充**：只补到 stride 的整数倍（竖图只左右补几点），不再强行补成 640×640 灰边方图，省掉大量无效卷积。
- **Detect 输出**：训练模式返回三尺度原始预测列表，推理模式返回解码后的 `(B, 4+nc, A)`，与早期 v8/v11 的公开行为一致（参考实现新版改成了 dict，本实现没有跟）。
- **模块命名**（`conv/bn/act/cv1/cv2/cv3/m/attn/ffn/dfl`）刻意与官方权重对齐，这是能直接吃 `.pt` 的前提。

## 路线图

1. 训练链路：`v8DetectionLoss`（TaskAlignedAssigner + DFL + CIoU）、Dataset/Dataloader、AMP、EMA
2. mAP 评估（COCO 口径）与 `val` 命令
3. 导出：ONNX → TensorRT/OpenVINO
4. 其它任务头：segment / pose / classify
5. 跟踪：ByteTrack

## 许可与致谢

本项目是 **AGPL-3.0**。它是对 [Ultralytics YOLO](https://github.com/ultralytics/ultralytics)
（作者 Glenn Jocher 等）架构与公开 API 的重新实现，网络结构与超参约定来自其公开代码与论文；
`yolo11*.yaml` 的结构行、模块命名、指标口径都与上游保持一致以保证权重可复用。
如果你在自己的项目里使用，请遵守 AGPL-3.0 的传染性要求，或向 Ultralytics 申请商业授权。
