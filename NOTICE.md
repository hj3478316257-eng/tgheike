# NOTICE

tgheike
Copyright (C) 2026 tgheike

本项目的部分设计源自 Ultralytics YOLO：

- 上游项目：https://github.com/ultralytics/ultralytics
- 上游版权：Copyright (C) 2019-2026 Ultralytics Inc. / Glenn Jocher 等贡献者
- 上游许可证：AGPL-3.0

具体沿用了以下内容（其余为实现层面的重新编写）：

1. `ultralytics/cfg/models/11/yolo11.yaml` 的层定义与连边（网络结构的客观描述）；
2. 网络模块的**子层命名**（`conv/bn/act/cv1/cv2/cv3/m/attn/ffn/qkv/proj/pe/dfl`）与通道缩放规则
   ——这是让官方 `.pt` 权重可以直接 `load_state_dict` 的必要条件；
3. 检测头的解码约定（DFL、anchor-free 网格中心、stride 归一化）与后处理口径（conf/iou/max_det 默认值）；
4. `examples/assets/bus.jpg` 为上游仓库自带的示例图（源自 COCO 数据集），仅作演示用途，版权归原作者。

本项目不包含任何模型权重文件。`yolo11*.pt` 由 Ultralytics 以 AGPL-3.0 发布，
请自行从 https://github.com/ultralytics/assets/releases 下载，或在 `YOLO("yolo11n.pt")`
之前把权重放到工作目录。

本项目以 AGPL-3.0 发布，与上游保持一致。任何分发或网络服务化使用都需遵守 AGPL-3.0 的条款。
如需闭源商用，请向 Ultralytics 取得商业授权。
