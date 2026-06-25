## 工程增强分支

当 `resources/models/` 存在 YuNet + SFace ONNX 且 clean 指标更优时，系统可切换 `sface` 引擎。

## 流程

检测 → 关键点对齐 → embedding → 与模板/身份质心做余弦距离融合。

