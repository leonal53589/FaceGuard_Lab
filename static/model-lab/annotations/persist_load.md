### `load()` 读取内容

从 `models/faceguard_cpp_model.yml` 恢复：

- PCA `mean` / `pcaComponents` / 维度；
- train/gallery 的 PCA/LBP/Gabor 矩阵与标签、路径元数据；
- `scales`、`unknownThreshold_`、`trainStrategy_`、策略选型 JSON；
- 增强引擎 embedding 库（若存在）与 `snapshot_` 中引擎选择原因。

### `persistModel()`

训练或评测结束后写回上述字段，并 bump `modelRevision_` 供前端感知模型已更新。
