## 持久化文件

`models/faceguard_cpp_model.yml` 保存：

- PCA 均值与特征向量
- train/gallery 模板特征矩阵
- 分支尺度、拒识阈值、策略选择结果
- 引擎元数据与评测摘要

启动时 `FaceGuardModel::load()` 恢复内存状态，供 HTTP 识别直接使用。
