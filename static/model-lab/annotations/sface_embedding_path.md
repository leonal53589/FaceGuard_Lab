### 与 traditional 的差异

SFace 路线跳过 PCA/LBP/Gabor，改为：

1. YuNet 检测人脸框与关键点；
2. 仿射对齐到标准脸图；
3. `FaceRecognizerSF` 输出 embedding 向量；
4. 与模板 embedding / 身份质心做余弦距离，并按权重融合模板与质心距离。

### `recognizeEmbedding` 聚合

对每个身份收集模板距离，取最优模板距离与质心距离的加权和（0.7/0.3），再在所有身份间排序。

### 训练含义

并非反向传播微调网络，而是**提取训练图 embedding 建库** + 标定阈值；是否切换为默认引擎由 clean holdout 与传统路线对比决定。

### 回退

ONNX 缺失时 `available_=false`，系统自动回退 traditional。
