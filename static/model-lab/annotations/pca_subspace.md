### `pcaInputRow`

把 80×80 灰度图拉平为 $6400$ 维向量，并除以 255 归一化到 $[0,1]$。这是 PCA 的原始输入空间。

### 训练阶段（见 `TraditionalRecognitionEngine::train`）

在训练灰度图上堆叠矩阵 $X$，做 `cv::PCA`（`DATA_AS_ROW`），得到：

- 均值向量 $\mu$ → `mean_`
- 前 $k$ 个主成分 → `pcaComponents_`（默认最多 120 维）

### 推理阶段

$$
x' = \mathrm{normalize}\big( (x-\mu) W^{\top} \big)
$$

`extractFeatures` 里对 PCA 分支输出做行 L2 归一化，便于与模板用**余弦距离**比较。

### 要点

PCA 捕获的是**全局脸型与光照主变化**；对旋转与裁剪位置敏感，因此后面必须有人脸检测裁剪 + 角度搜索，而不能单独依赖 PCA。
