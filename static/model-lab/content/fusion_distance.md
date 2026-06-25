## 分支距离

对查询特征与每个模板计算：

- PCA / Gabor：余弦距离
- LBP：截尾卡方距离

## 融合公式

$$
d = w_{pca}\frac{d_{pca}}{s_{pca}} + w_{lbp}\frac{d_{lbp}}{s_{lbp}} + w_{g}\frac{d_{g}}{s_{g}}
$$

默认权重：PCA 0.45，LBP 0.35，Gabor 0.20（见 `kWeightPca` 等常量）。

融合权重与分支尺度在训练阶段由 `calibrate` 估计，识别阶段使用常量权重与已存 `scales_`。
