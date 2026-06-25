### 采样策略

在 train 模板行上均匀采样至多 180 行，对每一行在**同身份**与**异身份**模板中各找最近邻，分别收集融合距离样本。

### 分支尺度 `scales`

对每个分支单独统计「异身份最近邻距离」的中位数作为 $s_{pca}, s_{lbp}, s_{gabor}$，下限钳制避免除零。

### 拒识阈值 $\tau$

- 理想情况：$\tau = \dfrac{Q_{0.95}(\text{同身份}) + Q_{0.05}(\text{异身份})}{2}$
- 推理：`bestIdentity.score > unknownThreshold_` → `known=false`，标签 `UNKNOWN`

### 置信度与 margin

- $\text{confidence} = \exp(-d/\tau)$ 把距离单调映射到 $(0,1]$，仅用于展示，不是概率校准。
- `margin` 为第一名与第二名融合距离差，衡量决策是否「含糊」。
