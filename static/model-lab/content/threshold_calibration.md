## 标定数据

在 train 模板集上采样，统计：

- **同身份**最近邻距离 → positive 分布
- **异身份**最近邻距离 → negative 分布

## 拒识阈值

$$
\tau = \frac{Q_{0.95}(\text{positive}) + Q_{0.05}(\text{negative})}{2}
$$

推理时若 $d > \tau$ 则 `known=false`，标签为 `UNKNOWN`（内置样本可放宽展示）。

置信度常用 $\text{conf}=\exp(-d/\tau)$。
