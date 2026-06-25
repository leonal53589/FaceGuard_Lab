## Gabor 滤波

多尺度 $\sigma$ 与方向 $\theta$ 的 Gabor 核提取纹理能量：

$$
G(x,y;\sigma,\theta) = \exp\left(-\frac{x'^2+y'^2}{2\sigma^2}\right)\cos\left(\frac{2\pi x'}{\lambda}\right)
$$

## 特征

对滤波响应取能量并拼接（本实现 128 维），补充 PCA 的全局结构与 LBP 的局部统计。
