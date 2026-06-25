### `normalize`：统一输入几何与光照

1. 转灰度 → `resize` 到 80×80（`INTER_AREA` 利于缩小图抗锯齿）。
2. 可选 **Gamma** _lut：低光照扰动时在 `perturb` 链路里提高 gamma（如 1.65）拉亮暗部。
3. 默认 **CLAHE**（clipLimit=2.0, tile=8×8）：局部对比度受限自适应直方图均衡，减轻全局光照变化对 PCA/LBP 的影响。

### `perturb`：训练增强

每种 `kind` 对应一类鲁棒性实验条件，与 `outputs/evaluation_cpp.json` 里的 condition 名对齐：

| kind | 含义 |
|------|------|
| gaussian | 加性高斯噪声 |
| low_light | 通过高 gamma 模拟欠曝光 |
| occlusion | 固定区域矩形遮挡 |
| rotation_* | 固定 ±8°、±12° 等小角度 |

### `assessQuality`

用灰度均值衡量亮度、Laplacian 方差衡量清晰度、检测框尺寸衡量人脸是否过小。结果写入 `Prediction.quality`，也即为何分数低但仍返回最近邻。
