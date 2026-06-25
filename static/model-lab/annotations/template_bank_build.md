### `augment` 标志的含义

- `true`（train 库）：每张训练图扩展 8 条模板（clean + 噪声 + 低光照 + 遮挡 + 4 个固定角度）。
- `false`（gallery 库）：每人仅 1 条 clean 模板，路径记为相对路径，`subset` 标记为 `gallery`。

### 行写入流程

读图 →（可选）`addNoise` → `preprocessGray` → `extractFeatures` → 写入 `bank.pca/lbp/gabor` 对应行 → 记录 label/path/subset。

### 规模影响

train 模板数 ≈ $700 \times 8$，远大于 700。增强提高鲁棒性，但也增加「错误模板竞争」；因此才有 identity 级聚合策略与严格 holdout 选策略。

### 与持久化

训练结束后矩阵写入 `faceguard_cpp_model.yml`；`load()` 时整库读入内存，识别阶段不再读磁盘图片。
