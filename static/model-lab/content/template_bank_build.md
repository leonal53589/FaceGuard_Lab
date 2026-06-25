## TemplateBank 结构

同时保存 PCA/LBP/Gabor 矩阵行、标签、路径、子集标记。

## train vs gallery

- **train**：`augment=true`，每张原图扩展 8 种扰动模板
- **gallery**：仅 `clean`，一人一张登记模板

因此 train 模板数远大于 700，gallery 为 1225。
