### 比较对象

在 test 子集（或 limit 子集）上，对每张图分别用：

- `legacy_min`：模板级最近邻 + 身份去重；
- `identity_top3_mean`：同一身份取距离最小的 3 个模板求平均。

### 选择规则

仅当 **aggregate 正确数严格大于 legacy** 时，才把 `trainStrategy_` 设为 `identity_top3_mean`；否则保持 `legacy_min`。
