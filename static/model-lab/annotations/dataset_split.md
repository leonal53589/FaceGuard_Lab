### 整体作用

`FeretDataset::split` 把 FERET 文件名解析为身份与序号，并在**每个身份内部**按 index 排序后切分，保证「前 4 张训练、后 3 张测试」可复现。

### 关键逻辑

- `parseLabel` / `parseIndex`：从 `175_06.bmp` 得到 label=`175`、index=`6`。
- 按 label 分组 → 组内按 index 排序 → 前 `trainPerId`（默认 4）张进入 `trainRows`，其余进入 `testRows`。
- `list()` 则不做切分，返回全库 1225 行，供 gallery 登记与闭集评测。

### 常见误区

- **gallery 全库登记**不等于「模型见过所有人」的泛化实验；那是闭集检索。
- train 模式下内置样本可 `relaxBuiltinReject`，对比最近身份，不改变测试集评测时的严格拒识。
