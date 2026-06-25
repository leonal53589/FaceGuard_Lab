### `evaluateGalleryTraditional`

对全库 1225 张逐张识别：

- `req.bank = "gallery"`，模板库为 `galleryBank`；
- `unknownThreshold` 设为 `1e9`，并 `relaxBuiltinReject=true`；
- 统计 `rawLabel == item.label` 的比例 → **闭集检索准确率**（约 99.67%）。

### 相当于是

这是在问：「登记库已包含此人时，能否检索回正确身份编号？」不是「从未登记的外部人脸能否认对」。

### 与 train 鲁棒评测对比

train 评测在 **525 张测试图**上施加扰动，且使用真实拒识阈值，反映泛化与鲁棒性；两者不可混写在同一张指标表。
