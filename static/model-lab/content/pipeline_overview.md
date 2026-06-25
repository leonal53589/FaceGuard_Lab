## 模块目标

说明一次 `POST /api/predict` 如何从上传图走到最终 `Prediction` JSON。

## 数据流

```mermaid
flowchart LR
  A[HTTP multipart] --> B[imdecode BGR]
  B --> C[FaceGuardModel::recognizeBgr]
  C --> D{active engine}
  D -->|traditional| E[Haar/中心裁剪 + 预处理]
  D -->|sface| F[YuNet 对齐 + embedding]
  E --> G[模板库匹配 train/gallery]
  F --> G
  G --> H[阈值拒识 + Top5]
```

## 与实验台关系

- `bank=gallery`：使用 1225 登记库，闭集检索。
- `bank=train`：使用增强训练模板库，强调泛化与拒识。

