## 为何异步

训练与全量评测 CPU/内存开销大。`JobService` 单工作线程串行执行，HTTP 立即返回 `job_id`，前端轮询 `GET /api/jobs/:id`。

## 任务类型

- `Train`
- `EvaluateTrain`
- `EvaluateGallery`

避免多个重任务同时竞争导致浏览器“卡死”。
