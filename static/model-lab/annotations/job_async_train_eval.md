### 单工作线程

`JobService::workerLoop` 从队列取 job，调用 `FaceGuardModel::runJob`，训练/评测期间通过 `JobProgressSink` 更新阶段与计数。

### 与 HTTP 的契约

`POST /api/train` 等立即返回 `job_id`；前端轮询 `GET /api/jobs/:id` 获取 `stage/completed/total`。避免同步 HTTP 阻塞数分钟。

### 串行原因

FERET 全库评测与双重引擎训练内存占用高；并行重任务会导致识别延迟抖动。

### `runJob` 内部

按类型调用 `train()`、`evaluate()`、`evaluateGallery()`，结果 JSON 挂在 job 记录上，失败时写入 `error` 字段。
