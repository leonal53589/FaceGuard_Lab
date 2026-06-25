### 整体作用

`recognizeBgr` 是 HTTP 层唯一需要的识别入口。它把「选引擎」「选模板库」「加锁」集中在一处，避免 `http_server.cpp` 直接操作 OpenCV 矩阵。

### 执行顺序

1. **规范化 bank**：`normalizeBank` 把非法值回落到 `gallery`。
2. **读锁 `stateRwMutex_`**：识别与训练/持久化共享模型状态；共享锁允许多个并发识别，训练写锁会阻塞识别。
3. **引擎分发**：
   - `snapshot_.activeEngine == "sface"` 且对应 bank 的 `embedding` 非空 → 走深度路线；
   - 否则 → `TraditionalRecognitionEngine::recognize`。
4. **阈值**：train 用 `unknownThreshold_`（传统）或 `enhancedUnknownThreshold_`（SFace）；gallery 闭集检索时常配合极大阈值或内置样本放宽拒识（在引擎内部 + 请求标志位完成）。

