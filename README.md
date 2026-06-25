# FaceGuard Lab：人脸识别系统设计

这本来是为计算机视觉课程的实验 - 人脸识别系统设计的本地可运行系统，不过也简单拿出来当成仓库来用了。当前版本已经重构为双模式交互式实验台：上层是网页工作台，下层是模块化 C++/OpenCV 后端。系统完全本地运行，不上传图片；使用当前实验目录提供的 FERET 175 人数据集，并保留传统特征路线作为课程基线。

## 当前版本特点

- PCA 特征脸：保留全局脸型和主成分信息。
- Uniform LBP：增强光照变化下的局部纹理稳定性。
- Gabor 多方向纹理：补充边缘、方向和频域纹理信息。
- 三路距离融合：PCA/LBP/Gabor 分支加权融合，并自动标定内部拒识阈值。
- 多角度姿态补偿：训练登记固定小角度模板，网页识别时自动搜索 0、±8、±12 度的最佳对齐角。
- 分块鲁棒 LBP：LBP 距离保留最可靠的局部块，降低遮挡区域对整体判断的影响。
- 训练模式身份聚合：训练库识别可在身份级别聚合多个增强模板距离，避免单个扰动模板偶然误导分类；训练后会和 legacy 最近邻策略比较，只有严格 clean 指标更好才切换默认策略。
- 双模式工作台：
  - `gallery`：1225 张 FERET 全部登记为模板，用于闭集检索演示。
  - `train`：每人前 4 张训练、后 3 张测试，用于严格泛化评测。
- 内置 FERET 浏览：`gallery` 模式可直接浏览 1225 张登记样本，`train` 模式可浏览 700 张训练子集与 525 张测试子集。
- 异步任务系统：训练、严格评测、全库检索评测全部改为异步任务，前端轮询进度，不再同步卡住整页。
- 工程增强预留：后端可选接入 OpenCV 官方 YuNet + SFace ONNX 模型；模型缺失时自动回退到传统引擎。
- 浏览器界面：训练、模式切换、上传识别、内置样本识别、任务进度、评测结果都在本地页面完成。

## 运行

进入系统目录：

```bash
cd "../faceguard_lab"
```

### 快捷脚本

```bash
# 仅本地访问（默认 http://127.0.0.1:7860）
./scripts/start_backend.sh

# 本地服务 + ngrok 公网穿透（跨网段/外网打开网页）
./scripts/start_with_ngrok.sh
```

环境变量（可选）：

- `FACEGUARD_HOST`：默认 `127.0.0.1`
- `FACEGUARD_PORT`：默认 `7860`
- `NGROK_BIN`：ngrok 可执行文件路径

ngrok 首次使用需安装并配置 **Authtoken**（免费账号即可）：

1. 注册 ngrok：https://dashboard.ngrok.com/signup
2. 登录后打开：https://dashboard.ngrok.com/get-started/your-authtoken
3. 复制页面上的 Authtoken（一长串字符，不是密码，只用于绑定本机 ngrok 客户端）
4. 执行一次：

```bash
ngrok config add-authtoken <粘贴你的 Authtoken>
```

说明：这不是“内网穿透还要额外付费 token”。免费版也要 Authtoken，用来证明你是合法用户；隧道 URL 每次重启可能会变（免费域名随机分配）。你本机若已有 `~/.config/ngrok/ngrok.yml` 且能 `started tunnel`，说明已经配置过，可跳过这步。

脚本会打印 `Public URL`，不在同一网段的设备也可访问实验台；前端 API 为相对路径，无需改代码。

### 构建与命令行

项目使用 C++17 + OpenCV 后端，位于 `cpp_backend/`。后端负责 FERET 数据集切分、预处理、PCA/LBP/Gabor 特征、可选 SFace embedding、模板库构建、异步任务、评测输出和网页 API。

构建：

```bash
cmake -S cpp_backend -B cpp_backend/build
cmake --build cpp_backend/build
```

只训练和评测：

```bash
./cpp_backend/build/faceguard_cpp --train --evaluate --no-server
```

当前严格 train/test 评测结果见 `outputs/evaluation_cpp.json`：

- 干净 `0.80381`
- 高斯噪声 `0.63429`
- 低光照 `0.65714`
- 遮挡 `0.73905`
- 旋转 `0.71810`

当前全库闭集检索结果见 `outputs/evaluation_gallery_cpp.json`：

- `gallery_closed_set = 0.99673`

全库闭集检索可通过网页按钮或 API 单独运行：

```bash
# 启动服务后，在页面点击“全库检索评测”
# 或调用 POST /api/evaluate-gallery
```

启动 C++ 后端界面：

```bash
./cpp_backend/build/faceguard_cpp
```

如果不在项目根目录运行，需要显式指定项目根路径：

```bash
./cpp_backend/build/faceguard_cpp --root "../faceguard_lab"
```

## 目录

- `cpp_backend/`：C++17/OpenCV 后端，提供训练、评测、识别 API 和静态页面服务。
- `static/`：前端界面。
- `data/feret/`：从实验 zip 解出的 FERET 数据集。
- `resources/haarcascade_frontalface_alt.xml`：从实验 zip 解出的 Haar 检测器。
- `resources/models/`：可选放置 YuNet/SFace ONNX 模型，文件名前缀分别为 `face_detection_yunet` 和 `face_recognition_sface`。
- `models/faceguard_cpp_model.yml`：C++ 后端训练后生成的模型。
- `outputs/evaluation_cpp.json`：C++ 后端鲁棒性评测输出。
- `outputs/evaluation_gallery_cpp.json`：全库闭集检索评测输出，由 `/api/evaluate-gallery` 生成。
- `后端部署与推理说明.md`：后端部署、训练、推理、train/gallery 双模式原理与代码路径、ngrok 穿透。
- `项目验收说明.md`：实验要求覆盖度、准确率口径和课堂评价风险说明。
- `课堂演示稿.md`：课堂演示流程、讲解话术和问答备用回答。
- `scripts/start_backend.sh` / `scripts/start_with_ngrok.sh`：本地启动与 ngrok 一键启动。


## 识别模式说明

系统现在区分两种模式：

- `gallery`：界面默认模式。FERET 1225 张图片全部登记为已知身份模板，用于课程演示、随机抽查和闭集检索。
- `train`：泛化评测模式。只使用每人前 4 张训练图及增强模板，后 3 张作为未见测试图。该模式反映模型对未登记图片的泛化能力。

网页中的输入来源也按模式区分：

- `gallery`：`上传图片` / `FERET 全库`
- `train`：`上传图片` / `训练子集 700` / `测试子集 525`

训练模式下点击内置 FERET 样本时，结果区会同时展示：

- 预测身份
- 最近身份
- 是否触发拒识
- 引擎
- Top5 候选

这样既保留拒识语义，也方便课堂比较训练子集和测试子集的差异。

识别结果中的数字是 FERET 身份编号，例如 `175_06.bmp` 表示身份编号 175 的第 6 张图片；界面显示“身份编号 175”表示系统认为该图属于编号 175 的人。

## 本地 API

后端仍然是一个本地 C++ 服务，HTTP 层只调用 `FaceGuardModel` 门面类。

- `GET /api/status`：模型加载状态、当前激活引擎、两种模式说明、最近任务、输出文件状态。
- `GET /api/gallery`：返回页面样例库缩略图。
- `GET /api/dataset-items?bank=gallery|train&subset=gallery|train|test&page=&page_size=&q=`：分页返回内置 FERET 样本。
- `GET /api/jobs/:id`：异步任务状态、阶段、进度、耗时和结果。
- `POST /api/train`：异步训练，立即返回 `job_id`。
- `POST /api/evaluate`：异步严格 train/test 鲁棒性评测，只使用 `train` 模式。
- `POST /api/evaluate-gallery`：异步 FERET 1225 张全库闭集检索评测，只使用 `gallery` 模式。
- `POST /api/predict`：上传单图识别。表单字段只有 `image + bank`。
- `POST /api/predict-dataset`：识别内置 FERET 样本，参数为 `bank + subset + path_token`。

其中 `train / evaluate / evaluate-gallery` 全部是单工作线程串行任务，目的不是提速，而是避免多个重任务同时竞争内存与 CPU，导致浏览器看起来“卡住”。

## 后端模块职责

当前 C++ 代码保留单进程架构，避免为课程项目引入过重框架。HTTP 层只依赖 `FaceGuardModel`，内部按职责拆分：

- `FeretDataset`：枚举 FERET 图片、解析身份编号、执行前 4/后 3 切分。
- `DatasetCatalogService`：为前端提供 FERET 分页浏览和白名单 token 解析。
- `ImagePreprocessor`：统一负责 resize、CLAHE、Gamma、噪声、低光照、遮挡和旋转扰动。
- `TemplateBank`：表达训练库和全局登记库的特征矩阵、embedding、标签和路径。
- `TraditionalRecognitionEngine`：传统 PCA/LBP/Gabor 路线。
- `SFaceRecognitionEngine`：YuNet 检测 + SFace 对齐 / embedding 路线。
- `TrainingService`：构建训练库 / 登记库、增强模板、阈值和策略选择。
- `EvaluationService`：严格 train/test 和 gallery 闭集评测。
- `JobService`：单工作线程异步任务队列。
- `FaceGuardModel`：门面类，对 HTTP 层暴露训练、评测、识别、JSON 序列化这些稳定入口。

这种拆法的重点是让数据集、预处理、模板库、识别引擎、任务队列和 HTTP 接口各自有清楚职责，同时不把 80x80 FERET 实验项目拆成过重框架。

## 引擎与增强路线

当前默认推荐路线是：

1. 有官方 ONNX 模型时，优先走 `YuNet + SFace`
2. 无模型时，自动回退到 `traditional`

后端会在 `resources/models/` 下按文件名前缀搜索：

- `face_detection_yunet*.onnx`
- `face_recognition_sface*.onnx`

如果两者任意缺失，状态页会显示 `YuNet/SFace ONNX 模型缺失`，并自动回退到传统引擎，不会影响网站可用性。

`train` 模式中的“训练”在 SFace 路线里不是反向传播训练，而是：

- 提取训练图 embedding
- 构建样本模板库
- 构建身份 centroid
- 标定拒识阈值
- 在 clean holdout 上决定是否将增强引擎作为默认课堂主指标

## 工业级识别路线说明

工业系统通常不会只靠 PCA/LBP/Gabor。更常见的流程是：

1. 人脸检测
2. 关键点定位
3. 仿射对齐
4. 图像质量控制
5. 深度 embedding
6. 向量检索或相似度匹配
7. 阈值标定
8. 开放集评估

ArcFace / SFace / InsightFace 这一类深度特征是当前主流方向。

本项目没有直接切到完整 InsightFace 训练流水线，原因有两个：

- 课程目标强调可解释特征、分类器设计和本地可复现实验。
- 当前仓库是 C++/OpenCV 架构，接入 OpenCV 官方 YuNet + SFace 的成本比完整 InsightFace 更低。

因此本项目采用两层方案：

- 课堂基线：CLAHE、Gamma、增强扰动、分块 LBP、Gabor、角度搜索、身份聚合
- 工程增强：YuNet + SFace，可选 ONNX 接入

如果只想快速提升训练模式下外部图片识别稳定性，最简单可用的办法不是继续堆传统参数，而是补齐 `resources/models/` 下的 YuNet/SFace ONNX 模型，让系统优先走增强引擎。
访问算法原理页：启动服务后打开 `http://127.0.0.1:7860/model-lab.html`。
