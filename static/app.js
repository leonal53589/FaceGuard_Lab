const $ = (id) => document.getElementById(id);
const state = {
  bank: 'gallery',
  source: 'gallery',
  subset: 'gallery',
  page: 1,
  pageSize: 24,
  query: '',
  datasetTotal: 0,
  datasetItems: [],
  selectedItem: null,
  currentFile: null,
  latestJobId: null,
  jobTimer: null,
  mode: 'gallery',
  latestMeta: {},
  modelRevision: 0,
  trainingInProgress: false,
  currentPreviewToken: null,
  currentPreviewLabel: '',
};

const modeCopy = {
  gallery: {
    title: '1225 张登记库闭集检索',
    note: 'FERET 全库作为登记模板，可以随机抽查和闭集检索。',
    eval: '全库检索检查每一张 FERET 图片是否能在 1225 张登记库中找回正确身份。',
    sources: [
      { key: 'upload', label: '上传图片', hint: '从文件系统拖入或选择本地图片。' },
      { key: 'gallery', label: 'FERET 全库', hint: '在 1225 张登记样本中点选一张。' },
    ],
    datasetTitle: 'FERET 全库',
    datasetHint: '从 1225 张登记样本中选择一张进行检索。',
    defaultSource: 'gallery',
    defaultSubset: 'gallery',
  },
  train: {
    title: '训练模式泛化评测',
    note: '每人前 4 张作为训练，后 3 张作为未见测试；外部上传图也可单独检索。',
    eval: '训练鲁棒性评测会在后 3 张测试图上分别加入噪声、低光照、遮挡和旋转扰动。',
    sources: [
      { key: 'upload', label: '上传图片', hint: '从文件系统拖入或选择本地图片。' },
      { key: 'train', label: '训练子集 700', hint: '每人前 4 张训练图。' },
      { key: 'test', label: '测试子集 525', hint: '每人后 3 张未见测试图。' },
    ],
    datasetTitle: '训练 / 测试子集',
    datasetHint: '训练模式下可查看 700 张训练图或 525 张测试图。',
    defaultSource: 'train',
    defaultSubset: 'train',
  },
};

function log(msg) {
  const stamp = new Date().toLocaleTimeString();
  const prev = $('log').textContent;
  $('log').textContent = `[${stamp}] ${msg}\n${prev}`;
}

async function api(path, opts = {}) {
  const res = await fetch(path, opts);
  const text = await res.text();
  const data = text ? JSON.parse(text) : {};
  if (!res.ok || data.ok === false) {
    const err = new Error(data.error || res.statusText);
    err.status = res.status;
    throw err;
  }
  return data;
}

function setMode(mode) {
  state.mode = mode;
  state.bank = mode;
  state.subset = modeCopy[mode].defaultSubset;
  state.source = modeCopy[mode].defaultSource;
  state.page = 1;
  state.query = '';
  $('galleryMode').classList.toggle('active', mode === 'gallery');
  $('trainMode').classList.toggle('active', mode === 'train');
  $('modeTitle').textContent = modeCopy[mode].title;
  $('modeNote').textContent = modeCopy[mode].note;
  $('evalHint').textContent = modeCopy[mode].eval;
  $('datasetTitle').textContent = modeCopy[mode].datasetTitle;
  $('datasetHint').textContent = modeCopy[mode].datasetHint;
  $('sourceHint').textContent = mode === 'gallery'
    ? '上传图片，或直接从 1225 张 FERET 登记库中点选。'
    : '上传图片，或从训练子集 700 / 测试子集 525 中点选。';
  renderSourceTabs();
  renderSourcePane();
  loadDataset();
  log(mode === 'gallery' ? '已切换到全局检索模式。' : '已切换到训练评测模式。');
}

function renderSourceTabs() {
  const sourceTabs = $('sourceTabs');
  const items = modeCopy[state.mode].sources;
  sourceTabs.innerHTML = items.map(item => {
    const active = item.key === state.source ? 'active' : '';
    return `<button type="button" class="sourceTab ${active}" data-source="${item.key}"><strong>${item.label}</strong><span>${item.hint}</span></button>`;
  }).join('');
  sourceTabs.querySelectorAll('button').forEach(btn => {
    btn.onclick = () => {
      state.source = btn.dataset.source;
      state.page = 1;
      state.currentFile = null;
      state.selectedItem = null;
      renderSourceTabs();
      renderSourcePane();
      loadDataset();
    };
  });
}

function renderSourcePane() {
  const uploadBox = $('uploadBox');
  uploadBox.classList.toggle('hidden', state.source !== 'upload');
}

function setSelectedInputPreview(src, label = '') {
  $('inputPreview').src = src || '';
  if (label) state.currentPreviewLabel = label;
}

async function refreshStatus() {
  const st = await api('/api/status');
  state.latestMeta = st.metadata || {};
  $('statusList').innerHTML = statusHtml(state.latestMeta, st.loaded, st.active_engine || state.latestMeta.active_engine);
  $('engineHint').textContent = st.loaded ? (state.latestMeta.engine_reason || '系统已就绪') : '请先训练模型';
  $('engineBadge').textContent = st.active_engine || state.latestMeta.active_engine || '--';
  $('engineBadge').className = `pill ${st.active_engine === 'sface' ? 'accent' : ''}`;
  $('heroStats').innerHTML = heroStatsHtml(state.latestMeta, st.loaded, st.active_engine);
  $('resultHint').textContent = st.loaded ? `当前默认引擎：${st.active_engine || state.latestMeta.active_engine || 'traditional'}` : '模型未训练';
  $('knownBadge').textContent = st.loaded ? 'READY' : 'IDLE';
  $('knownBadge').className = `pill ${st.loaded ? 'accent' : 'muted'}`;
  $('jobMessage').textContent = st.latest_job?.message || '暂无运行任务';
  state.modelRevision = Number(st.model_revision || state.latestMeta.model_revision || state.modelRevision || 0);
  state.trainingInProgress = Boolean(st.training_in_progress);
  $('trainBtn').disabled = state.trainingInProgress;
  $('galleryEvalBtn').disabled = Boolean(st.gallery_eval_in_progress);
  $('trainEvalBtn').disabled = Boolean(st.train_eval_in_progress);
  if (state.trainingInProgress) {
    $('engineHint').textContent = '模型训练中：当前识别仍使用训练前版本，完成后请重新识别。';
  }
  if (st.latest_job) {
    updateJobCard(st.latest_job);
  }
  $('evalHint').textContent = st.metadata?.modes?.[state.mode]?.description || modeCopy[state.mode].eval;
}

function statusHtml(meta, loaded, activeEngine) {
  if (!loaded) return '<dt>状态</dt><dd>未训练</dd><dt>操作</dt><dd>点击训练模型</dd>';
  return `
    <dt>状态</dt><dd>已加载</dd>
    <dt>数据集</dt><dd>${escapeHtml(meta.dataset || '--')}</dd>
    <dt>身份数</dt><dd>${meta.subjects || '--'}</dd>
    <dt>训练图</dt><dd>${meta.train_images || '--'}</dd>
    <dt>登记库</dt><dd>${meta.gallery_images || '--'}</dd>
    <dt>测试图</dt><dd>${meta.test_images || '--'}</dd>
    <dt>默认引擎</dt><dd>${escapeHtml(activeEngine || meta.active_engine || '--')}</dd>
    <dt>训练策略</dt><dd>${escapeHtml(meta.latest_summary ? (meta.latest_summary.train_clean_accuracy !== undefined ? '已标定' : '--') : '--')}</dd>`;
}

function heroStatsHtml(meta, loaded, activeEngine) {
  const trainAcc = meta.latest_summary?.train_clean_accuracy ?? '--';
  const galleryAcc = meta.latest_summary?.gallery_accuracy ?? '--';
  const defaultEngine = loaded ? (activeEngine || meta.active_engine || '--') : '--';
  return `
    <div><span>训练准确率</span><strong>${formatPercent(trainAcc)}</strong></div>
    <div><span>闭集检索</span><strong>${formatPercent(galleryAcc)}</strong></div>
    <div><span>引擎</span><strong>${escapeHtml(defaultEngine)}</strong></div>`;
}

function formatPercent(value) {
  if (value === '--' || value === undefined || value === null || Number.isNaN(Number(value))) return '--';
  return `${(Number(value) * 100).toFixed(1)}%`;
}

function escapeHtml(value) {
  return String(value)
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;')
    .replaceAll("'", '&#39;');
}

function updateJobCard(job) {
  state.latestJobId = job.id;
  $('jobStage').textContent = job.stage || job.status || 'idle';
  $('jobCount').textContent = `${job.completed || 0} / ${job.total || 0}`;
  $('jobMessage').textContent = job.message || job.status || '暂无运行任务';
  const total = Number(job.total || 0);
  const completed = Number(job.completed || 0);
  const progress = total > 0 ? Math.max(0, Math.min(100, (completed / total) * 100)) : (job.status === 'succeeded' ? 100 : 0);
  $('jobFill').style.width = `${progress}%`;
}

async function pollJob(jobId) {
  if (state.jobTimer) {
    clearInterval(state.jobTimer);
  }
  const tick = async () => {
    try {
      const data = await api(`/api/jobs/${jobId}`);
      updateJobCard(data.job);
      if (data.job.status === 'succeeded') {
        clearInterval(state.jobTimer);
        state.jobTimer = null;
        log(`${data.job.type} 完成，用时 ${Number(data.job.duration_seconds || 0).toFixed(2)}s。`);
        if (data.job.result?.results) {
          renderEval(data.job.result.results);
        }
        await refreshStatus();
      } else if (data.job.status === 'failed') {
        clearInterval(state.jobTimer);
        state.jobTimer = null;
        log(`${data.job.type} 失败：${data.job.error || data.job.message || '未知错误'}`);
        await refreshStatus();
      }
    } catch (e) {
      clearInterval(state.jobTimer);
      state.jobTimer = null;
      log(`任务轮询失败：${e.message}`);
    }
  };
  await tick();
  state.jobTimer = setInterval(tick, 700);
}

async function loadDataset() {
  const bank = state.mode;
  const subset = state.source === 'upload' ? (state.mode === 'gallery' ? 'gallery' : 'train') : state.source;
  const params = new URLSearchParams({
    bank,
    subset,
    q: state.query,
    page: String(state.page),
    page_size: String(state.pageSize),
  });
  if (state.source === 'upload') {
    $('datasetGrid').innerHTML = `<div class="datasetEmpty">当前输入来源为上传图片。</div>`;
    $('pageInfo').textContent = '上传模式';
    $('prevPage').disabled = true;
    $('nextPage').disabled = true;
    return;
  }
  const data = await api(`/api/dataset-items?${params.toString()}`);
  state.datasetItems = data.items || [];
  state.datasetTotal = data.total || 0;
  renderDatasetGrid();
  $('pageInfo').textContent = `${data.page} / ${Math.max(1, Math.ceil((data.total || 0) / (data.page_size || state.pageSize)))}`;
  $('prevPage').disabled = data.page <= 1;
  $('nextPage').disabled = data.page * data.page_size >= data.total;
}

function renderDatasetGrid() {
  const grid = $('datasetGrid');
  if (!state.datasetItems.length) {
    grid.innerHTML = '<div class="datasetEmpty">没有匹配的样本。</div>';
    return;
  }
  grid.innerHTML = state.datasetItems.map(item => `
    <button type="button" class="datasetCard ${state.currentPreviewToken === item.path_token ? 'active' : ''}" data-token="${escapeHtml(item.path_token)}">
      <img src="${item.thumb_url}" alt="${escapeHtml(item.label)}" />
      <div class="datasetMeta">
        <strong>${escapeHtml(item.label)}</strong>
        <span>${escapeHtml(item.subset)}</span>
      </div>
    </button>`).join('');
  grid.querySelectorAll('.datasetCard').forEach(card => {
    card.onclick = async () => {
      const token = card.dataset.token;
      state.currentPreviewToken = token;
      state.selectedItem = state.datasetItems.find(x => x.path_token === token) || null;
      renderDatasetGrid();
      await recognizeDatasetItem(state.selectedItem);
    };
  });
}

async function recognizeDatasetItem(item) {
  if (!item) return;
  const payload = { bank: state.mode, subset: item.subset, path_token: item.path_token };
  log(`识别内置样本：${item.label}`);
  setSelectedInputPreview(item.thumb_url, `${item.label} / ${item.subset}`);
  const data = await api('/api/predict-dataset', { method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(payload) });
  drawPrediction(data.prediction, true);
}

function renderEval(rows) {
  const names = { clean: '干净', gaussian: '高斯噪声', salt_pepper: '椒盐噪声', low_light: '低光照', occlusion: '遮挡', rotation: '旋转', gallery_closed_set: '全库闭集' };
  $('evalBars').innerHTML = rows.map(r => {
    const legacy = Number.isFinite(r.legacy_accuracy) && r.strategy !== 'legacy_min'
      ? `<p>legacy：${(r.legacy_accuracy * 100).toFixed(1)}%</p>` : '';
    const width = Math.max(2, Number(r.accuracy || 0) * 100);
    return `<div class="evalCard"><h4>${names[r.condition] || r.condition}</h4><div class="num">${(Number(r.accuracy || 0) * 100).toFixed(1)}%</div><div class="track"><div class="fill" style="width:${width}%"></div></div><p>${r.correct}/${r.total} 正确 · ${escapeHtml(r.engine || '')}</p><p>${escapeHtml(r.strategy || '')}</p>${legacy}</div>`;
  }).join('');
}

function drawPrediction(p, builtin = false) {
  if (p.face_preview) {
    $('facePreview').src = p.face_preview;
  }
  const color = p.known ? 'var(--primary)' : 'var(--error)';
  $('knownBadge').textContent = p.known ? 'KNOWN' : 'UNKNOWN';
  $('knownBadge').className = `pill ${p.known ? 'accent' : 'danger'}`;
  $('resultBox').className = 'pred';
  const labelText = p.label === 'UNKNOWN' ? 'UNKNOWN' : `身份编号 ${p.label}`;
  const rawText = p.raw_label ? `身份编号 ${p.raw_label}` : '--';
  const qualityText = p.quality?.note ? `<div class="qualityNote">${escapeHtml(p.quality.note)}</div>` : '';
  $('resultBox').innerHTML = `
    <div class="big" style="color:${color}">${labelText}</div>
    <div class="metric"><span>原始最近身份</span><strong>${rawText}</strong></div>
    <div class="metric"><span>置信度</span><strong>${(Number(p.confidence || 0) * 100).toFixed(1)}%</strong></div>
    <div class="metric"><span>融合距离</span><strong>${Number(p.score || 0).toFixed(4)}</strong></div>
    <div class="metric"><span>模式</span><strong>${p.bank === 'train' ? '训练评测' : '全局检索'}</strong></div>
    <div class="metric"><span>引擎</span><strong>${escapeHtml(p.engine || 'traditional')}</strong></div>
    <div class="metric"><span>对齐角度</span><strong>${Number(p.alignment_angle || 0).toFixed(0)}°</strong></div>
    <div class="metric"><span>输入来源</span><strong>${builtin ? `内置 ${escapeHtml(p.matched_subset || p.subset || '')}` : '上传图片'}</strong></div>
    ${qualityText}`;
  $('top5').innerHTML = (p.top5 || []).map(x => `<div class="bar"><span>${escapeHtml(x.label)}</span><div class="track"><div class="fill" style="width:${Math.max(3, Number(x.confidence || 0) * 100)}%"></div></div><span>${(Number(x.confidence || 0) * 100).toFixed(1)}%</span></div>`).join('');
  $('resultHint').textContent = builtin ? '内置样本已完成识别' : '外部上传图片已完成识别';
}

async function runPredictFromUpload() {
  if (!state.currentFile) {
    log('请先选择图片。');
    return;
  }
  const fd = new FormData();
  fd.append('image', state.currentFile);
  fd.append('bank', state.mode);
  $('predictBtn').disabled = true;
  try {
    const data = await api('/api/predict', { method: 'POST', body: fd });
    drawPrediction(data.prediction, false);
    log(`识别完成：${data.prediction.label}，引擎=${data.prediction.engine}，bank=${data.prediction.bank}`);
  } catch (e) {
    log('识别失败：' + e.message);
  } finally {
    $('predictBtn').disabled = false;
  }
}

function bindUpload() {
  const input = $('file');
  input.onchange = () => {
    const f = input.files[0];
    if (!f) return;
    if (f.size > 4 * 1024 * 1024) {
      log('图片超过 4MB，请压缩后重试。');
      input.value = '';
      return;
    }
    state.currentFile = f;
    state.selectedItem = null;
    state.currentPreviewToken = null;
    setSelectedInputPreview(URL.createObjectURL(f), f.name);
    log(`选择文件：${f.name}`);
  };
  const drop = $('uploadBox');
  drop.addEventListener('dragover', (e) => {
    e.preventDefault();
    drop.classList.add('dragging');
  });
  drop.addEventListener('dragleave', () => drop.classList.remove('dragging'));
  drop.addEventListener('drop', (e) => {
    e.preventDefault();
    drop.classList.remove('dragging');
    const f = e.dataTransfer.files[0];
    if (!f) return;
    if (f.size > 4 * 1024 * 1024) {
      log('图片超过 4MB，请压缩后重试。');
      return;
    }
    state.currentFile = f;
    input.files = e.dataTransfer.files;
    setSelectedInputPreview(URL.createObjectURL(f), f.name);
    log(`拖入图片：${f.name}`);
  });
}

async function loadGalleryPreview() {
  const data = await api('/api/gallery');
  $('inputPreview').src = data.items?.[0]?.image || '';
}

$('galleryMode').onclick = () => setMode('gallery');
$('trainMode').onclick = () => setMode('train');
$('predictBtn').onclick = runPredictFromUpload;
$('trainBtn').onclick = async () => {
  $('trainBtn').disabled = true;
  log('开始训练模型。');
  try {
    const data = await api('/api/train', { method: 'POST' });
    log(`训练任务已提交：${data.job_id}`);
    await pollJob(data.job_id);
  } catch (e) {
    log((e.status === 409 ? '训练任务已在队列或运行中。' : '训练失败：' + e.message));
  } finally {
    $('trainBtn').disabled = false;
  }
};
$('galleryEvalBtn').onclick = async () => {
  $('galleryEvalBtn').disabled = true;
  log('开始全库检索评测。');
  try {
    const data = await api('/api/evaluate-gallery', { method: 'POST' });
    log(`评测任务已提交：${data.job_id}`);
    await pollJob(data.job_id);
  } catch (e) {
    log((e.status === 409 ? '评测任务已在队列或运行中。' : '评测失败：' + e.message));
  } finally {
    $('galleryEvalBtn').disabled = false;
  }
};
$('trainEvalBtn').onclick = async () => {
  $('trainEvalBtn').disabled = true;
  log('开始训练鲁棒性评测。');
  try {
    const data = await api('/api/evaluate', { method: 'POST' });
    log(`评测任务已提交：${data.job_id}`);
    await pollJob(data.job_id);
  } catch (e) {
    log((e.status === 409 ? '评测任务已在队列或运行中。' : '评测失败：' + e.message));
  } finally {
    $('trainEvalBtn').disabled = false;
  }
};
$('datasetSearch').oninput = debounce((e) => {
  state.query = e.target.value.trim();
  state.page = 1;
  loadDataset().catch(err => log(err.message));
}, 250);
$('prevPage').onclick = () => {
  if (state.page > 1) {
    state.page -= 1;
    loadDataset().catch(err => log(err.message));
  }
};
$('nextPage').onclick = () => {
  state.page += 1;
  loadDataset().catch(err => log(err.message));
};

function debounce(fn, wait) {
  let timer = null;
  return (...args) => {
    if (timer) clearTimeout(timer);
    timer = setTimeout(() => fn(...args), wait);
  };
}

async function boot() {
  bindUpload();
  renderSourceTabs();
  renderSourcePane();
  const bank = new URLSearchParams(location.search).get('bank');
  setMode(bank === 'train' ? 'train' : 'gallery');
  await refreshStatus();
  await loadDataset();
  await loadGalleryPreview();
}

boot().catch(e => log(e.message));
