const state = { modules: [], active: null, snippetExpanded: false, status: null };

async function api(path) {
  const res = await fetch(path);
  const data = await res.json();
  if (!res.ok || data.ok === false) throw new Error(data.error || res.statusText);
  return data;
}

function preprocessMathDelimiters(markdown) {
  if (!markdown) return markdown;
  let s = markdown;
  // Convert \( ... \) and \[ ... \] before marked strips backslashes
  s = s.replace(/\\\[\s*([\s\S]*?)\s*\\\]/g, (_, inner) => `\n\n$$\n${inner.trim()}\n$$\n\n`);
  s = s.replace(/\\\((.+?)\\\)/gs, (_, inner) => '$' + inner + '$');
  return s;
}

function renderMath(el) {
  if (window.renderMathInElement) {
    renderMathInElement(el, {
      delimiters: [
        { left: '$$', right: '$$', display: true },
        { left: '$', right: '$', display: false },
        { left: '\\(', right: '\\)', display: false },
        { left: '\\[', right: '\\]', display: true },
      ],
      throwOnError: false,
      ignoredTags: ['script', 'noscript', 'style', 'textarea', 'pre', 'code'],
    });
  }
}


async function loadMarkdown(moduleId) {
  const res = await fetch(`/model-lab/content/${moduleId}.md`);
  const text = await res.text();
  const html = marked.parse(preprocessMathDelimiters(text), { gfm: true, breaks: false });
  const body = document.getElementById('markdownBody');
  body.innerHTML = html;
  renderMath(body);
  if (window.mermaid) {
    mermaid.initialize({ startOnLoad: false, theme: 'neutral' });
    body.querySelectorAll('pre > code.language-mermaid').forEach((el) => {
      const div = document.createElement('div');
      div.className = 'mermaid';
      div.textContent = el.textContent;
      el.parentElement.replaceWith(div);
    });
    await mermaid.run({ querySelector: '.markdownBody .mermaid' });
  }
}

async function loadAnnotations(moduleId) {
  const el = document.getElementById('annotationBody');
  try {
    const res = await fetch(`/model-lab/annotations/${moduleId}.md`);
    if (!res.ok) {
      el.innerHTML = '<p class="muted">暂无本模块的扩展注解。</p>';
      return;
    }
    const text = await res.text();
    el.innerHTML = marked.parse(preprocessMathDelimiters(text), { gfm: true, breaks: false });
    renderMath(el);
  } catch (_) {
    el.textContent = '注解加载失败。';
  }
}

async function loadSnippet(moduleId, expand = false) {
  const q = expand ? '&expand=true' : '';
  const data = await api(`/api/model-lab/snippet?module=${encodeURIComponent(moduleId)}${q}`);
  const code = document.getElementById('snippetCode');
  code.textContent = data.content || '';
  document.getElementById('codeMeta').textContent = `${data.file} : ${data.start_line}-${data.end_line}${data.truncated ? '（已截断，可点展开完整函数）' : ''}`;
  if (window.hljs && hljs.highlightElement) {
    code.className = 'language-cpp';
    hljs.highlightElement(code);
  }
  await loadAnnotations(moduleId);
}

function renderNav() {
  const nav = document.getElementById('moduleNav');
  nav.innerHTML = state.modules.map(m => `
    <button type="button" class="moduleBtn ${state.active === m.id ? 'active' : ''}" data-id="${m.id}">
      <strong>${m.title}</strong><span>${m.summary}</span>
    </button>`).join('');
  nav.querySelectorAll('.moduleBtn').forEach(btn => {
    btn.onclick = () => selectModule(btn.dataset.id);
  });
}

async function selectModule(id) {
  state.active = id;
  state.snippetExpanded = false;
  const mod = state.modules.find(x => x.id === id);
  document.getElementById('moduleTitle').textContent = mod?.title || id;
  document.getElementById('moduleSummary').textContent = mod?.summary || '';
  const bank = ['gallery_closed_set', 'template_bank_build'].includes(id) ? 'gallery' : 'train';
  document.getElementById('benchLink').href = `/index.html?bank=${bank}`;
  renderNav();
  await Promise.all([loadMarkdown(id), loadSnippet(id, false)]);
}

async function boot() {
  const catalog = await api('/api/model-lab/catalog');
  state.modules = catalog.modules || [];
  try {
    const st = await api('/api/status');
    state.status = st.metadata || {};
    document.getElementById('statusMini').textContent = `引擎: ${st.active_engine || '--'} · 训练图 ${state.status.train_images || '--'} · 登记 ${state.status.gallery_images || '--'}`;
  } catch (e) {
    document.getElementById('statusMini').textContent = '状态读取失败（可先训练模型）';
  }
  renderNav();
  const initial = new URLSearchParams(location.search).get('module') || state.modules[0]?.id;
  if (initial) await selectModule(initial);

  document.getElementById('expandSnippet').onclick = async () => {
    state.snippetExpanded = !state.snippetExpanded;
    document.getElementById('expandSnippet').textContent = state.snippetExpanded ? '收起片段' : '展开完整函数';
    await loadSnippet(state.active, state.snippetExpanded);
  };
}

boot().catch(err => {
  document.getElementById('moduleTitle').textContent = 'Model Lab 加载失败';
  document.getElementById('moduleSummary').textContent = err.message;
});
