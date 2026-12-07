import { fetchHealth, updateLlmConfig } from './api.js';
import { initQaView, prefillQuestionAndFocus } from './view-qa.js?v=20261207b';
import { initToolsView } from './view-tools.js';
import { loadEvalView } from './view-eval.js';

const THEME_KEY = 'lowalt_ui_theme_v2';

const appState = {
  view: 'qa',
  provider: 'local',
};

const $ = (id) => document.getElementById(id);

function applyTheme(theme) {
  const safe = theme === 'dark' ? 'dark' : 'light';
  document.documentElement.setAttribute('data-theme', safe);
  try {
    localStorage.setItem(THEME_KEY, safe);
  } catch {
    // 忽略隐私模式存储限制
  }
}

async function refreshServiceHealth() {
  const dot = $('serviceDot');
  const statusEl = $('settingsStatusText');
  const subbarEl = $('subbarStatus');
  try {
    const data = await fetchHealth();
    const llm = data.llm || {};
    appState.provider = llm.active_provider || 'local';
    $('engineSel').value = appState.provider;
    $('cloudFields').hidden = appState.provider !== 'deepseek';
    if (llm.deepseek_model) {
      $('cloudModelSel').value = llm.deepseek_model;
    }

    if (llm.connected) {
      dot.className = 'status-dot ok';
      statusEl.textContent = appState.provider === 'deepseek'
        ? '当前状态：已连接云端在线模型'
        : '当前状态：本地离线模型已就绪';
    } else {
      dot.className = 'status-dot';
      statusEl.textContent = appState.provider === 'deepseek'
        ? '提示：云端模式尚未填写有效密钥'
        : '提示：本地服务未开启，可先启动本地推理或切至云端模式';
    }

    if (subbarEl) {
      subbarEl.textContent = `已收录 ${data.knowledge_entries || 0} 条领域知识（覆盖 ${data.knowledge_sources || 0} 份法规、标准与文献）`;
    }
  } catch {
    dot.className = 'status-dot err';
    statusEl.textContent = '无法连接后台服务，请确认已启动应用服务。';
    if (subbarEl) subbarEl.textContent = '暂未连接到后台服务';
  }
}

function setupTopbar() {
  const savedTheme = (() => {
    try {
      return localStorage.getItem(THEME_KEY) || 'light';
    } catch {
      return 'light';
    }
  })();
  applyTheme(savedTheme);

  $('themeBtn').addEventListener('click', () => {
    const cur = document.documentElement.getAttribute('data-theme');
    applyTheme(cur === 'dark' ? 'light' : 'dark');
  });

  $('settingsBtn').addEventListener('click', (e) => {
    e.stopPropagation();
    $('settingsPopover').hidden = !$('settingsPopover').hidden;
  });

  document.addEventListener('click', (e) => {
    const pop = $('settingsPopover');
    if (!pop.hidden && !pop.contains(e.target) && !$('settingsBtn').contains(e.target)) {
      pop.hidden = true;
    }
  });

  $('engineSel').addEventListener('change', (e) => {
    $('cloudFields').hidden = e.target.value !== 'deepseek';
  });

  $('saveSettingsBtn').addEventListener('click', async () => {
    const provider = $('engineSel').value;
    const payload = {
      provider,
      deepseek_model: $('cloudModelSel').value,
    };
    const key = $('cloudKeyInput').value.trim();
    if (key) payload.deepseek_api_key = key;

    $('saveSettingsBtn').disabled = true;
    try {
      await updateLlmConfig(payload);
      $('cloudKeyInput').value = '';
      await refreshServiceHealth();
      $('settingsPopover').hidden = true;
    } catch (err) {
      $('settingsStatusText').textContent = `保存失败：${err.message}`;
    } finally {
      $('saveSettingsBtn').disabled = false;
    }
  });

  document.querySelectorAll('.nav-pill').forEach((btn) => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.nav-pill').forEach((b) => b.setAttribute('aria-selected', 'false'));
      btn.setAttribute('aria-selected', 'true');
      appState.view = btn.dataset.view;
      ['qa', 'calc', 'eval'].forEach((v) => {
        $('view-' + v).hidden = v !== appState.view;
      });
      if (appState.view === 'eval') loadEvalView();
    });
  });
}

function bootstrap() {
  setupTopbar();
  initQaView({ getProvider: () => appState.provider });
  initToolsView({
    onAskWithParams: (questionText) => {
      document.querySelector('.nav-pill[data-view="qa"]').click();
      prefillQuestionAndFocus(questionText);
    },
  });
  refreshServiceHealth();
}

bootstrap();
