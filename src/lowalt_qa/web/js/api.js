const DEFAULT_TIMEOUT_MS = 240000;

async function requestJson(url, options = {}, timeoutMs = DEFAULT_TIMEOUT_MS) {
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), timeoutMs);
  try {
    const resp = await fetch(url, {
      ...options,
      signal: ctrl.signal,
      headers: {
        'Content-Type': 'application/json',
        ...(options.headers || {}),
      },
    });
    const text = await resp.text();
    let data = {};
    if (text) {
      try {
        data = JSON.parse(text);
      } catch {
        data = { detail: text };
      }
    }
    if (!resp.ok) {
      throw new Error(data.detail || `服务响应异常（状态码 ${resp.status}）`);
    }
    return data;
  } catch (err) {
    if (err.name === 'AbortError') {
      throw new Error('等待回答超时，问题较为复杂，建议稍后重试或在设置中检查模型连接。');
    }
    throw err;
  } finally {
    clearTimeout(timer);
  }
}

export function fetchHealth() {
  return requestJson('/api/health', { method: 'GET' }, 25000);
}

export function updateLlmConfig(payload) {
  return requestJson('/api/config/llm', {
    method: 'POST',
    body: JSON.stringify(payload),
  }, 15000);
}

export function askQuestion({ query, mode, provider, session_id, design_slots }) {
  return requestJson('/api/answer', {
    method: 'POST',
    body: JSON.stringify({
      query,
      mode,
      provider: provider || null,
      session_id: session_id || null,
      design_slots: design_slots && Object.keys(design_slots).length ? design_slots : null,
    }),
  });
}

export function compareModes({ query, provider, session_id, design_slots }) {
  return requestJson('/api/compare', {
    method: 'POST',
    body: JSON.stringify({
      query,
      provider: provider || null,
      session_id: session_id || null,
      design_slots: design_slots && Object.keys(design_slots).length ? design_slots : null,
    }),
  }, 360000);
}

export function fetchEvaluation() {
  return requestJson('/api/evaluation', { method: 'GET' }, 15000);
}

export function runEngineeringTool(toolName, args) {
  return requestJson('/api/tools/run', {
    method: 'POST',
    body: JSON.stringify({
      tool_name: toolName,
      arguments: args,
    }),
  }, 15000);
}
