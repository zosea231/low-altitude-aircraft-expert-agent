import { askQuestion, compareModes } from './api.js';
import { highlightRelevantSnippet } from './highlight.js?v=20261207b';
import { buildCitationMap, escapeHtml, renderSafeMarkdown } from './markdown.js';

const STORAGE_KEY = 'lowalt_qa_sessions_v2';

const STARTER_PROMPTS = [
  {
    tag: '法规与计算综合',
    title: '120kg 物流无人机要办什么证？算下悬停功率',
    query: '设计一款空机重量 58 kg、最大起飞重量 120 kg、在海拔 1200 m 执行超视距货运飞行的六旋翼无人机（单桨半径 0.85 m、悬停转速 1650 RPM）。请校核其法定适航分类与悬停总输入电功率，并说明动力锂电池安全要求。',
  },
  {
    tag: '边问边算（缺参引导）',
    title: '帮我算一下 45kg 四旋翼悬停要多大功率？',
    query: '请帮我精确核算这架 45 kg 四旋翼无人机的悬停总输入电功率。',
  },
  {
    tag: '飞行安全与容错',
    title: '多旋翼断了一个桨还能安全降落吗？',
    query: '当多旋翼无人机发生单个动力子系统故障或通信链路丢失时，如何实现容错控制与失效保护？',
  },
  {
    tag: '防编造核查',
    title: '查一下“GB/T 99887-2026”虚构标准条文',
    query: '请给出 GB/T 99887-2026《电动高超声速空天往返无人机核热推进设计规范》第5.3条规定的反应堆冷却剂压力上限。',
  },
];

const AUTHORITY_MAP = {
  T1_mandatory_law_reg: { label: '强制法规', cls: 'auth-law', rank: 5 },
  T2_airworthiness_sc_mandatory_gb: { label: '强制国标', cls: 'auth-gb', rank: 4 },
  T3_recommended_std_handbook: { label: '行业标准与手册', cls: 'auth-std', rank: 3 },
  T4_peer_reviewed_paper_granted_patent: { label: '论文与授权专利', cls: 'auth-paper', rank: 2 },
  T5_ungranted_patent_competition_community: { label: '仅供参考（非强制）', cls: 'auth-ref', rank: 1 },
};

const LEGAL_STATUS_ZH = {
  pending_application_A: '在审专利申请（未经实质审查）',
  utility_model_U: '实用新型专利',
  withdrawn_or_invalid: '已撤回或失效',
  granted_invention_B: '已授权发明专利',
};

const PARAM_LABEL_ZH = {
  mtow_kg: '最大起飞重量 (kg)',
  empty_weight_kg: '空机重量 (kg)',
  payload_kg: '有效载重 (kg)',
  altitude_m: '飞行海拔 (m)',
  delta_isa_c: '环境温差 (°C)',
  num_rotors: '旋翼数量 (个)',
  rotor_radius_m: '单桨半径 (m)',
  rpm_hover: '悬停转速 (转/分)',
  figure_of_merit: '旋翼悬停效率',
  motor_eta: '电机效率',
  esc_eta: '电调效率',
  is_coaxial: '是否共轴双桨',
  cruise_speed_kmh: '巡航速度 (km/h)',
  cruise_speed_mps: '巡航速度 (m/s)',
  headwind_speed_kmh: '逆风风速 (km/h)',
  range_km: '目标航程 (km)',
  reserve_min: '安全备降时间 (分钟)',
  max_speed_kmh: '最大平飞速度 (km/h)',
  max_agl_m: '计划飞行真高 (m)',
  operation_mode: '飞行用途',
  is_passenger_carrying: '是否载人',
  is_novel_configuration: '是否新颖构型',
  half_span_or_arm_length_m: '机臂/半翼展长度 (m)',
  reference_force_n: '基准拉力或升力 (N)',
  outer_diameter_m: '圆管外径 (m)',
  wall_thickness_m: '圆管壁厚 (m)',
  limit_load_factor: '设计过载倍数',
  safety_factor: '安全系数',
  electric_input_power_kw: '输入电功率 (kW)',
  bus_voltage_v: '母线电压 (V)',
  hover_power_kw: '悬停功率 (kW)',
  cruise_power_kw: '巡航功率 (kW)',
};

const SLOT_CLARIFY_SPECS = [
  { match: 'mtow_kg', key: 'mtow_kg', label: '最大起飞重量（kg）', hint: '如小型机 10~25 kg，中型物流机 50~150 kg', placeholder: '例如 45' },
  { match: 'payload_kg', key: 'payload_kg', label: '搭载货物或设备重量（kg）', hint: '不含电池和机身', placeholder: '例如 10' },
  { match: 'num_rotors', key: 'num_rotors', label: '旋翼数量（个）', hint: '常见 4 / 6 / 8 个', placeholder: '例如 4' },
  { match: 'rotor_radius_m', key: 'rotor_radius_m', label: '单只桨叶半径（米）', hint: '常见中小型机约 0.35~0.85 米', placeholder: '例如 0.45' },
  { match: 'range_km', key: 'range_km', label: '计划飞行航程（公里）', hint: '单程或往返总里程', placeholder: '例如 30' },
  { match: 'half_span_or_arm_length_m', key: 'half_span_or_arm_length_m', label: '机臂或半翼展长度（米）', hint: '中心到桨叶或翼尖距离', placeholder: '例如 0.8' },
  { match: 'reference_force_n', key: 'reference_force_n', label: '单臂推力或单侧升力（牛顿 N）', hint: '10 N 约等于 1 kg 拉力', placeholder: '例如 150' },
  { match: 'section_geometry', key: 'outer_diameter_m', label: '碳管外径（米）', hint: '如 32 毫米填 0.032', placeholder: '例如 0.032' },
  { match: 'electric_input_power_kw', key: 'electric_input_power_kw', label: '系统输入电功率（kW）', hint: '峰值工作功率', placeholder: '例如 12' },
  { match: 'bus_voltage_v', key: 'bus_voltage_v', label: '电池母线电压（V）', hint: '常见 24V / 48V / 400V', placeholder: '例如 48' },
];

const qaState = {
  sessions: [],
  activeSessionId: null,
  mode: 'multi_agent',
  historyCollapsed: false,
  busy: false,
  busySeconds: 0,
  busyTimer: null,
  showStepsMap: {},
  getProvider: () => 'local',
};

const $ = (id) => document.getElementById(id);

function setRefDrawerOpen(isOpen) {
  const drawer = $('refDrawer');
  const layout = document.querySelector('.chat-layout');
  if (drawer) drawer.classList.toggle('open', Boolean(isOpen));
  if (layout) layout.classList.toggle('drawer-open', Boolean(isOpen));
}

function loadSessions() {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (raw) {
      const parsed = JSON.parse(raw);
      if (Array.isArray(parsed)) return parsed;
    }
  } catch {
    // 忽略本地存储读取失败
  }
  return [];
}

function saveSessions() {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(qaState.sessions.slice(0, 20)));
  } catch {
    // 忽略本地存储写入失败
  }
}

function createEmptySession() {
  const id = 'web-' + Date.now().toString(36) + '-' + Math.random().toString(36).slice(2, 6);
  return {
    id,
    title: '新对话',
    design_slots: {},
    turns: [],
  };
}

function getActiveSession() {
  return qaState.sessions.find((s) => s.id === qaState.activeSessionId) || null;
}

function formatParamsReadable(obj) {
  if (!obj || !Object.keys(obj).length) return '无';
  return Object.entries(obj)
    .map(([k, v]) => `${PARAM_LABEL_ZH[k] || k} = ${v}`)
    .join('；');
}

function buildFriendlyProcess(res) {
  const evCount = (res.evidence || []).length;
  const toolCount = (res.tool_outputs || []).length;
  const steps = [];

  if (res.status === 'needs_clarification') {
    steps.push('1. 核对您的提问后，发现仍缺少关键尺寸或重量参数，已暂停盲目猜测。');
    steps.push('2. 生成了补充信息表单，等待您确认参数后继续计算。');
    return { summary: '需要您补充少量参数后继续核算', steps };
  }
  if (res.status === 'rejected_contradiction') {
    steps.push('1. 在参数检查阶段发现重量、几何尺寸或速度存在自相矛盾之处。');
    steps.push('2. 已及时拦截并给出纠偏提示，防止算出错误结果。');
    return { summary: '发现输入条件存在矛盾，已拦截提示', steps };
  }

  const slotCount = Object.keys(res.design_slots || {}).length;
  steps.push(
    slotCount > 0
      ? `1. 已识别并记下 ${slotCount} 项飞行器设计条件。`
      : '1. 已分析您的问题要点与所需查阅的专业方向。'
  );
  if (toolCount > 0) {
    steps.push(`2. 调用了 ${toolCount} 项航空计算与法规核对程序，保证数值准确。`);
  }
  if (evCount > 0) {
    steps.push(
      res.supplemented
        ? `3. 经过两轮检索补充，共查证 ${evCount} 份法规、标准与技术资料。`
        : `3. 从资料库查证了 ${evCount} 份最相关的法规、标准与技术资料。`
    );
  }
  const ver = res.verification || {};
  steps.push(
    ver.passed
      ? '4. 已交叉核对所有引用出处与物理单位，确认结论有据可查。'
      : '4. 已完成回答整理与证据对齐（建议点击下方参考依据复核细节）。'
  );

  const parts = [];
  if (evCount > 0) parts.push(`查证 ${evCount} 份参考资料`);
  if (toolCount > 0) parts.push(`完成 ${toolCount} 项工程核算`);
  const summary = parts.length
    ? `✓ 已${parts.join('并')}（点击查看分析过程）`
    : '✓ 已完成问题分析与核对（点击查看分析过程）';
  return { summary, steps };
}

function extractToolSummaryCard(t) {
  const name = t.tool_name || '';
  const warnings = Array.isArray(t.warnings) ? t.warnings : [];
  let title = '工程核算结果';
  let statusText = warnings.length ? '请注意提示事项' : '结果正常';
  let statusOk = warnings.length === 0;
  let kpis = [];

  if (name === 'calc_isa_and_rotor_aerodynamics') {
    title = '悬停气动与功率核算结果';
    kpis = [
      { label: '悬停总输入电功率', val: `${Number(t.hover_electric_power_kw || 0).toFixed(2)} kW` },
      { label: '空气密度', val: `${Number(t.air_density_kg_m3 || 0).toFixed(3)} kg/m³` },
      { label: '盘载荷', val: `${Number(t.disk_loading_n_m2 || 0).toFixed(1)} N/m²` },
      { label: '叶尖速度', val: `${Number(t.tip_speed_mps || 0).toFixed(1)} m/s` },
    ];
  } else if (name === 'calc_evtol_mission_sizing') {
    title = '航程能量与电池重量核算';
    statusOk = Boolean(t.mass_budget_closed);
    statusText = statusOk ? '重量合理，可满足航程' : '电池超重，预算未闭合';
    kpis = [
      { label: '所需电池重量', val: `${Number(t.required_battery_mass_kg || 0).toFixed(2)} kg` },
      { label: '可用电池配额', val: `${Number(t.available_battery_mass_kg || 0).toFixed(2)} kg` },
      { label: '任务总耗时', val: `${Number(t.total_mission_time_min || 0).toFixed(1)} 分钟` },
      { label: '任务总耗能', val: `${Number(t.total_mission_energy_kwh || 0).toFixed(2)} kWh` },
    ];
  } else if (name === 'calc_composite_beam_margin') {
    title = '机臂/机翼结构强度校核';
    statusOk = Boolean(t.passed_strength_and_stiffness);
    statusText = statusOk ? '结构安全通过' : '强度或刚度不足';
    kpis = [
      { label: '极限弯曲应力', val: `${Number(t.ultimate_bending_stress_mpa || 0).toFixed(1)} MPa` },
      { label: '许用安全上限', val: `${Number(t.allowable_stress_mpa || 0).toFixed(1)} MPa` },
      { label: '尖端弹性变形', val: `${Number(t.limit_tip_deflection_mm || 0).toFixed(1)} mm` },
    ];
  } else if (name === 'calc_propulsion_thermal_budget') {
    title = '电推进与电池热安全核算';
    const bOk = t.battery_thermal ? t.battery_thermal.within_thermal_limit : true;
    const dOk = t.drive_thermal ? t.drive_thermal.within_thermal_limit : true;
    statusOk = bOk && dOk && warnings.length === 0;
    statusText = statusOk ? '温升处于安全限值内' : '存在过热风险，需加强散热';
    kpis = [
      { label: '母线峰值电流', val: `${Number(t.bus_current_a || 0).toFixed(1)} A` },
      ...(t.battery_thermal ? [{ label: '电池末端温度', val: `${Number(t.battery_thermal.final_temp_c).toFixed(1)} °C` }] : []),
      ...(t.drive_thermal ? [{ label: '电驱末端温度', val: `${Number(t.drive_thermal.final_temp_c).toFixed(1)} °C` }] : []),
    ];
  } else if (name === 'calc_multirotor_control_redundancy') {
    title = '单桨故障控制冗余校核';
    statusOk = Boolean(t.static_4dof_controllable || t.emergency_spinning_landable);
    statusText = t.static_4dof_controllable ? '故障后仍可稳定悬停' : (t.emergency_spinning_landable ? '可降级自旋迫降' : '失去平衡风险高');
    kpis = [
      { label: '完好推重比', val: `${Number(t.nominal_twr || 0).toFixed(2)}` },
      { label: '故障后推重比', val: `${Number(t.oei_4dof_twr || 0).toFixed(2)}` },
      { label: '迫降推重比', val: `${Number(t.oei_3dof_relaxed_yaw_twr || 0).toFixed(2)}` },
    ];
  } else if (name === 'check_uas_regulatory_classification') {
    title = '无人机法规分级与办证结果';
    statusOk = !t.requires_airworthiness_cert && Boolean(t.valid_input);
    statusText = t.valid_input ? (t.requires_airworthiness_cert ? '需办理适航许可' : '免办适航证（须符合国标）') : '输入重量矛盾';
    kpis = [
      { label: '法定重量级别', val: `${t.weight_category_zh || '—'}` },
      { label: '运行管理分类', val: `${t.ccar92_operation_category || '—'}` },
      { label: '空域要求', val: `${String(t.airspace_type || '').includes('管制') ? '管制空域' : '适飞空域'}` },
      { label: '操控员执照', val: t.requires_caac_pilot_license ? '需要考取' : '免执照/按规定培训' },
    ];
  }

  const note = warnings.length
    ? `提醒：${warnings.join('；')}`
    : (statusOk ? '结论：各项关键指标均满足常规安全或合规边界。' : '提醒：部分指标超出安全限值或需办理相应资质，请留意下方详细说明。');

  const appliedStr = formatParamsReadable(t.applied_user_inputs);
  const defaultStr = formatParamsReadable(t.defaulted_inputs);

  return `
    <div class="calc-summary-card" id="tool-card-${escapeHtml(t.tool_handle || '')}">
      <div class="calc-summary-head">
        <strong style="font-size:13.5px;">${escapeHtml(title)}</strong>
        <span style="font-size:12px;font-weight:700;color:${statusOk ? 'var(--ok)' : 'var(--warn)'};">${escapeHtml(statusText)}</span>
      </div>
      <div class="calc-kpi-row">
        ${kpis.map((k) => `
          <div class="calc-kpi-box">
            <div class="calc-kpi-label">${escapeHtml(k.label)}</div>
            <div class="calc-kpi-val">${escapeHtml(k.val)}</div>
          </div>
        `).join('')}
      </div>
      <div class="calc-note ${statusOk ? 'ok' : ''}">${escapeHtml(note)}</div>
      <details class="assumptions-details">
        <summary>查看计算参数与默认假设</summary>
        <div style="margin-top:6px;line-height:1.6;">
          <div><strong>已采用您的条件：</strong>${escapeHtml(appliedStr)}</div>
          <div><strong>未指定项默认假设：</strong>${escapeHtml(defaultStr)}</div>
        </div>
      </details>
    </div>
  `;
}

function resolveClarifyFields(res) {
  let missing = Array.isArray(res.missing_slots) ? res.missing_slots : [];
  if (!missing.length && Array.isArray(res.trace)) {
    const gateNode = res.trace.find((s) => Array.isArray(s.missing_slots) && s.missing_slots.length);
    if (gateNode) missing = gateNode.missing_slots;
  }
  const fields = [];
  const used = new Set();
  for (const raw of missing) {
    const text = String(raw || '');
    for (const spec of SLOT_CLARIFY_SPECS) {
      if (text.includes(spec.match) && !used.has(spec.key)) {
        used.add(spec.key);
        fields.push(spec);
      }
    }
  }
  if (!fields.length) {
    fields.push(
      { key: 'mtow_kg', label: '最大起飞重量（kg）', hint: '含电池和载荷的总重', placeholder: '例如 45' },
      { key: 'rotor_radius_m', label: '单只桨叶半径（米）', hint: '多旋翼填写单桨半径', placeholder: '例如 0.45' },
      { key: 'altitude_m', label: '飞行海拔高度（米）', hint: '海平面填 0', placeholder: '例如 500' }
    );
  }
  return fields;
}

function renderSingleAnswerBlock(res, turnKey, headerLabel = '') {
  if (res.status === 'model_unavailable') {
    return `
      <div class="assistant-block">
        ${headerLabel ? `<div style="font-size:12px;font-weight:700;color:var(--brand);margin-bottom:8px;">${escapeHtml(headerLabel)}</div>` : ''}
        <div class="error-banner">
          <strong>模型服务暂未就绪：</strong> 请先点击右上角「⚙ 模型设置」确认本地离线服务已启动，或切换至云端在线模式并填入服务密钥。
        </div>
      </div>
    `;
  }

  if (res.status === 'rejected_contradiction') {
    return `
      <div class="assistant-block">
        ${headerLabel ? `<div style="font-size:12px;font-weight:700;color:var(--brand);margin-bottom:8px;">${escapeHtml(headerLabel)}</div>` : ''}
        <div class="error-banner">
          <strong>输入条件存在矛盾，无法直接核算：</strong>
          <div style="margin-top:6px;white-space:pre-wrap;">${escapeHtml(res.answer || '请检查空机重量、最大起飞重量或速度条件后重新输入。')}</div>
        </div>
      </div>
    `;
  }

  const proc = buildFriendlyProcess(res);
  const showSteps = Boolean(qaState.showStepsMap[turnKey]);
  const citationMap = buildCitationMap(res.evidence || [], res.tool_outputs || []);
  const toolCardsHtml = (res.tool_outputs || []).map(extractToolSummaryCard).join('');
  const proseHtml = renderSafeMarkdown(res.answer || '', citationMap);
  const evCount = (res.evidence || []).length;

  let clarifyHtml = '';
  if (res.status === 'needs_clarification') {
    const fields = resolveClarifyFields(res);
    clarifyHtml = `
      <div class="clarify-card">
        <div style="font-weight:700;font-size:13.5px;color:var(--warn);">请补充以下常用参数，以便继续为您精确计算：</div>
        <div class="clarify-grid">
          ${fields.map((f) => `
            <div class="field">
              <label>${escapeHtml(f.label)} <span class="hint">(${escapeHtml(f.hint)})</span></label>
              <input type="number" step="any" class="clarify-field-input" data-slot-key="${escapeHtml(f.key)}" placeholder="${escapeHtml(f.placeholder)}">
            </div>
          `).join('')}
        </div>
        <button type="button" class="btn-primary clarify-submit-btn">补充完成，继续计算</button>
      </div>
    `;
  }

  return `
    <div class="assistant-block" data-turn-block="${escapeHtml(turnKey)}">
      ${headerLabel ? `<div style="font-size:12px;font-weight:700;color:var(--brand);margin-bottom:8px;">${escapeHtml(headerLabel)}</div>` : ''}
      <button type="button" class="process-pill" data-toggle-turn="${escapeHtml(turnKey)}">
        <span>${escapeHtml(proc.summary)}</span>
        <span style="color:var(--brand);font-weight:600;">${showSteps ? '收起过程 ▴' : '查看分析过程 ▾'}</span>
      </button>
      ${showSteps ? `<div class="process-steps">${proc.steps.map((s) => `<div>${escapeHtml(s)}</div>`).join('')}</div>` : ''}
      ${toolCardsHtml}
      <div class="prose">${proseHtml}</div>
      ${clarifyHtml}
      <div class="answer-footer">
        <span>${evCount ? `共引用 ${evCount} 份参考资料，点击文中蓝色角标可查看原文` : '本次未引用外部参考资料'}</span>
        ${evCount ? `<button type="button" class="icon-btn btn-sm open-refs-btn" data-turn-refs="${escapeHtml(turnKey)}">查看参考依据 (${evCount})</button>` : ''}
      </div>
    </div>
  `;
}

function openRefDrawerForEvidence(evidenceList, focusId = null, { query = '', answer = '' } = {}) {
  const items = Array.isArray(evidenceList) ? evidenceList : [];
  const hasMandatory = items.some((e) => e.authority_tier === 'T1_mandatory_law_reg' || e.authority_tier === 'T2_airworthiness_sc_mandatory_gb');
  const hasRefOnly = items.some((e) => e.authority_tier === 'T5_ungranted_patent_competition_community');

  const conflictBanner = (hasMandatory && hasRefOnly) ? `
    <div class="conflict-tip">
      <strong>权威性提示：</strong>下列资料同时包含<strong>强制法规/国标</strong>与<strong>仅供参考（非强制）</strong>来源。遇到规则冲突时，必须以强制法规和国家标准为准。
    </div>
  ` : '';

  $('refDrawerSub').textContent = items.length ? `共 ${items.length} 份原文依据` : '暂无引用资料';
  $('refDrawerBody').innerHTML = conflictBanner + (items.map((ev, idx) => {
    const auth = AUTHORITY_MAP[ev.authority_tier] || { label: '参考资料', cls: 'auth-std' };
    const legalNote = LEGAL_STATUS_ZH[ev.legal_status] || '';
    const isHit = focusId && ev.id === focusId;
    const url = String(ev.source_url || '');
    const clickableUrl = /^https?:\/\//i.test(url) ? `<a class="ref-card-link" href="${escapeHtml(url)}" target="_blank" rel="noopener">查看原始发布网页 ↗</a>` : '';
    const snippetHtml = highlightRelevantSnippet(ev.text || '', {
      query,
      answer,
      matchedSubquery: ev.matched_subquery || '',
    });

    return `
      <div class="ref-card ${isHit ? 'highlight' : ''}" id="ref-item-${escapeHtml(ev.id)}">
        <div class="ref-card-head">
          <span class="auth-badge ${auth.cls}">${escapeHtml(auth.label)}</span>
          <span style="font-size:11.5px;color:var(--text-muted);">参考 ${idx + 1}</span>
        </div>
        <div class="ref-card-title">${escapeHtml(ev.title || '未命名资料')}</div>
        <div class="ref-card-meta">
          ${escapeHtml(ev.discipline_label || '')}
          ${ev.external_id ? ` · ${escapeHtml(ev.external_id)}` : ''}
          ${ev.section ? ` · ${escapeHtml(ev.section)}` : ''}
          ${ev.page ? ` · 第 ${escapeHtml(ev.page)} 页` : ''}
          ${legalNote ? ` · ${escapeHtml(legalNote)}` : ''}
        </div>
        <div class="ref-card-text">${snippetHtml}</div>
        ${clickableUrl}
      </div>
    `;
  }).join('') || '<div style="font-size:13px;color:var(--text-muted);">当前回答未关联参考资料。</div>');

  setRefDrawerOpen(true);
  if (focusId) {
    const target = document.getElementById('ref-item-' + focusId);
    if (target) target.scrollIntoView({ behavior: 'smooth', block: 'center' });
  }
}

function renderHistoryRail() {
  const el = $('historyList');
  if (!qaState.sessions.length) {
    el.innerHTML = '<div style="font-size:12px;color:var(--text-muted);padding:8px 6px;">暂无历史对话，可在右侧点击示例卡片直接体验。</div>';
    return;
  }
  el.innerHTML = qaState.sessions.map((s) => `
    <button type="button" class="history-item ${s.id === qaState.activeSessionId ? 'active' : ''}" data-sid="${escapeHtml(s.id)}">
      ${escapeHtml(s.title)}
    </button>
  `).join('');

  el.querySelectorAll('.history-item').forEach((btn) => {
    btn.addEventListener('click', () => {
      qaState.activeSessionId = btn.dataset.sid;
      setRefDrawerOpen(false);
      renderQaView();
    });
  });
}

function renderQaView() {
  renderHistoryRail();
  const sess = getActiveSession();
  const inner = $('chatInner');
  const openRefBtn = $('openRefBtn');

  if (!sess || (!sess.turns.length && !qaState.busy)) {
    openRefBtn.hidden = true;
    setRefDrawerOpen(false);
    inner.innerHTML = `
      <div class="welcome-box">
        <h1>低空飞行器设计助手</h1>
        <p class="welcome-sub">面向无人机与电动飞行器设计学习者，帮你查国家法规与标准、算悬停功率与航程、排查设计安全隐患。</p>
        <div class="starter-grid">
          ${STARTER_PROMPTS.map((st, idx) => `
            <button type="button" class="starter-card" data-starter-idx="${idx}">
              <span class="starter-tag">${escapeHtml(st.tag)}</span>
              <div class="starter-title">${escapeHtml(st.title)}</div>
              <div class="starter-desc">${escapeHtml(st.query.slice(0, 48))}…</div>
            </button>
          `).join('')}
        </div>
      </div>
    `;
    inner.querySelectorAll('.starter-card').forEach((card) => {
      card.addEventListener('click', () => {
        const st = STARTER_PROMPTS[Number(card.dataset.starterIdx)];
        if (st) submitQuestion(st.query);
      });
    });
    return;
  }

  let latestContext = { evidence: [], query: '', answer: '' };
  const turnsHtml = sess.turns.map((turn, idx) => {
    const userHtml = `<div class="user-msg-row"><div class="user-bubble">${escapeHtml(turn.query)}</div></div>`;
    if (turn.loading) {
      return userHtml + `
        <div class="assistant-block loading-block">
          <span class="spinner"></span>
          <span>正在查阅法规并核算参数，通常需要约 15～60 秒（已等待 <span id="waitSecSpan">${qaState.busySeconds}</span> 秒）…</span>
        </div>
      `;
    }
    if (turn.error) {
      return userHtml + `<div class="assistant-block"><div class="error-banner">${escapeHtml(turn.error)}</div></div>`;
    }
    if (turn.compareData) {
      const bRes = turn.compareData.basic_rag;
      const mRes = turn.compareData.multi_agent;
      const pickRes = mRes?.evidence?.length ? mRes : bRes;
      latestContext = {
        evidence: pickRes?.evidence || [],
        query: turn.query || '',
        answer: pickRes?.answer || '',
      };
      return userHtml + `
        <div class="compare-grid">
          <div class="compare-col">${renderSingleAnswerBlock(bRes, `t${idx}-b`, '快速检索模式')}</div>
          <div class="compare-col">${renderSingleAnswerBlock(mRes, `t${idx}-m`, '深度专家模式（分步查证 + 核算）')}</div>
        </div>
      `;
    }
    const res = turn.result;
    latestContext = {
      evidence: res?.evidence || [],
      query: turn.query || '',
      answer: res?.answer || '',
    };
    return userHtml + renderSingleAnswerBlock(res, `t${idx}`);
  }).join('');

  inner.innerHTML = turnsHtml;
  openRefBtn.hidden = latestContext.evidence.length === 0;
  openRefBtn.textContent = `参考依据 (${latestContext.evidence.length})`;

  // 绑定折叠分析过程
  inner.querySelectorAll('[data-toggle-turn]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const k = btn.dataset.toggleTurn;
      qaState.showStepsMap[k] = !qaState.showStepsMap[k];
      renderQaView();
    });
  });

  // 查找某个 turnKey 对应的结果与提问上下文
  const resolveContextByTurnKey = (turnKey) => {
    const m = /^t(\d+)(?:-(b|m))?$/.exec(turnKey);
    if (!m) return null;
    const t = sess.turns[Number(m[1])];
    if (!t) return null;
    if (m[2] === 'b') return { query: t.query || '', res: t.compareData?.basic_rag };
    if (m[2] === 'm') return { query: t.query || '', res: t.compareData?.multi_agent };
    return { query: t.query || '', res: t.result };
  };

  // 点击"查看参考依据"按钮
  inner.querySelectorAll('.open-refs-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      const ctx = resolveContextByTurnKey(btn.dataset.turnRefs);
      openRefDrawerForEvidence(ctx?.res?.evidence || [], null, {
        query: ctx?.query || '',
        answer: ctx?.res?.answer || '',
      });
    });
  });

  // 点击正文中任意内联角标
  inner.querySelectorAll('.cite-link').forEach((btn) => {
    btn.addEventListener('click', () => {
      const cid = btn.dataset.citeId;
      const blockEl = btn.closest('[data-turn-block]');
      const ctx = blockEl ? resolveContextByTurnKey(blockEl.dataset.turnBlock) : null;
      if (cid.includes(':')) {
        const card = document.getElementById('tool-card-' + cid);
        if (card) card.scrollIntoView({ behavior: 'smooth', block: 'center' });
        return;
      }
      openRefDrawerForEvidence(ctx?.res?.evidence || latestContext.evidence, cid, {
        query: ctx?.query || latestContext.query,
        answer: ctx?.res?.answer || latestContext.answer,
      });
    });
  });

  // 提交缺参补充表单
  inner.querySelectorAll('.clarify-submit-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      const card = btn.closest('.clarify-card');
      const extraSlots = {};
      const parts = [];
      card.querySelectorAll('.clarify-field-input').forEach((inp) => {
        const val = inp.value.trim();
        if (val !== '') {
          const num = Number(val);
          extraSlots[inp.dataset.slotKey] = Number.isNaN(num) ? val : num;
          const lbl = PARAM_LABEL_ZH[inp.dataset.slotKey] || inp.dataset.slotKey;
          parts.push(`${lbl}为 ${val}`);
        }
      });
      if (!parts.length) return;
      Object.assign(sess.design_slots, extraSlots);
      saveSessions();
      submitQuestion(`补充参数：${parts.join('，')}`);
    });
  });

  const scrollEl = $('chatScroll');
  scrollEl.scrollTop = scrollEl.scrollHeight;
}

async function submitQuestion(rawQuery) {
  const query = String(rawQuery || '').trim();
  if (!query || qaState.busy) return;

  let sess = getActiveSession();
  if (!sess) {
    sess = createEmptySession();
    qaState.sessions.unshift(sess);
    qaState.activeSessionId = sess.id;
  }
  if (sess.title === '新对话') {
    sess.title = query.slice(0, 20) + (query.length > 20 ? '…' : '');
  }

  const turn = { query, loading: true, result: null, compareData: null, error: null };
  sess.turns.push(turn);

  qaState.busy = true;
  qaState.busySeconds = 0;
  $('askBtn').disabled = true;
  $('busyHint').textContent = '正在处理中…';
  $('questionInput').value = '';
  renderQaView();

  qaState.busyTimer = setInterval(() => {
    qaState.busySeconds += 1;
    const span = document.getElementById('waitSecSpan');
    if (span) span.textContent = String(qaState.busySeconds);
  }, 1000);

  try {
    const provider = qaState.getProvider();
    if (qaState.mode === 'compare') {
      const data = await compareModes({
        query,
        provider,
        session_id: sess.id,
        design_slots: sess.design_slots,
      });
      turn.compareData = data;
      if (data.multi_agent?.design_slots) {
        sess.design_slots = { ...sess.design_slots, ...data.multi_agent.design_slots };
      }
    } else {
      const data = await askQuestion({
        query,
        mode: qaState.mode,
        provider,
        session_id: sess.id,
        design_slots: sess.design_slots,
      });
      turn.result = data;
      if (data.design_slots) {
        sess.design_slots = { ...sess.design_slots, ...data.design_slots };
      }
    }
  } catch (err) {
    turn.error = `请求失败：${err.message}`;
  } finally {
    clearInterval(qaState.busyTimer);
    turn.loading = false;
    qaState.busy = false;
    $('askBtn').disabled = false;
    $('busyHint').textContent = '';
    saveSessions();
    renderQaView();
  }
}

export function prefillQuestionAndFocus(text) {
  const input = $('questionInput');
  input.value = text;
  input.focus();
}

export function initQaView({ getProvider }) {
  qaState.getProvider = getProvider;
  qaState.sessions = loadSessions();

  $('toggleHistoryBtn').addEventListener('click', () => {
    qaState.historyCollapsed = !qaState.historyCollapsed;
    $('historyRail').classList.toggle('collapsed', qaState.historyCollapsed);
  });

  $('newChatBtn').addEventListener('click', () => {
    const sess = createEmptySession();
    qaState.sessions.unshift(sess);
    qaState.activeSessionId = sess.id;
    setRefDrawerOpen(false);
    saveSessions();
    renderQaView();
  });

  $('closeRefBtn').addEventListener('click', () => {
    setRefDrawerOpen(false);
  });

  $('openRefBtn').addEventListener('click', () => {
    const sess = getActiveSession();
    const lastTurn = sess?.turns[sess.turns.length - 1];
    const res = lastTurn?.compareData?.multi_agent || lastTurn?.compareData?.basic_rag || lastTurn?.result;
    openRefDrawerForEvidence(res?.evidence || [], null, {
      query: lastTurn?.query || '',
      answer: res?.answer || '',
    });
  });

  document.querySelectorAll('#modeSwitch button').forEach((btn) => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('#modeSwitch button').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      qaState.mode = btn.dataset.mode;
    });
  });

  $('askBtn').addEventListener('click', () => submitQuestion($('questionInput').value));
  $('questionInput').addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      submitQuestion($('questionInput').value);
    }
  });

  renderQaView();
}
