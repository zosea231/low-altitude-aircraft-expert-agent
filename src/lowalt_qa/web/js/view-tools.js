import { runEngineeringTool } from './api.js';
import { escapeHtml } from './markdown.js';

const TOOL_DEFS = [
  {
    id: 'check_uas_regulatory_classification',
    name: '无人机法规分类与办证查询',
    desc: '输入重量与高度，一键查分级、执照与适航证',
    subtitle: '依据《无人驾驶航空器飞行管理暂行条例》与民航安全规则，输入常见参数即可判别类型。',
    coreFields: [
      { key: 'empty_weight_kg', label: '空机重量（kg）', hint: '不含电池和载荷', type: 'number', step: '0.5', val: 4.5 },
      { key: 'mtow_kg', label: '最大起飞重量（kg）', hint: '含电池与货物', type: 'number', step: '0.5', val: 12 },
      { key: 'max_agl_m', label: '计划飞行高度（米）', hint: '常规低空 120m 以内', type: 'number', step: '10', val: 120 },
      {
        key: 'operation_mode',
        label: '主要飞行用途',
        hint: '决定运行分类',
        type: 'select',
        val: 'vlos_industrial',
        options: [
          { v: 'vlos_recreational', t: '个人航拍与娱乐（视距内）' },
          { v: 'vlos_industrial', t: '行业巡检与测绘（视距内）' },
          { v: 'bvlos_cargo_or_inspection', t: '超视距货运或长距离巡检' },
          { v: 'agricultural_plant_protection', t: '农林植保作业' },
          { v: 'urban_passenger_carrying', t: '城市载人飞行' },
        ],
      },
    ],
    advFields: [
      { key: 'max_speed_kmh', label: '最大平飞速度（km/h）', type: 'number', step: '5', val: 70 },
      {
        key: 'is_passenger_carrying',
        label: '是否载人飞行',
        type: 'select',
        val: 'false',
        options: [{ v: 'false', t: '否（无人驾驶）' }, { v: 'true', t: '是（载人）' }],
      },
      {
        key: 'is_novel_configuration',
        label: '是否为复合翼/倾转等新构型',
        type: 'select',
        val: 'false',
        options: [{ v: 'false', t: '否（常规构型）' }, { v: 'true', t: '是（新颖构型）' }],
      },
    ],
  },
  {
    id: 'calc_isa_and_rotor_aerodynamics',
    name: '悬停功率与飞行估算',
    desc: '估算多旋翼/电动飞行器悬停需多大功率',
    subtitle: '只需填写 4 个常见基本参数即可快速估算悬停耗电功率与桨尖速度。',
    coreFields: [
      { key: 'mtow_kg', label: '最大起飞重量（kg）', hint: '消费机 1~4，工业机 15~150', type: 'number', step: '1', val: 25 },
      { key: 'num_rotors', label: '旋翼数量（个）', hint: '常见 4 / 6 / 8 个', type: 'number', step: '1', val: 4 },
      { key: 'rotor_radius_m', label: '单只桨叶半径（米）', hint: '总直径的一半', type: 'number', step: '0.05', val: 0.45 },
      { key: 'altitude_m', label: '飞行海拔（米）', hint: '海平面填 0', type: 'number', step: '100', val: 0 },
    ],
    advFields: [
      { key: 'rpm_hover', label: '悬停工作转速（转/分）', type: 'number', step: '100', val: 2200 },
      { key: 'delta_isa_c', label: '环境气温偏置（°C）', type: 'number', step: '1', val: 0 },
      { key: 'figure_of_merit', label: '旋翼悬停效率（常规 0.68~0.76）', type: 'number', step: '0.02', val: 0.72 },
      { key: 'motor_eta', label: '电机效率（常规 0.85~0.92）', type: 'number', step: '0.02', val: 0.88 },
      { key: 'esc_eta', label: '电调效率（常规 0.93~0.97）', type: 'number', step: '0.01', val: 0.95 },
    ],
  },
  {
    id: 'calc_evtol_mission_sizing',
    name: '航程与电池重量估算',
    desc: '核算电池装不装得下、大概能飞多少公里',
    subtitle: '帮您快速检查想飞的距离和载重，机身内部能不能装得下这么多电池。',
    coreFields: [
      { key: 'mtow_kg', label: '最大起飞重量（kg）', hint: '整机起飞总重', type: 'number', step: '1', val: 120 },
      { key: 'payload_kg', label: '搭载货物/设备重量（kg）', hint: '有效载荷', type: 'number', step: '1', val: 20 },
      { key: 'range_km', label: '目标飞行航程（公里）', hint: '设计巡航距离', type: 'number', step: '5', val: 45 },
      { key: 'cruise_speed_kmh', label: '常规巡航速度（公里/小时）', hint: '常见 60~140', type: 'number', step: '5', val: 95 },
    ],
    advFields: [
      { key: 'hover_power_kw', label: '悬停耗电功率（kW）', type: 'number', step: '0.5', val: 14.5 },
      { key: 'cruise_power_kw', label: '巡航耗电功率（kW）', type: 'number', step: '0.5', val: 4.8 },
      { key: 'headwind_speed_kmh', label: '航线逆风风速（公里/小时）', type: 'number', step: '5', val: 15 },
      { key: 'reserve_min', label: '安全备降时间（分钟）', type: 'number', step: '5', val: 20 },
      { key: 'cell_specific_energy_wh_kg', label: '电芯能量密度（Wh/kg）', type: 'number', step: '10', val: 280 },
    ],
  },
  {
    id: 'calc_composite_beam_margin',
    name: '机臂/机翼结构强度校核',
    desc: '检查碳纤维管或梁承重时是否安全',
    subtitle: '输入碳纤维圆管尺寸与受力，立即校核是否会发生弯曲断裂或变形过大。',
    coreFields: [
      { key: 'half_span_or_arm_length_m', label: '悬臂长度（米）', hint: '机臂或半翼展长度', type: 'number', step: '0.1', val: 0.8 },
      { key: 'reference_force_n', label: '单臂最大拉力或升力（牛顿 N）', hint: '10 N 约等于 1 kg 拉力', type: 'number', step: '10', val: 120 },
      { key: 'outer_diameter_mm', label: '碳管外径（毫米 mm）', hint: '例如 32 毫米', type: 'number', step: '1', val: 32 },
      { key: 'wall_thickness_mm', label: '碳管壁厚（毫米 mm）', hint: '例如 2.0 毫米', type: 'number', step: '0.2', val: 2.0 },
    ],
    advFields: [
      {
        key: 'load_mode',
        label: '受力形式',
        type: 'select',
        val: 'cantilever_tip_point',
        options: [
          { v: 'cantilever_tip_point', t: '多旋翼机臂末端集中拉力' },
          { v: 'elliptic_half_wing', t: '固定翼半翼展分布升力' },
        ],
      },
      { key: 'limit_load_factor', label: '设计最大过载倍数（常规 3.8）', type: 'number', step: '0.2', val: 3.8 },
      { key: 'safety_factor', label: '适航安全系数（常规 1.5，底线 1.33）', type: 'number', step: '0.05', val: 1.5 },
      { key: 'ultimate_strength_mpa', label: '碳纤维极限抗弯强度（MPa）', type: 'number', step: '50', val: 900 },
    ],
  },
];

const toolUiState = {
  activeToolId: 'check_uas_regulatory_classification',
  values: {},
  lastResult: null,
  lastError: '',
  busy: false,
  onAskWithParams: null,
};

const $ = (id) => document.getElementById(id);

function initDefaultValues() {
  for (const def of TOOL_DEFS) {
    const map = {};
    for (const f of [...def.coreFields, ...def.advFields]) {
      map[f.key] = f.val;
    }
    toolUiState.values[def.id] = map;
  }
}

function buildBackendArgs(toolId) {
  const raw = { ...(toolUiState.values[toolId] || {}) };
  if (toolId === 'check_uas_regulatory_classification') {
    raw.is_passenger_carrying = raw.is_passenger_carrying === 'true' || raw.is_passenger_carrying === true;
    raw.is_novel_configuration = raw.is_novel_configuration === 'true' || raw.is_novel_configuration === true;
  }
  if (toolId === 'calc_composite_beam_margin') {
    raw.section_type = 'circular_tube';
    raw.outer_diameter_m = Number(raw.outer_diameter_mm || 32) / 1000.0;
    raw.wall_thickness_m = Number(raw.wall_thickness_mm || 2) / 1000.0;
    delete raw.outer_diameter_mm;
    delete raw.wall_thickness_mm;
  }
  return raw;
}

function buildNaturalAskPrompt(toolId) {
  const v = toolUiState.values[toolId] || {};
  if (toolId === 'check_uas_regulatory_classification') {
    return `我的无人机空机重 ${v.empty_weight_kg} kg，最大起飞重量 ${v.mtow_kg} kg，计划飞行高度 ${v.max_agl_m} 米，请问在办理实名登记、空域申请和适航取证上有哪些具体流程和注意事项？`;
  }
  if (toolId === 'calc_isa_and_rotor_aerodynamics') {
    return `我有一架最大起飞重量 ${v.mtow_kg} kg 的 ${v.num_rotors} 旋翼无人机（单桨半径 ${v.rotor_radius_m} 米），在海拔 ${v.altitude_m} 米飞行，电调、电池和螺旋桨选型上有哪些设计注意事项？`;
  }
  if (toolId === 'calc_evtol_mission_sizing') {
    return `我的飞行器最大起飞重量 ${v.mtow_kg} kg、载重 ${v.payload_kg} kg，计划飞 ${v.range_km} 公里（巡航速度 ${v.cruise_speed_kmh} 公里/小时），如何优化续航里程和电池重量配比？`;
  }
  return `我设计的碳纤维机臂长 ${v.half_span_or_arm_length_m} 米、圆管外径 ${v.outer_diameter_mm} 毫米、壁厚 ${v.wall_thickness_mm} 毫米、承受 ${v.reference_force_n} N 拉力，在湿热环境和抗冲击设计上还需要注意什么？`;
}

function renderResultArea(def, out) {
  if (toolUiState.lastError) {
    return `<div class="error-banner">${escapeHtml(toolUiState.lastError)}</div>`;
  }
  if (!out) {
    return '<div style="font-size:13px;color:var(--text-muted);margin-top:8px;">调整上方参数后，点击「立即核算」即可查看结果。</div>';
  }

  let kpis = [];
  if (def.id === 'check_uas_regulatory_classification') {
    kpis = [
      { title: '国家法规分级', val: out.weight_category_zh || '—', sub: out.airspace_type || '' },
      { title: '适航许可要求', val: out.requires_airworthiness_cert ? '必须办理适航证' : '免办适航证', sub: '均须符合强制国家安全标准' },
      { title: '飞手资质要求', val: out.requires_caac_pilot_license ? '需要考取执照' : '免执照或按规定培训', sub: out.ccar92_operation_category || '' },
    ];
  } else if (def.id === 'calc_isa_and_rotor_aerodynamics') {
    kpis = [
      { title: '悬停总输入电功率', val: `${Number(out.hover_electric_power_kw || 0).toFixed(2)} kW`, sub: `气动轴功率 ${Number(out.hover_shaft_power_kw || 0).toFixed(2)} kW` },
      { title: '空气密度', val: `${Number(out.air_density_kg_m3 || 0).toFixed(3)} kg/m³`, sub: `环境温度 ${Number(out.ambient_temp_c || 0).toFixed(1)} °C` },
      { title: '桨尖线速度', val: `${Number(out.tip_speed_mps || 0).toFixed(1)} m/s`, sub: `盘载荷 ${Number(out.disk_loading_n_m2 || 0).toFixed(1)} N/m²` },
    ];
  } else if (def.id === 'calc_evtol_mission_sizing') {
    const ok = Boolean(out.mass_budget_closed);
    kpis = [
      { title: '可行性结论', val: ok ? '重量合理可行' : '电池超重，飞不到', sub: `重量裕度 ${Number(out.mass_closure_margin_kg || 0).toFixed(2)} kg` },
      { title: '需要电池重量', val: `${Number(out.required_battery_mass_kg || 0).toFixed(2)} kg`, sub: `可用配额 ${Number(out.available_battery_mass_kg || 0).toFixed(2)} kg` },
      { title: '预计巡航用时', val: `${Number(out.cruise_time_min || 0).toFixed(1)} 分钟`, sub: `总耗能 ${Number(out.total_mission_energy_kwh || 0).toFixed(2)} kWh` },
    ];
  } else {
    const ok = Boolean(out.passed_strength_and_stiffness);
    kpis = [
      { title: '强度与刚度结论', val: ok ? '结构安全通过' : '裕度不足，建议加粗加厚', sub: `单梁估算重 ${Number(out.beam_mass_est_kg || 0).toFixed(3)} kg` },
      { title: '极限弯曲应力', val: `${Number(out.ultimate_bending_stress_mpa || 0).toFixed(1)} MPa`, sub: `安全上限 ${Number(out.allowable_stress_mpa || 0).toFixed(1)} MPa` },
      { title: '尖端弹性变形', val: `${Number(out.limit_tip_deflection_mm || 0).toFixed(1)} mm`, sub: `挠跨比 ${Number(out.limit_deflection_to_span_ratio || 0).toFixed(4)}` },
    ];
  }

  const warnHtml = (out.warnings && out.warnings.length)
    ? `<div class="calc-note">${escapeHtml(out.warnings.join('；'))}</div>`
    : (out.contradiction_error ? `<div class="error-banner">${escapeHtml(out.contradiction_error)}</div>` : '');

  return `
    <div class="kpi-grid">
      ${kpis.map((k) => `
        <div class="kpi-card">
          <div class="kpi-title">${escapeHtml(k.title)}</div>
          <div class="kpi-val">${escapeHtml(k.val)}</div>
          <div class="kpi-sub">${escapeHtml(k.sub)}</div>
        </div>
      `).join('')}
    </div>
    ${warnHtml}
  `;
}

function renderField(toolId, f, val) {
  if (f.type === 'select') {
    return `
      <div class="field">
        <label>${escapeHtml(f.label)} ${f.hint ? `<span class="hint">(${escapeHtml(f.hint)})</span>` : ''}</label>
        <select data-tool-field="${escapeHtml(f.key)}">
          ${f.options.map((o) => `<option value="${escapeHtml(o.v)}" ${String(val) === String(o.v) ? 'selected' : ''}>${escapeHtml(o.t)}</option>`).join('')}
        </select>
      </div>
    `;
  }
  return `
    <div class="field">
      <label>${escapeHtml(f.label)} ${f.hint ? `<span class="hint">(${escapeHtml(f.hint)})</span>` : ''}</label>
      <input type="number" step="${escapeHtml(f.step || 'any')}" data-tool-field="${escapeHtml(f.key)}" value="${escapeHtml(val)}">
    </div>
  `;
}

async function executeActiveTool() {
  const toolId = toolUiState.activeToolId;
  toolUiState.busy = true;
  toolUiState.lastError = '';
  renderCalcPanel();
  try {
    toolUiState.lastResult = await runEngineeringTool(toolId, buildBackendArgs(toolId));
  } catch (err) {
    toolUiState.lastError = `计算出错：${err.message}`;
    toolUiState.lastResult = null;
  } finally {
    toolUiState.busy = false;
    renderCalcPanel();
  }
}

function renderCalcPanel() {
  $('toolNav').innerHTML = TOOL_DEFS.map((t) => `
    <button type="button" class="tool-btn ${t.id === toolUiState.activeToolId ? 'active' : ''}" data-tid="${escapeHtml(t.id)}">
      <div class="tool-btn-title">${escapeHtml(t.name)}</div>
      <div class="tool-btn-desc">${escapeHtml(t.desc)}</div>
    </button>
  `).join('');

  $('toolNav').querySelectorAll('.tool-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      toolUiState.activeToolId = btn.dataset.tid;
      toolUiState.lastResult = null;
      toolUiState.lastError = '';
      renderCalcPanel();
      executeActiveTool();
    });
  });

  const def = TOOL_DEFS.find((t) => t.id === toolUiState.activeToolId);
  const vals = toolUiState.values[def.id];

  $('calcPanel').innerHTML = `
    <h2 style="margin:0 0 6px;font-size:18px;">${escapeHtml(def.name)}</h2>
    <p style="margin:0 0 14px;color:var(--text-sub);font-size:13px;">${escapeHtml(def.subtitle)}</p>
    <div class="form-grid">
      ${def.coreFields.map((f) => renderField(def.id, f, vals[f.key])).join('')}
    </div>
    <details style="margin-bottom:14px;">
      <summary style="cursor:pointer;font-size:12.5px;font-weight:600;color:var(--brand);">展开更多专业参数（不修改将使用常规默认值）</summary>
      <div class="form-grid" style="margin-top:10px;">
        ${def.advFields.map((f) => renderField(def.id, f, vals[f.key])).join('')}
      </div>
    </details>
    ${renderResultArea(def, toolUiState.lastResult)}
    <div class="calc-actions">
      <button type="button" class="btn-primary" id="runCalcBtn" ${toolUiState.busy ? 'disabled' : ''}>${toolUiState.busy ? '正在计算…' : '立即核算'}</button>
      <button type="button" class="icon-btn" id="askWithParamsBtn">带这组参数去问助手 →</button>
    </div>
  `;

  $('calcPanel').querySelectorAll('[data-tool-field]').forEach((el) => {
    el.addEventListener('change', () => {
      const k = el.dataset.toolField;
      vals[k] = el.tagName === 'SELECT' ? el.value : (parseFloat(el.value) || 0);
    });
  });

  $('runCalcBtn').addEventListener('click', executeActiveTool);
  $('askWithParamsBtn').addEventListener('click', () => {
    if (toolUiState.onAskWithParams) {
      toolUiState.onAskWithParams(buildNaturalAskPrompt(def.id));
    }
  });
}

export function initToolsView({ onAskWithParams }) {
  toolUiState.onAskWithParams = onAskWithParams;
  initDefaultValues();
  renderCalcPanel();
}
