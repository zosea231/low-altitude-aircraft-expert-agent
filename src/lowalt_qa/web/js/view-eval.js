import { fetchEvaluation } from './api.js';
import { escapeHtml } from './markdown.js';

const TIER_LABEL_ZH = {
  'L1_单跳精确查询': '基础条文与参数查询',
  'L2_多约束选型对比': '多条件设计选型对比',
  'L3_跨源多跳综合论证': '跨资料综合论证',
  'L4_盲区抗幻觉拒答': '超纲与虚构标准拒答',
};

function fmtPct(v) {
  if (v === null || v === undefined) return '—';
  return (Number(v) * 100).toFixed(1) + '%';
}

function fmtSec(ms) {
  if (ms === null || ms === undefined) return '—';
  return (Number(ms) / 1000).toFixed(1) + ' 秒';
}

export async function loadEvalView() {
  const root = document.getElementById('evalRoot');
  root.innerHTML = '<div class="card">正在加载对比评测结果…</div>';

  try {
    const data = await fetchEvaluation();
    const basic = (data.modes || {}).basic_rag;
    const multi = (data.modes || {}).multi_agent;

    if (!basic || !multi) {
      root.innerHTML = `
        <div class="card">
          <h2 style="margin:0 0 8px;font-size:18px;">效果评测对比</h2>
          <p style="margin:0;color:var(--text-sub);font-size:13.5px;">
            当前尚未生成完整的双模式对比结果（题库共配置 ${data.question_count || 0} 道测试题）。完成自动化测试后刷新此页即可查看对比数据。
          </p>
        </div>
      `;
      return;
    }

    const bq = basic.quality || basic.answer_and_citations || {};
    const mq = multi.quality || multi.answer_and_citations || {};
    const bc = basic.cost || {};
    const mc = multi.cost || {};

    const tierKeys = Object.keys(multi.tiers || {}).sort();
    const rowsHtml = tierKeys.map((tierKey) => {
      const bt = (basic.tiers && basic.tiers[tierKey]) || {};
      const mt = (multi.tiers && multi.tiers[tierKey]) || {};
      const btq = bt.quality || {};
      const mtq = mt.quality || {};
      const btc = bt.cost || {};
      const mtc = mt.cost || {};
      return `
        <tr>
          <td><strong>${escapeHtml(TIER_LABEL_ZH[tierKey] || tierKey)}</strong></td>
          <td>${fmtPct(btq.answer_accuracy)}</td>
          <td style="color:var(--brand);font-weight:700;">${fmtPct(mtq.answer_accuracy)}</td>
          <td>${fmtPct(btq.citation_faithfulness)}</td>
          <td style="color:var(--ok);font-weight:700;">${fmtPct(mtq.citation_faithfulness)}</td>
          <td>${fmtSec(btc.mean_latency_ms)}</td>
          <td>${fmtSec(mtc.mean_latency_ms)}</td>
        </tr>
      `;
    }).join('');

    root.innerHTML = `
      <div class="card" style="margin-bottom:18px;">
        <h2 style="margin:0 0 6px;font-size:18px;">双模式效果对比评测（${data.question_count || 0} 道低空飞行器设计测试题）</h2>
        <p style="margin:0;color:var(--text-sub);font-size:13.5px;">
          使用同一份低空飞行器资料库，对比<strong>「快速检索模式」</strong>与<strong>「深度专家模式」</strong>的真实准确率与用时权衡。
        </p>
      </div>

      <div class="kpi-grid">
        <div class="kpi-card">
          <div class="kpi-title">回答要点准确度</div>
          <div class="kpi-val" style="color:var(--brand);">${fmtPct(bq.answer_accuracy)} → ${fmtPct(mq.answer_accuracy)}</div>
          <div class="kpi-sub">深度专家模式对照快速检索模式</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-title">引用原文准确度</div>
          <div class="kpi-val" style="color:var(--ok);">${fmtPct(bq.citation_faithfulness)} → ${fmtPct(mq.citation_faithfulness)}</div>
          <div class="kpi-sub">核查每句结论是否忠实于参考资料</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-title">超纲问题诚实拒答率</div>
          <div class="kpi-val">${fmtPct(bq.abstention_accuracy)} → ${fmtPct(mq.abstention_accuracy)}</div>
          <div class="kpi-sub">遇到未收录或虚构标准时拒绝瞎编</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-title">平均回答用时（速度权衡）</div>
          <div class="kpi-val">${fmtSec(bc.mean_latency_ms)} vs ${fmtSec(mc.mean_latency_ms)}</div>
          <div class="kpi-sub">简单条文用快速检索，复杂设计选深度专家</div>
        </div>
      </div>

      <div class="eval-table-wrap">
        <table class="simple-table">
          <thead>
            <tr>
              <th>测试题型与难度</th>
              <th>快速检索准确度</th>
              <th>深度专家准确度</th>
              <th>快速检索引用准确度</th>
              <th>深度专家引用准确度</th>
              <th>快速检索用时</th>
              <th>深度专家用时</th>
            </tr>
          </thead>
          <tbody>${rowsHtml}</tbody>
        </table>
      </div>

      <div class="card" style="margin-top:16px;background:var(--bg-soft);">
        <strong style="font-size:13.5px;">使用建议：</strong>
        <span style="font-size:13px;color:var(--text-sub);">
          如果只查询单条明确的法规条文，快速检索模式速度更快；面对需要结合多份法规、工程公式计算与专利辨析的复杂设计问题，深度专家模式在准确率与引用可靠性上具有明显优势。
        </span>
      </div>
    `;
  } catch (err) {
    root.innerHTML = `<div class="card"><div class="error-banner">加载评测数据失败：${escapeHtml(err.message)}</div></div>`;
  }
}
