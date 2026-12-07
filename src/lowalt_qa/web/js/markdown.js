export function escapeHtml(str) {
  return String(str ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

/**
 * 将常见数学公式符号转为干净易读的 Unicode/HTML，确保离线无依赖也可清晰阅读。
 */
export function renderFriendlyMath(expr) {
  let s = escapeHtml(String(expr || '').trim());
  s = s.replace(/\\text\{([^{}]*)\}/g, '$1');
  s = s.replace(/\\mathrm\{([^{}]*)\}/g, '$1');
  s = s.replace(/\\mathbf\{([^{}]*)\}/g, '<strong>$1</strong>');

  const symbols = [
    [/\\rho\b/g, 'ρ'],
    [/\\Delta\b/g, 'Δ'],
    [/\\delta\b/g, 'δ'],
    [/\\eta\b/g, 'η'],
    [/\\sigma\b/g, 'σ'],
    [/\\tau\b/g, 'τ'],
    [/\\mu\b/g, 'μ'],
    [/\\pi\b/g, 'π'],
    [/\\gamma\b/g, 'γ'],
    [/\\kappa\b/g, 'κ'],
    [/\\varepsilon\b/g, 'ε'],
    [/\\cdot\b/g, '·'],
    [/\\times\b/g, '×'],
    [/\\le\b/g, '≤'],
    [/\\ge\b/g, '≥'],
    [/\\approx\b/g, '≈'],
    [/\\iff\b/g, '⇔'],
    [/\\implies\b/g, '⇒'],
    [/\\to\b/g, '→'],
    [/\\land\b/g, '且'],
    [/\\quad\b/g, '  '],
    [/\\qquad\b/g, '    '],
    [/\\[,;!]/g, ' '],
  ];
  for (const [pat, rep] of symbols) {
    s = s.replace(pat, rep);
  }
  s = s.replace(/\^\{([^{}]+)\}/g, '<sup>$1</sup>');
  s = s.replace(/_\{([^{}]+)\}/g, '<sub>$1</sub>');
  s = s.replace(/\^([0-9a-zA-Z]+)/g, '<sup>$1</sup>');
  for (let pass = 0; pass < 2; pass += 1) {
    s = s.replace(/\\sqrt\{([^{}]*)\}/g, '√($1)');
    s = s.replace(/\\frac\{([^{}]*)\}\{([^{}]*)\}/g, '($1) / ($2)');
  }
  return s;
}

const CITATION_REGEX = /\[((?:REG|STD|POL|CASE|COMP|TECH|PAT|PAPER|SC|AP|AC|NASA|ARXIV|HDBK)-[\u4e00-\u9fffA-Za-z0-9_.-]+-C\d{4}|CARD-[A-Z]{3}-\d{3,4}|KB\d{6}|[A-Za-z0-9_.-]+:[A-Z0-9_]+)\]/g;

function shortenSourceLabel(ev, index) {
  const ext = String(ev.external_id || '').trim();
  if (ext.includes('761')) return '761号令';
  if (/^(GB|CCAR|SC-21|AP-|AC-|MH\/T|HB)/i.test(ext)) {
    return ext.length <= 16 ? ext : ext.slice(0, 15) + '…';
  }
  if (ev.doc_type === 'design_handbook_card') return `公式卡 ${index}`;
  if (ev.doc_type === 'patent_document') return `专利资料 ${index}`;
  if (ev.doc_type === 'academic_paper') return `学术文献 ${index}`;
  return `参考资料 ${index}`;
}

export function buildCitationMap(evidenceList = [], toolOutputs = []) {
  const map = new Map();
  evidenceList.forEach((ev, idx) => {
    const label = shortenSourceLabel(ev, idx + 1);
    map.set(ev.id, { kind: 'evidence', label, evidence: ev, index: idx + 1 });
  });
  toolOutputs.forEach((t, idx) => {
    if (t && t.tool_handle) {
      map.set(t.tool_handle, { kind: 'tool', label: `计算核验 ${idx + 1}`, tool: t });
    }
  });
  return map;
}

function injectCitations(escapedHtml, citationMap) {
  return escapedHtml.replace(CITATION_REGEX, (full, rawId) => {
    const entry = citationMap.get(rawId);
    if (!entry) {
      if (rawId.includes(':')) {
        return `<button type="button" class="cite-link tool-tag" data-cite-id="${escapeHtml(rawId)}">[计算核验]</button>`;
      }
      return `<button type="button" class="cite-link" data-cite-id="${escapeHtml(rawId)}">[参考]</button>`;
    }
    if (entry.kind === 'tool') {
      return `<button type="button" class="cite-link tool-tag" data-cite-id="${escapeHtml(rawId)}">[${escapeHtml(entry.label)}]</button>`;
    }
    return `<button type="button" class="cite-link" data-cite-id="${escapeHtml(rawId)}">[${escapeHtml(entry.label)}]</button>`;
  });
}

function formatInline(rawText, citationMap) {
  const raw = String(rawText ?? '').replace(/\u0000/g, '');
  // 暂存行内代码，避免内部符号被误解析，且仅执行单次 HTML 转义
  const codeTokens = [];
  let s = raw.replace(/`([^`\n]+)`/g, (_, code) => {
    const idx = codeTokens.length;
    codeTokens.push(`<code>${escapeHtml(code)}</code>`);
    return `\u0000CODE${idx}\u0000`;
  });

  // 暂存行内公式 $...$，由 renderFriendlyMath 内部执行单次 escapeHtml，避免重复转义
  const mathTokens = [];
  s = s.replace(/\$([^$\n]+)\$/g, (_, expr) => {
    const idx = mathTokens.length;
    mathTokens.push(`<span class="formula-inline">${renderFriendlyMath(expr)}</span>`);
    return `\u0000MATH${idx}\u0000`;
  });

  s = escapeHtml(s);
  s = s.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
  s = s.replace(/\*([^*]+)\*/g, '<em>$1</em>');
  s = injectCitations(s, citationMap);

  s = s.replace(/\u0000MATH(\d+)\u0000/g, (_, i) => mathTokens[Number(i)]);
  s = s.replace(/\u0000CODE(\d+)\u0000/g, (_, i) => codeTokens[Number(i)]);
  return s;
}

function parseTable(lines, startIdx, citationMap) {
  const headerLine = lines[startIdx];
  const sepLine = lines[startIdx + 1] || '';
  if (!headerLine.includes('|') || !/^\s*\|?[\s:-]+\|/.test(sepLine)) {
    return null;
  }
  const splitCells = (row) =>
    row.trim().replace(/^\|/, '').replace(/\|$/, '').split('|').map((c) => c.trim());

  const headers = splitCells(headerLine);
  const rows = [];
  let idx = startIdx + 2;
  while (idx < lines.length && lines[idx].includes('|') && lines[idx].trim()) {
    rows.push(splitCells(lines[idx]));
    idx += 1;
  }
  const thead = `<thead><tr>${headers.map((h) => `<th>${formatInline(h, citationMap)}</th>`).join('')}</tr></thead>`;
  const tbody = `<tbody>${rows.map((r) => `<tr>${r.map((c) => `<td>${formatInline(c, citationMap)}</td>`).join('')}</tr>`).join('')}</tbody>`;
  return {
    html: `<div class="md-table-wrap"><table class="md-table">${thead}${tbody}</table></div>`,
    nextIdx: idx,
  };
}

export function renderSafeMarkdown(rawText, citationMap = new Map()) {
  const text = String(rawText || '').replace(/\r\n/g, '\n');
  if (!text.trim()) return '<p>（暂无回答内容）</p>';

  // 1. 提取块级代码块与块级公式 $$...$$
  const blockTokens = [];
  let prepped = text.replace(/```[^\n]*\n([\s\S]*?)```/g, (_, code) => {
    const idx = blockTokens.length;
    blockTokens.push(`<pre><code>${escapeHtml(code.trimEnd())}</code></pre>`);
    return `\n\u0000BLK${idx}\u0000\n`;
  });
  prepped = prepped.replace(/\$\$([\s\S]*?)\$\$/g, (_, expr) => {
    const idx = blockTokens.length;
    blockTokens.push(`<div class="formula-block">${renderFriendlyMath(expr)}</div>`);
    return `\n\u0000BLK${idx}\u0000\n`;
  });

  const lines = prepped.split('\n');
  const out = [];
  let i = 0;

  while (i < lines.length) {
    const line = lines[i];
    const trimmed = line.trim();

    if (!trimmed) {
      i += 1;
      continue;
    }

    const blkMatch = /^\u0000BLK(\d+)\u0000$/.exec(trimmed);
    if (blkMatch) {
      out.push(blockTokens[Number(blkMatch[1])]);
      i += 1;
      continue;
    }

    const headMatch = /^(#{1,4})\s+(.+)$/.exec(trimmed);
    if (headMatch) {
      const level = Math.min(4, Math.max(2, headMatch[1].length));
      out.push(`<h${level}>${formatInline(headMatch[2], citationMap)}</h${level}>`);
      i += 1;
      continue;
    }

    const tbl = parseTable(lines, i, citationMap);
    if (tbl) {
      out.push(tbl.html);
      i = tbl.nextIdx;
      continue;
    }

    if (/^[-*•]\s+/.test(trimmed)) {
      const items = [];
      while (i < lines.length && /^[-*•]\s+/.test(lines[i].trim())) {
        items.push(`<li>${formatInline(lines[i].trim().replace(/^[-*•]\s+/, ''), citationMap)}</li>`);
        i += 1;
      }
      out.push(`<ul>${items.join('')}</ul>`);
      continue;
    }

    if (/^\d+[.)]\s+/.test(trimmed)) {
      const items = [];
      while (i < lines.length && /^\d+[.)]\s+/.test(lines[i].trim())) {
        items.push(`<li>${formatInline(lines[i].trim().replace(/^\d+[.)]\s+/, ''), citationMap)}</li>`);
        i += 1;
      }
      out.push(`<ol>${items.join('')}</ol>`);
      continue;
    }

    const paraLines = [];
    while (
      i < lines.length &&
      lines[i].trim() &&
      !/^(#{1,4}\s+|[-*•]\s+|\d+[.)]\s+|\u0000BLK\d+\u0000$)/.test(lines[i].trim())
    ) {
      if (lines[i].includes('|') && /^\s*\|?[\s:-]+\|/.test(lines[i + 1] || '')) break;
      paraLines.push(lines[i].trim());
      i += 1;
    }
    out.push(`<p>${formatInline(paraLines.join(' '), citationMap)}</p>`);
  }

  return out.join('\n');
}
