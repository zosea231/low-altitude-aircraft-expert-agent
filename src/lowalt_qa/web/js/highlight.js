import { escapeHtml } from './markdown.js';

// 高频虚词、疑问词与通用动词（不作为区分度信号）
const ZH_STOPWORDS = new Set([
  '的', '了', '吗', '呢', '吧', '啊', '呀', '着', '过', '地', '得', '和', '与', '及', '或',
  '并', '而', '但', '是', '在', '有', '为', '对', '按', '从', '到', '于', '以', '把', '被',
  '将', '由', '向', '给', '用', '使', '让', '令', '可', '能', '应', '须', '需', '要', '会',
  '不', '没', '无', '非', '未', '很', '最', '更', '较', '太', '都', '也', '就', '才', '只',
  '仅', '再', '又', '还', '已', '曾', '正', '如', '若', '当', '时', '中', '内', '上', '下',
  '什么', '多少', '怎么', '怎样', '如何', '哪些', '哪个', '哪类', '哪种', '是否', '能否',
  '可以', '不能', '不可', '不得', '能够', '应该', '应当', '必须', '需要', '请问', '帮我',
  '请帮', '一下', '如果', '以及', '或者', '关于', '有关', '针对', '根据', '按照', '依据',
  '规定', '要求', '标准', '规范', '条文', '条款', '内容', '说明', '介绍', '具体', '详细',
  '主要', '一般', '通常', '常见', '相关', '问题', '情况', '条件', '方法', '措施', '方案',
  '设计', '分析', '计算', '核算', '评估', '校核', '进行', '实现', '满足', '符合', '具有',
  '具备', '属于', '包括', '包含', '下列', '以下', '以上', '其中', '其它', '其他', '同时',
  '此外', '并且', '但是', '因此', '所以', '为了', '通过', '采用', '使用', '确保', '保证',
  '保持', '控制', '达到', '大于', '小于', '等于', '高于', '低于', '超过', '小于等于',
  '大于等于', '不小于', '不大于', '不超过', '不低于', '应当', '必须', '需要', '无需',
  '正在', '已经', '多大', '多高', '多长', '多重', '多远', '多久', '几个', '几种', '哪些',
  '请问', '给出', '列出', '解释', '回答', '判断', '确定', '明确', '执行', '开展', '作业',
]);

// 领域高频背景词（先于分词剥离并大幅降权，防止生成“人机”等残留碎片或整段涂黄）
const ZH_DOMAIN_GENERIC = new Set([
  '民用无人驾驶航空器系统', '民用无人驾驶航空器', '无人驾驶航空器系统', '无人驾驶航空器',
  '无人驾驶', '无人机系统', '无人机', '飞行器', '航空器',
  '低空飞行', '低空', '飞行', '系统', '阶段', '过程', '范围', '能力', '性能',
  '状态', '模式', '安全', '民用', '运行', '操作', '管理', '技术', '结构', '参数',
]);

const ZH_DOMAIN_GENERIC_RE = /(?:民用无人驾驶航空器系统|民用无人驾驶航空器|无人驾驶航空器系统|无人驾驶航空器|无人机系统|无人机|无人驾驶|飞行器|航空器|低空飞行|低空)/g;

const EN_STOPWORDS = new Set([
  'the', 'and', 'for', 'with', 'from', 'that', 'this', 'are', 'was', 'were', 'been',
  'can', 'could', 'should', 'shall', 'must', 'may', 'might', 'will', 'would', 'not',
  'have', 'has', 'had', 'into', 'onto', 'over', 'under', 'than', 'then', 'when', 'where',
  'what', 'which', 'who', 'how', 'why', 'all', 'any', 'each', 'some', 'such', 'only',
  'also', 'very', 'more', 'most', 'less', 'about', 'between', 'during', 'through',
  'uav', 'uas', 'drone', 'aircraft', 'system', 'flight', 'stage', 'phase', 'requirement',
]);

// 用于按纯虚词/疑问词切分中文查询片段（保留应急/适航许可/着陆/上限/过载等专业词中的单字不被误切）
const ZH_SPLIT_RE = /(?:什么时候|什么样|多少钱|有没有|为什么|怎么样|怎么办|什么|多少|怎么|怎样|如何|哪些|哪个|哪类|哪种|是否|能否|可以|不能|不可|不得|能够|应该|应当|必须|需要|请问|请帮|帮我|一下|如果|以及|或者|关于|有关|针对|根据|按照|依据|多大|多高|多长|多重|多远|多久|[的了吗呢吧啊呀和与及或并而但是有为对按从到于把被将由向给让令很更较太也都就才只仅再又还已曾])/g;

// 物理量单位归一化表
const UNIT_ALIAS_MAP = {
  'm/s': 'm/s', 'm·s-1': 'm/s', 'm·s⁻¹': 'm/s', '米/秒': 'm/s', '米每秒': 'm/s',
  'km/h': 'km/h', '公里/小时': 'km/h', '千米/小时': 'km/h',
  'm/min': 'm/min', 'ft/s': 'ft/s', 'ft/sec': 'ft/s', 'kt': 'kt', 'kn': 'kt', 'knots': 'kt',
  'kg': 'kg', '千克': 'kg', '公斤': 'kg',
  'g': 'g', '克': 'g',
  't': 't', '吨': 't',
  'lb': 'lb', 'lbs': 'lb',
  'kw': 'kw', '千瓦': 'kw',
  'w': 'w', '瓦': 'w',
  'mw': 'mw',
  'kwh': 'kwh', 'wh': 'wh', 'ah': 'ah', 'mah': 'mah',
  'v': 'v', '伏': 'v', 'kv': 'kv',
  'a': 'a', '安': 'a', 'ma': 'ma',
  'n': 'n', 'kn_force': 'kn', '牛': 'n',
  'mpa': 'mpa', 'gpa': 'gpa', 'kpa': 'kpa', 'pa': 'pa',
  'km': 'km', '公里': 'km', '千米': 'km',
  'm': 'm', '米': 'm',
  'cm': 'cm', '厘米': 'cm',
  'mm': 'mm', '毫米': 'mm',
  'ft': 'ft', 'nm': 'nm',
  '°c': '°c', '℃': '°c', '摄氏度': '°c',
  '°': '°', '度': '°',
  '%': '%',
  'rpm': 'rpm', 'r/min': 'rpm', '转/分': 'rpm',
  'hz': 'hz', 'khz': 'khz', 'mhz': 'mhz', 'ghz': 'ghz',
  'min': 'min', '分钟': 'min',
  'h': 'h', 'hr': 'h', '小时': 'h',
  's': 's', 'sec': 's', '秒': 's',
  '级': '级',
};

const QUANTITY_RE = /(?:±\s*)?(\d+(?:\.\d+)?)(?:\s*[~～\-—]\s*(\d+(?:\.\d+)?))?\s*(m\/s|m·s-1|m·s⁻¹|米\/秒|米每秒|km\/h|公里\/小时|千米\/小时|m\/min|ft\/sec|ft\/s|knots|kt|kn|kg|千克|公斤|kwh|wh|mah|ah|kw|千瓦|mw|mpa|gpa|kpa|pa|rpm|r\/min|转\/分|ghz|mhz|khz|hz|km|公里|千米|cm|厘米|mm|毫米|lbs|lb|ft|nm|°c|℃|摄氏度|min|分钟|hr|小时|sec|秒|°|度|%|级|(?<![a-zA-Z])(?:m|米|g|克|t|吨|w|瓦|v|伏|kv|a|安|ma|n|牛|h|s)(?![a-zA-Z]))/gi;

const STD_CODE_RE = /\b(?:GB\/T|GB|MH\/T|MH|CCAR|SC-21|AP|AC|HB|GJB|ISO|ASTM|FAA|EASA)[\s\-—]*[A-Za-z0-9]+(?:[\-—.][A-Za-z0-9]+)*/gi;

const QUANT_QUERY_RE = /(?:多少|多大|多高|多长|多重|多远|多久|几级|几个|上限|下限|限值|阈值|最大值|最小值|抗风|风速|不能起降|起降|功率|重量|高度|速度|温度|电压|电流|精度|航程|载荷|不小于|不超过|不低于|不高于)/;

/**
 * 去除 PDF 抽取导致的中文字间多余空格，仅用于打分匹配，不改变原文偏移。
 */
function normalizeForMatch(str) {
  let s = String(str || '');
  // 连续消除汉字之间的空白（包含多处连续断字，如 "能 够" -> "能够"）
  for (let i = 0; i < 3; i += 1) {
    s = s.replace(/([\u4e00-\u9fff])\s+([\u4e00-\u9fff])/g, '$1$2');
  }
  s = s.replace(/[\u2014\u2013\uFF0D]/g, '-');
  return s.toLowerCase();
}

function normalizeStdCode(code) {
  return String(code || '')
    .toLowerCase()
    .replace(/[\u2014\u2013\uFF0D]/g, '-')
    .replace(/\s+/g, '');
}

function normalizeUnit(rawUnit) {
  const key = String(rawUnit || '').toLowerCase().trim();
  if (key === 'kn' && rawUnit === 'kN') return 'kn';
  return UNIT_ALIAS_MAP[key] || key;
}

function normalizeNum(rawNum) {
  const n = Number(rawNum);
  return Number.isFinite(n) ? String(n) : String(rawNum || '').trim();
}

/**
 * 提取文本中的带单位物理数值（规范化为 "数值|单位" 键）
 */
function extractQuantities(text) {
  const norm = normalizeForMatch(text);
  const found = new Set();
  QUANTITY_RE.lastIndex = 0;
  let m;
  while ((m = QUANTITY_RE.exec(norm)) !== null) {
    const num1 = m[1];
    const num2 = m[2];
    const unit = normalizeUnit(m[3]);
    // 排除明显年份+单字母误配
    if (/^(?:19|20)\d{2}$/.test(num1) && unit.length <= 1) continue;
    found.add(`${normalizeNum(num1)}|${unit}`);
    if (num2) {
      found.add(`${normalizeNum(num2)}|${unit}`);
    }
  }
  return found;
}

/**
 * 提取回答中显式引用的条号/条款编号（如 第八条、4.2.1）
 */
function extractArticleRefs(text) {
  const refs = new Set();
  const norm = normalizeForMatch(text);
  const zhArtRe = /第\s*([一二三四五六七八九十百零\d]+)\s*条/g;
  let m;
  while ((m = zhArtRe.exec(norm)) !== null) {
    refs.add(`第${m[1]}条`);
  }
  const secRe = /(?<![\d.])(\d+\.\d+(?:\.\d+)+)(?![\d.])/g;
  while ((m = secRe.exec(norm)) !== null) {
    refs.add(m[1]);
  }
  return refs;
}

/**
 * 从中文/混合文本中抽取具区分度的词项（保留权值）
 */
function extractTerms(text, baseWeight = 1.0, maxTerms = 40) {
  const map = new Map();
  const addTerm = (term, weight, isStrong) => {
    const t = String(term || '').trim();
    if (!t) return;
    const prev = map.get(t);
    if (!prev || weight > prev.weight) {
      map.set(t, { term: t, weight, isStrong });
    }
  };

  // 去掉引用角标 [STD-...] 再抽词
  const cleaned = String(text || '').replace(/\[[A-Za-z0-9_.:-]{4,}\]/g, ' ');
  const norm = normalizeForMatch(cleaned);

  // 1. 标准号 / 法规编号
  STD_CODE_RE.lastIndex = 0;
  let m;
  while ((m = STD_CODE_RE.exec(cleaned)) !== null) {
    const code = normalizeStdCode(m[0]);
    if (code.length >= 4) {
      addTerm(code, baseWeight * 1.4, true);
    }
  }

  // 2. 英文术语 / 缩写
  const enRe = /[a-z][a-z0-9_-]{1,}/g;
  while ((m = enRe.exec(norm)) !== null) {
    const w = m[0];
    if (w.length >= 2 && !EN_STOPWORDS.has(w)) {
      addTerm(w, baseWeight * 0.95, true);
    }
  }

  // 3. 中文分块 -> 先整体剥离高频领域泛词，再抽取 2-4 字高区分度词项
  const zhOnly = norm.replace(ZH_DOMAIN_GENERIC_RE, (matched) => {
    addTerm(matched, baseWeight * 0.15, false);
    return ' ';
  });
  const zhRuns = zhOnly.match(/[\u4e00-\u9fff]{2,}/g) || [];
  for (const run of zhRuns) {
    const pieces = run.split(ZH_SPLIT_RE).filter((p) => p.length >= 2);
    for (const piece of pieces) {
      if (ZH_STOPWORDS.has(piece)) continue;
      if (ZH_DOMAIN_GENERIC.has(piece)) {
        addTerm(piece, baseWeight * 0.16, false);
        continue;
      }
      if (piece.length <= 4) {
        addTerm(piece, baseWeight * (1.0 + 0.15 * (piece.length - 2)), true);
      }
      // 拆 2-3 字子词，确保“适航许可”中的“适航”、“单桨故障”中的“故障”都能命中
      const maxN = Math.min(3, piece.length);
      for (let n = 2; n <= maxN; n += 1) {
        for (let i = 0; i <= piece.length - n; i += 1) {
          const sub = piece.slice(i, i + n);
          if (ZH_STOPWORDS.has(sub)) continue;
          if (ZH_DOMAIN_GENERIC.has(sub)) {
            addTerm(sub, baseWeight * 0.15, false);
          } else {
            addTerm(sub, baseWeight * (n === 3 ? 1.05 : 0.95), true);
          }
        }
      }
    }
  }

  const list = Array.from(map.values());
  list.sort((a, b) => b.weight - a.weight || b.term.length - a.term.length);
  return list.slice(0, maxTerms);
}

/**
 * 判断索引 i 处的字符是否是安全切分边界，绝不切断小数、条号或标准号。
 */
function isClauseDelimiter(raw, i) {
  const ch = raw[i];
  const prev = i > 0 ? raw[i - 1] : '';
  const next = i + 1 < raw.length ? raw[i + 1] : '';

  if (ch === '\n') return { isDelim: true, hard: true };
  if ('。！？；;!?'.includes(ch)) return { isDelim: true, hard: true };
  if (ch === '，') return { isDelim: true, hard: false };
  if (ch === ',') {
    // 不切断千分位数字如 1,200
    if (/\d/.test(prev) && /\d/.test(next)) return { isDelim: false, hard: false };
    return { isDelim: true, hard: false };
  }
  if (ch === '：' || ch === ':') {
    // 不切断时间或比例 1:2 或 URL http://
    if (/\d/.test(prev) && /\d/.test(next)) return { isDelim: false, hard: false };
    if (next === '/' && raw[i + 2] === '/') return { isDelim: false, hard: false };
    return { isDelim: true, hard: false };
  }
  if (ch === '.') {
    // 绝不切断小数(5.4)、条号(4.2.1)、文件名或编号
    if (/\d/.test(prev) || /\d/.test(next)) return { isDelim: false, hard: false };
    // 英文句末句点：后跟空白或结尾，且前面是字母或右括号
    if ((!next || /\s/.test(next)) && /[A-Za-z)\u4e00-\u9fff]/.test(prev)) {
      return { isDelim: true, hard: true };
    }
    return { isDelim: false, hard: false };
  }
  return { isDelim: false, hard: false };
}

/**
 * 将原文切分为保留精确偏移量的子句数组。
 */
function segmentClauses(raw) {
  const clauses = [];
  let start = 0;

  const pushClause = (rawStart, rawEnd, hardAfter) => {
    let cs = rawStart;
    let ce = rawEnd;
    while (cs < ce && /\s/.test(raw[cs])) cs += 1;
    while (ce > cs && /\s/.test(raw[ce - 1])) ce -= 1;
    if (ce <= cs) return;

    const text = raw.slice(cs, ce);
    const norm = normalizeForMatch(text);
    const stdCodes = new Set();
    STD_CODE_RE.lastIndex = 0;
    let m;
    while ((m = STD_CODE_RE.exec(text)) !== null) {
      stdCodes.add(normalizeStdCode(m[0]));
    }

    clauses.push({
      index: clauses.length,
      rawStart,
      rawEnd,
      contentStart: cs,
      contentEnd: ce,
      hardAfter,
      text,
      norm,
      stdCodes,
      quantities: extractQuantities(text),
      articles: extractArticleRefs(text),
      score: 0,
      hasStrongSignal: false,
      strongHits: 0,
    });
  };

  for (let i = 0; i < raw.length; i += 1) {
    const info = isClauseDelimiter(raw, i);
    if (info.isDelim) {
      pushClause(start, i, info.hard);
      start = i + 1;
    }
  }
  if (start < raw.length) {
    pushClause(start, raw.length, true);
  }
  return clauses;
}

/**
 * 计算某个词项列表在子句中的非重叠加权得分。
 */
function scoreTermListOnClause(clause, terms) {
  // 按长度降序，长词命中后跳过被其完全包含的短子词，避免重叠重复计分
  const sorted = [...terms].sort((a, b) => b.term.length - a.term.length || b.weight - a.weight);
  const matchedTerms = [];
  let score = 0;
  let strongHits = 0;

  for (const item of sorted) {
    const t = item.term;
    let hit = false;
    if (clause.stdCodes.has(t)) {
      hit = true;
    } else if (/^[a-z0-9_-]+$/.test(t)) {
      const idx = clause.norm.indexOf(t);
      if (idx !== -1) {
        const before = idx > 0 ? clause.norm[idx - 1] : '';
        const after = idx + t.length < clause.norm.length ? clause.norm[idx + t.length] : '';
        if (!/[a-z0-9]/.test(before) && !/[a-z0-9]/.test(after)) {
          hit = true;
        }
      }
    } else if (clause.norm.includes(t)) {
      hit = true;
    }

    if (!hit) continue;
    if (matchedTerms.some((prev) => prev.includes(t))) continue;

    matchedTerms.push(t);
    score += item.weight;
    if (item.isStrong) strongHits += 1;
  }
  return { score, strongHits };
}

/**
 * 在保证原文 100% 忠实且严格防 XSS 的前提下，高亮与当前提问和回答强相关的原文句段。
 *
 * @param {string} text 原始参考依据文本
 * @param {{ query?: string, answer?: string, matchedSubquery?: string }} [ctx]
 * @returns {string} 经 escapeHtml 转义、仅含 <mark class="ref-hl"> 的安全 HTML
 */
export function highlightRelevantSnippet(text, { query = '', answer = '', matchedSubquery = '' } = {}) {
  const raw = String(text ?? '');
  if (!raw.trim()) return escapeHtml(raw);

  const qStr = String(query || '').trim();
  const subStr = String(matchedSubquery || '').trim();
  const ansStr = String(answer || '').trim();
  if (!qStr && !subStr && !ansStr) return escapeHtml(raw);

  const clauses = segmentClauses(raw);
  if (!clauses.length) return escapeHtml(raw);

  // 信号 A：用户提问 + matchedSubquery 词项
  const queryTerms = extractTerms(qStr, 1.2, 32);
  const subTerms = subStr ? extractTerms(subStr, 0.8, 24) : [];
  // 合并 queryTerms 与 subTerms（保留更高权重）
  const signalAMap = new Map();
  for (const item of [...queryTerms, ...subTerms]) {
    const prev = signalAMap.get(item.term);
    if (!prev || item.weight > prev.weight) {
      signalAMap.set(item.term, item);
    }
  }
  const signalATerms = Array.from(signalAMap.values());
  const queryQuantities = extractQuantities(`${qStr} ${subStr}`);
  const isQuantQuestion = QUANT_QUERY_RE.test(`${qStr} ${subStr}`);

  // 信号 B：回答正文中实际采信的物理数值/量纲、条号及核心术语
  const answerQuantities = extractQuantities(ansStr);
  const answerArticles = extractArticleRefs(ansStr);
  const answerTerms = ansStr ? extractTerms(ansStr, 0.35, 36).filter((t) => t.isStrong) : [];

  let topScore = 0;

  for (const clause of clauses) {
    // 跳过极短噪声碎片（如孤立编号 "4.2.1" 或 markdown 分隔线 "|---|---|"）
    const cleanLen = clause.norm.replace(/[\s|\-:_.*#`~]/g, '').length;
    if (cleanLen < 4) continue;
    if (/^[\s|\-:]+$/.test(clause.text)) continue;

    const sigA = scoreTermListOnClause(clause, signalATerms);
    let score = sigA.score;
    let strongHits = sigA.strongHits;
    let ansQtyHits = 0;
    let queryQtyHits = 0;

    // 信号 B1：回答实际引用的带单位数值（最高精度信号）
    for (const q of clause.quantities) {
      if (answerQuantities.has(q)) {
        ansQtyHits += 1;
      }
      if (queryQuantities.has(q)) {
        queryQtyHits += 1;
      }
    }
    if (ansQtyHits > 0) {
      score += 2.6 * Math.min(ansQtyHits, 2);
      strongHits += ansQtyHits;
    }
    if (queryQtyHits > 0) {
      score += 1.6 * Math.min(queryQtyHits, 2);
      strongHits += queryQtyHits;
    }

    // 数值型提问下，若子句同时命中提问强关键词与物理量纲，给予自然加权
    if (isQuantQuestion && sigA.strongHits > 0 && clause.quantities.size > 0 && ansQtyHits === 0) {
      score += 0.85;
    }

    // 信号 B2：回答正文核心词项重叠（辅助处理口语提问 vs 法规专业表述，如“办什么证”→“适航许可”）
    const sigB = scoreTermListOnClause(clause, answerTerms);
    const cappedB = Math.min(sigB.score, 1.4);
    score += cappedB;

    // 信号 B3：条号轻度加分（仅作为辅佐，避免单独涂黄标题性引导句）
    let artHit = false;
    for (const art of clause.articles) {
      if (answerArticles.has(art)) {
        artHit = true;
        break;
      }
    }
    if (artHit) {
      score += 0.45;
    }

    // 协同加分：同时命中信号 A（问题强词）与信号 B（回答数值或核心词）
    if (sigA.strongHits > 0 && (ansQtyHits > 0 || sigB.strongHits >= 2)) {
      score += 0.7;
    }

    // 若仅命中回答核心词但未命中提问词，至少需 2 个独立回答强词或命中物理数值才视作强信号
    const hasStrong =
      sigA.strongHits > 0 ||
      ansQtyHits > 0 ||
      queryQtyHits > 0 ||
      (sigB.strongHits >= 2 && cappedB >= 0.7);

    clause.score = score;
    clause.hasStrongSignal = hasStrong;
    clause.strongHits = strongHits + (sigB.strongHits >= 2 ? 1 : 0);

    if (hasStrong && score > topScore) {
      topScore = score;
    }
  }

  const trimmedLen = raw.trim().length;
  const minThreshold = trimmedLen < 40 ? 2.2 : 1.5;
  if (topScore < minThreshold) {
    return escapeHtml(raw);
  }

  const relativeCut = Math.max(minThreshold, topScore * 0.52);
  const selected = clauses.filter((c) => c.hasStrongSignal && c.score >= relativeCut);
  if (!selected.length) {
    return escapeHtml(raw);
  }

  // 合并同一行/同一段落内紧邻的高分子句（不跨越换行符，避免表格与段落间出现断层涂黄）
  const mergedSpans = [];
  for (const cl of selected) {
    const prev = mergedSpans[mergedSpans.length - 1];
    if (prev && cl.index === prev.lastIndex + 1) {
      const gap = raw.slice(prev.end, cl.contentStart);
      if (!gap.includes('\n')) {
        prev.end = cl.contentEnd;
        prev.lastIndex = cl.index;
        prev.clauses.push(cl);
        prev.maxScore = Math.max(prev.maxScore, cl.score);
        prev.totalScore += cl.score;
        continue;
      }
    }
    mergedSpans.push({
      start: cl.contentStart,
      end: cl.contentEnd,
      firstIndex: cl.index,
      lastIndex: cl.index,
      clauses: [cl],
      maxScore: cl.score,
      totalScore: cl.score,
    });
  }

  // 按综合相关度排序：优先高分单段或连续核心句段
  mergedSpans.sort((a, b) => {
    const rankA = a.maxScore + 0.35 * (a.totalScore - a.maxScore);
    const rankB = b.maxScore + 0.35 * (b.totalScore - b.maxScore);
    return rankB - rankA || a.start - b.start;
  });

  // 最多保留 1–2 段最核心连续片段，且在长文本中控制高亮占比不超过 ~50%
  const maxHighlightChars = trimmedLen >= 80 ? Math.floor(trimmedLen * 0.5) : trimmedLen;
  const chosen = [];
  let usedChars = 0;

  for (const span of mergedSpans) {
    if (chosen.length >= 2) break;
    // 第 2 段需足够强，避免为了凑数涂黄次要内容
    if (chosen.length === 1 && span.maxScore < topScore * 0.62) break;

    let candidate = { start: span.start, end: span.end };
    let spanLen = candidate.end - candidate.start;

    if (trimmedLen >= 80 && usedChars + spanLen > maxHighlightChars) {
      if (chosen.length === 0 && span.clauses.length > 1) {
        // 退化为该段内得分最高且满足占比约束的单个子句
        const bestClause = [...span.clauses].sort((a, b) => b.score - a.score)[0];
        const bestLen = bestClause.contentEnd - bestClause.contentStart;
        if (bestLen <= Math.floor(trimmedLen * 0.6)) {
          candidate = { start: bestClause.contentStart, end: bestClause.contentEnd };
          spanLen = bestLen;
        } else {
          continue;
        }
      } else if (chosen.length === 0 && spanLen <= Math.floor(trimmedLen * 0.6)) {
        // 单个极核心子句略超 50%（仅限 80–120 字短段）时允许保留唯一 1 段
      } else {
        continue;
      }
    }

    chosen.push(candidate);
    usedChars += spanLen;
  }

  if (!chosen.length) {
    return escapeHtml(raw);
  }

  chosen.sort((a, b) => a.start - b.start);

  // 严格按原文偏移切片并逐段 escapeHtml，零改字、零 XSS
  let html = '';
  let cursor = 0;
  for (const span of chosen) {
    if (span.start > cursor) {
      html += escapeHtml(raw.slice(cursor, span.start));
    }
    html += `<mark class="ref-hl">${escapeHtml(raw.slice(span.start, span.end))}</mark>`;
    cursor = span.end;
  }
  if (cursor < raw.length) {
    html += escapeHtml(raw.slice(cursor));
  }
  return html;
}
