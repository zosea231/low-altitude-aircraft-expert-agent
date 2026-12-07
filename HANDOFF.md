# 项目交接上下文总结（HANDOFF）

> **工作区路径（用户本机 Windows 11）**：`D:\WorkSpace\空天大数据及应用课程作业\大作业`  
> **更新日期**：2026-12-07  
> **结项状态**：**公式微修、6 张全功能平台实测截图图文技术报告、组员分享包与 GitHub 私有仓同步完成（`35/38` 清单 B 入库，全库 `4,392` 切片，`80/80 pytest` 通过，活体 `4/4 complete`，`Checked=53, Missing=0, Mismatches=0`）**  
> **用途**：供项目所有者（Owner）及后续接手 Agent 清晰掌握最终交付状态、硬件实测基线、知识库台账、全量验证证据链与可选增量补料指引。

---

## 1. 里程碑与终审状态

1. **Gate 1（v2.0）**：完成 22/22 闭环验证并取得 `PASS`（多智能体工程计算工具链、三轴 Schema、无损法规/专用条件解析、混合检索与评测体系落地）。
2. **Gate 2 R1/R2 攻防修复（v2.1）**：
   - 补齐 `models/bge-m3/sparse_linear.pt` 官方稀疏线性头权重并重建 `LanceDB` `sparse_json` 索引；
   - 实现零丢参双通道合并、`AP|AC` 适航文件覆盖、防空壳熔断（`hollow_complete_non_l4 = []`）与 `ingest.py` 注册表驱动净化；
   - 刷新 5 套洁净/盲测/扰动评测基线并冻结 49 项核心交付物 SHA-256。
3. **Gate 2 Round 3 独立红队终审**：独立红队实测裁决 **`VERDICT: PASS`（`P0 = 0, P1 = 0, P2 = 0`）**。
4. **Phase B 清单 B 增补与初轮重评（2026-12-06）**：
   - 完成清单 B **`35/38` 项**入库（`11/11` 标准、`5/5` 政策、`9/9` 学术综述、`10/10` 专利正文）；对纯扫描版 `GB 42590-2023` 与 `GB/T 38058-2019` 采用隔离环境 `RapidOCR`（300 DPI + `simsun.ttc`）无损重建双层可检索 PDF 并淘汰对应目录空壳。
5. **Gate 2 精确热修与洁净全量复测收口（2026-12-07）**：
   - **`ingest.py` `section` 与目录清洗**：剥离切片 `section` 字段中残留的 `[n]`/`[n-m]` 学术参考文献角标与目录页码粘连（`section` `[n]` 噪声归零，全库净化至 `4,392` 切片并重建 `LanceDB` + `BGE-M3` 索引），并在 `expansion_registry.json` 与 `docs/kb_expansion_manifest.md` 对 `MAN-PAT-02/05` 一致标明 `CN112520024A`/`CN108190000A` 公开文本依据；
   - **`workflows.py` 摘要去角标与熔断收紧**：`_build_deterministic_extractive_card` 组装前剥离 `[n]`/`[n-m]` 角标；分号并列子句继承同句合法引文归属；局部清理满足 `drop_ratio <= 0.30`、`n_after >= 3` 且剩余输出通过核验时放行完整回答，大幅减少虚假降级与 `[n]` 自伤；
   - **`retriever.py` 来源多样性配额**：`HybridRetriever.search()` 在截断 `[:top_k]` 前引入主轮 `per_source_max=2`（不足再高分回填），防止单篇长文垄断 Top-6；
   - **`evaluation.py` & `build_clean_benchmarks.py` 同步**：扩展 `B3` 自然合规裁定表述匹配与 `B1` `TOOL:REG_CHECK_*` 参数溯源回退；为 `B3_01/02/05` 合法补入现役上位规章前缀 `REG-CCAR-21-R5-`，更新 `L3_12` 至现役标准全文、补全 `L2/L3` 多切片 `equiv_gold_chunk_ids`，并将已入库的 `L4_01/L4_02` 替换为真实未入库盲区条文；
   - **全量验证与哈希封板**：新增 5 条回归单测达 **`75/75 pytest` 全绿**，洁净重跑全 5 套评测集、2 份合成裁判校验与活体 4 题（`4/4 complete`），冻结并独立校验 `52/52` 交付物 SHA-256。
6. **Phase 2B 前端 v2 生产合入、真机实测与技术报告归档（2026-12-07）**：
   - **模块化极简前端上线（`src/lowalt_qa/web/`）**：替换为模块化零黑话静态前端（`index.html`、`styles/{tokens,app}.css`、`js/{api,app,markdown,view-qa,view-tools,view-eval}.js`），全部 6 个 ES Module 通过 `node --input-type=module --check`；实测发现离线状态下 `/api/health` 探测耗时 ~14.8 s，已将 `js/api.js` 中 `fetchHealth()` 超时调优为 `25000 ms` 消除误报红点；
   - **最小非破坏性后端补丁**：`src/lowalt_qa/api.py` 挂载 `/static` 并新增确定性计算接口 `POST /api/tools/run`（工具白名单校验，非法工具返回 HTTP 400，既有 7 个接口 100% 向后兼容）；`src/lowalt_qa/workflows.py` 仅在 `RAGService.answer()` 顶层增量透出 `clarification_questions`、`missing_slots`、`contradiction_reasons`；
   - **测试、真机验收、报告归档与重冻结**：新增 `tests/test_web_api.py`（4 项单测），全仓 9 模块 **`79/79 pytest` 全绿**；CPU 模式下活体启动 `scripts/run_app.py` 并经 Orca 嵌入式浏览器实测「智能问答 / 常用计算（120 kg 中型无人机适航分类）/ 效果评测（60 题实测数据）」全部通过（0 console 报错、0 静态 404）；最终版技术报告归档至 `docs/低空飞行器设计领域专家智能体_技术报告.md`；重刷并独立校验 **`53/53`** 交付物 SHA-256（`scripts/_bench_part1.py` 完好，`out/evaluation/*` 与 `out/reports/` 未触碰）。
7. **公式渲染微修、图文报告升级、组员分享包与 GitHub 私有仓发布（2026-12-07）**：
   - **公式渲染修复与单测回归**：修复 `src/lowalt_qa/web/js/markdown.js` 块级公式类名（`formula-box` → `formula-block`）及行内公式 `$...$` 重复 HTML 转义问题（先提取行内代码与公式再单次转义，严格保持 XSS 防护），并通过 `node --input-type=module --check` 及 `tests/test_web_api.py` 新增回归断言，全仓 9 模块 **`80/80 pytest` 全绿**；
   - **6 张全功能真机截图与图文技术报告升级**：临时拉起本地 Qwen3-8B（16384 ctx）与 FastAPI 网页服务，经 Orca 嵌入式浏览器实测采集 6 张高清截图保存至 `docs/images/01_qa_welcome.png`～`06_eval_dashboard.png` 并自然嵌入 `docs/低空飞行器设计领域专家智能体_技术报告.md`，采毕彻底关停本地推理与网页服务并确认端口 `8000/8080` 释放、GPU 显存回落桌面基线；
   - **重冻结、组员同步包与 GitHub 私有仓同步**：重刷并独立校验 `53/53` 交付物 SHA-256；新增 `README_组员同步与上手指南.md`，打包零密钥紧凑分享包至 `dist/低空飞行器设计领域专家智能体_组员分享包_20261207.zip`；在不触碰父目录 `.git` 工作树前提下通过临时清洗目录同步推送至私有仓库 `https://github.com/zosea231/low-altitude-aircraft-expert-agent`（`main` 分支）。

---

## 2. RTX 4060 Ti 16GB 硬件实测与启动命令

### 2.1 运行时配置与显存实测
- **本地推理服务（`127.0.0.1:8080`）**：KoboldCpp 加载 `Qwen_Qwen3-8B-Q4_K_M.gguf`，配置 `16384` 上下文、`q8_0` KV Cache、`--jinja --jinjathink default`。
- **本地嵌入与精排模型**：单例 FP16 `BAAI/bge-m3`（强制校验 `models/bge-m3/sparse_linear.pt`，`3,516 bytes`，SHA-256 `45c93804d2142b8f6d7ec6914ae23a1eee9c6a1d27d83d908a20d2afb3595ad9`），配合嵌入式无锁 `LanceDB` 执行 Dense + Learned Sparse + 精确编号加权 + ColBERT 混合检索与精排。
- **显存实测（RTX 4060 Ti 16GB）**：
  - 空闲基线：**`2,386 MiB`**（本轮关停 KoboldCpp 后完全释放至 **`1,231 MiB`**，`0` 残留 `koboldcpp`/`llama` 进程，port `8080` 关闭）；
  - Gate 2 历史 898 次采样活体并发峰值：`11,152 MiB` / 全量峰值 `12,552 MiB`；
  - 本轮全周期 `3,500` 次采样：稳态中位显存 **`10,832 MiB <= 14,844 MiB`**；当 `BGE-M3` `ColBERT` 对长文多候选执行 `compute_score` 并发叠加 WDDM 桌面基线（`~2,386 MiB`）与 KoboldCpp（`8,680 MiB`）时，在 `242/3,500` 次采样出现瞬时张量缓存峰（`p95 = 15,568 MiB`、整卡瞬时峰值 **`15,817 MiB / 16,380 MiB`**），全程 **`0` OOM、`0` 失败回答**。

### 2.2 本机环境与踩坑防护
1. **唯一 Python 解释器**：`C:\Users\26679\anaconda3\envs\lowaltitude-agent\python.exe`。
2. **系统代理免疫（`127.0.0.1:7897`）**：代码内访问 `127.0.0.1:8080` 已通过 `httpx.Client(trust_env=False)` 免疫；在 PowerShell 手动探测本机 `8080`/`8000` 端口时，请使用 `Invoke-WebRequest -NoProxy` 或 `httpx.Client(trust_env=False)`。
3. **PowerShell UTF-8 输出**：运行 `-c` 命令行 Python 脚本时在开头加 `import sys; sys.stdout.reconfigure(encoding='utf-8', errors='replace')`。
4. **严禁误删文件**：`scripts/_bench_part1.py`（被 `scripts/build_benchmark.py` 导入）及 `data/deliverables_sha256.json` 所列全部 53 项冻结文件。

### 2.3 标准启动与运行命令（工作区根目录执行）
```powershell
$PY = "C:\Users\26679\anaconda3\envs\lowaltitude-agent\python.exe"

# 1. 运行全仓 9 模块单元测试（80/80）
& $PY -m pytest tests/ -v -p no:cacheprovider

# 2. 增量语料治理与重建 LanceDB + BGE-M3 索引
& $PY -u scripts/ingest_kb.py

# 3. 启动本地推理服务（KoboldCpp 16384 ctx） / 检查 DeepSeek API
& $PY -u scripts/run_llm.py
& $PY -u scripts/run_llm.py --check-deepseek

# 4. 启动 FastAPI + Web 对照看板 (http://127.0.0.1:8000)
& $PY -u scripts/run_app.py

# 5. 运行评测（示例：clean60 / blind40 / perturbed_b1_12）
& $PY -u scripts/run_eval.py --mode multi_agent --provider local --judge-provider rule_only
```

---

## 3. 4,392 切片六大学科无损知识库台账

知识库成品位于 `data/processed/knowledge_base.jsonl`，共 **`4,392` 条**高纯度切片（`176` 个唯一来源，`zh: 1,964 / 44.72%`、`en: 2,428`；`data/ingest_health_audit.json` 记录接收 `73` 个审计文件、拦截 `1` 个 `.wxdownload` 残片、隔离 `4` 组重复 PDF、拦截 `1` 个 0 字扫描件、`1` 个空白表单及 `162` 个黑名单噪声源）。

### 3.1 六大学科与权威等级分布
| 六大核心工程学科 (`discipline`) | 切片数 | 权威等级 (`authority_tier`) 分布 | 切片数 |
| :--- | ---: | :--- | ---: |
| `airworthiness_compliance`（适航与法规） | 1,158 | `T1_mandatory_law_reg`（行政法规/规章） | 312 |
| `flight_control_nav`（飞控与导航） | 1,108 | `T2_airworthiness_sc_mandatory_gb`（专用条件/强标） | 655 |
| `propulsion_energy`（电推进与能源） | 686 | `T3_recommended_std_handbook`（推荐标准/手册/公式卡） | 618 |
| `overall_design`（总体设计） | 652 | `T4_peer_reviewed_paper_granted_patent`（顶刊/授权专利） | 2,475 |
| `structure_materials`（结构与复材） | 441 | `T5_ungranted_patent_competition_community`（在审专利/工程文档） | 332 |
| `aerodynamics`（气动与噪声） | 347 | **全库总计** | **4,392** |

### 3.2 核心资产与治理成果
- **法规与适航全文**：国务院/中央军委第 761 号令 **`63/63` 条**（含第 10 条及第 62 条全部 15 款）；`CCAR-92` **`189/189` 条**（含 `92.301(b)`）；`CCAR-21-R5`；`SC-21-001/002/003/004/006`；`AP-21-AA-2022-71`、`AC-92-AA-2024-01/02`、`AC-21-AA-2026-44`、`MH/T 1069-2018`。
- **清单 A + 清单 B 入库成果**：清单 A `27/27` 项全部入库；清单 B **`35/38` 项**已入库（含 `GB 42590-2023` 与 `GB/T 38058-2019` RapidOCR 双层 PDF 重建替换空壳 `STD-GB-C0018/C0013`、`MAN-PAT-02/05` 依 Owner 确认采用 `A` 版公开说明书正文、`MAN-LIT-10/11/12` 三部扫描手册留置 `data/inbox/00/_unmatched_or_scan/`）。
- **六学科标准 LaTeX 公式卡**：**`126` 张**（`data/curated/aero_engineering_formula_cards.jsonl`），覆盖总体、气动、结构复材、电推进热管理、飞控容错导航与适航合规。
- **零噪声与目录骨架**：PUA 乱码 `0`、`section` `[n]` 角标噪声 `0`、空内容切片 `0`、CAAC 页码页眉噪声 `0`、PX4 刷机/焊接噪声 `0`；`data/inbox/` 各分类目录已与 `data/curated/expansion_registry.json` 全量贯通。

---

## 4. 验证与评测证据链

1. **全仓单元测试**：9 个测试模块 **`80/80 pytest` 全部通过**（含 `tests/test_web_api.py` 5 项 Web API、缺参澄清字段透出与公式渲染契约单测，CPU 模式 `92.93s`）。
2. **活体端到端工具链验证**：活体 4 题（`TEST_A`, `TEST_B`, `TEST_C`, 双工具泛化题 `TEST_NEW`）落盘于 `out/evaluation/live_regression_4cases.jsonl` 与 `out/evaluation/live_regression_report.json`，**`4/4` 通过且全部 `status=complete`**（全部命中预期工程计算工具与 `applied_user_inputs`、`invalid_citations = []`、`leak_hits = []`、`hollow = False`；耗时分别为 `106,364.0 ms`、`73,288.3 ms`、`80,169.5 ms`、`226,548.1 ms`）。
3. **5 套最新洁净复测评测集与裁判自洽性（`out/evaluation/`，`4,392` 切片全量基线，`failed_answers = 0`）**：
   - **`perturbed_b1_12_rule_only`（12 题）**：`complete = 11/12`，B1 数值通过率 **`100.0% (12/12)`**、`multi_agent` 准确率 **`100.0%`**（↑ from `90.91%`）、引用覆盖/忠实/精确率均为 **`100.0%`**、`invalid_citation_rate = 0.0%`（↓ from `8.33%`）；
   - **`blind40_self_judge` / `blind40_rule_only`（44 题）**：`status = {complete: 32, degraded_extractive_summary: 2, needs_clarification: 5, rejected_contradiction: 5}`；B1 **`91.67%`**（↑ from `83.33%`） / B2 权衡通过率 **`100.0%`**（均值覆盖率 **`100.0%`**，↑ from `93.33%`） / B3 **`83.33%`**（↑↑ from `25.0%`） / B4 门控准确率 **`100.0%`**（综合得分 `1.0`，多轮闭环率 `80.0%`）；`multi_agent` 自评准确率 **`80.0%`**（↑ from `63.53%`；`rule_only` **`64.71%`**，↑ from `49.41%`）、引用忠实度 **`87.23%`**（`rule_only` **`99.71%`**）、引用精确率 **`87.02%`**（`rule_only` **`100.0%`**）、`invalid_citation_rate = 0.0%`；
   - **`clean60_self_judge` / `clean60_rule_only`（60 题，已同步至 `out/evaluation/summary.json`）**：`status = {complete: 57, degraded_extractive_summary: 3}`；L4 拒答准确率 **`90.0%`**（↑ from `80.0%`）、`Hit@6 = 66.0%`（`MRR = 0.5073`）、`equiv_Hit@6 = 76.0%`（`equiv_MRR = 0.5773`）；`multi_agent` 自评准确率 **`81.88%`**（↑ from `81.16%`；`rule_only` **`62.32%`**，↑ from `59.42%`）、引用忠实度 **`82.72%`**（`rule_only` **`100.0%`**）、引用精确率 **`82.70%`**（`rule_only` **`100.0%`**）、`invalid_citation_rate = 0.0%`；
   - **合成裁判逻辑自洽性校验**：`synthetic_judge_sanity_rule_only.json`（`agreement_rate = 96.88%, kappa = 0.9228, passed = True`）与 `synthetic_judge_sanity_report.json`（`agreement_rate = 95.31%, kappa = 0.8863, passed = True`）。
4. **核心交付物哈希冻结**：`53/53` 个核心代码、数据、文档、权重与评测结果文件已重冻结于 `data/deliverables_sha256.json`（独立复算 **`Checked=53, Missing=0, Mismatches=0`**），最终版无黑话技术报告已归档于 `docs/低空飞行器设计领域专家智能体_技术报告.md`。

---

## 5. 后续人类可选增补与外部配置指引

1. **清单 B 剩余 3 项扫描版工程手册（可选增补）**：
   - 仅余 `MAN-LIT-10/11/12` 三部经典设计/材料手册因原件为整页无文字层扫描件留置在 `data/inbox/00/_unmatched_or_scan/`；若后续取得文字版或完成高精度 OCR 重建，移入 `data/inbox/handbooks/` 并执行以下命令即可增量入库（当前工程定量计算由 `126` 张标准公式卡兜底）：
     ```powershell
     & "C:\Users\26679\anaconda3\envs\lowaltitude-agent\python.exe" -u scripts/ingest_kb.py
     ```
2. **启用异源强裁判终审（可选）**：
   - 在项目根目录 `.env` 中填入 `DEEPSEEK_API_KEY=sk-...`（及 `LOWALT_JUDGE_PROVIDER=deepseek`、`LOWALT_JUDGE_MODEL=deepseek-chat`），运行 `scripts/run_llm.py --check-deepseek` 后即可执行异源裁判复核。
3. **30 题人工盲评校准（可选）**：
   - 填写 `data/evaluation/human_blind_review_sheet_30.jsonl` 并使用 `scripts/calibrate_judge.py` 计算人机一致性（Cohen's Kappa）。
