# 低空飞行器设计知识库深度与广度扩展方案及补料清单（v2.1）

> **文档版本**：v2.3（2026-12-07 Gate 2 热修收口与全量复测同步版 —— 在 v2.1 27 项清单 A 基础上完成清单 B **`35/38`** 项入库：`11/11` 项标准全文含 RapidOCR 双层 PDF 重建的 `GB 42590-2023` 与 `GB/T 38058-2019`、`5/5` 项政策、`9/9` 项学术综述、`10/10` 项专利正文，其中 `MAN-PAT-02/05` 依 Owner 批准采用 `CN112520024A`/`CN108190000A` 公开文本；其余 `3/38` 纯图扫描版工程手册 `MAN-LIT-10/11/12` 保留于 `00/_unmatched_or_scan/` 隔离待后续可选补充；经 `section` `[n]` 角标与目录页码粘连清洗后，全库净计 **`4,392` 条**高纯度切片）  
> **配套主架构方案**：`D:\WorkSpace\空天大数据及应用课程作业\大作业\docs\expert_agent_architecture_plan.md`（v2.1）  
> **既有补料基线衔接**：承接并全面升级 `D:\WorkSpace\空天大数据及应用课程作业\大作业\data\inbox\RETRIEVAL_NOTES.md` 与 `data\inbox\retrieval_manifest.csv`（2026-11-17 批次：55 件专利 + 59 篇综述）  
> **核心原则**：**绝不把任何失效链、WAF 拦截链或张冠李戴通知链留在自动下载清单 A 中！** 清单 A 全部 **27 项公开源** 均已在本机通过字节流魔数（`%PDF-` / `PK\x03\x04` / 官方正文 HTML）实测验证 100% 可直下；受版权、登录墙、验证码或外网 WAF 限制的 **38 项高价值文献** 全部精确列入清单 B 供人类拖入指定目录自动入库。

---

## 0. 人类可选前置环境配置项（异源强裁判 API Key 指引，闭环 `RT-R2-P0-04`）

为启用主架构方案第 5 章设计的**生成模型（本机 `Qwen3-8B`）与评测裁判模型（异源强模型 `DeepSeek`）物理隔离终审模式（`TRUSTED_HETEROGENEOUS_JUDGE`）**，请人类工程师在运行最终正式评测前，在项目根目录 `D:\WorkSpace\空天大数据及应用课程作业\大作业\.env`（该文件已被 `.gitignore` 忽略，绝不入库泄露）中填入一行异源 API 密钥：

```ini
DEEPSEEK_API_KEY=sk-您的真实DeepSeek密钥
LOWALT_JUDGE_PROVIDER=deepseek
LOWALT_JUDGE_MODEL=deepseek-chat
```

> **离线/未填 Key 兜底保障**：即使人类暂未配置 `.env`，`[Executor]` 依然可通过 `--judge-provider rule_only` 100% 跑通全部确定性物理数值/引用/效力门禁断言，并通过 `--allow-untrusted-self-judge` 输出带诚实水印的端到端测试基线，施工绝不卡死。

---

## 1. 现有语料资产全面清点与去伪存真处置总表（闭环 `RT-R2-P0-01`, `RT-R2-P1-02`, `RT-R2-P2-01`）

经逐字节审计 `data/raw/`、`data/inbox/`（特别是 `fulltext/` 下全部 18 个文件的 SHA-256、DOI、题名与提取字数）与 `data/processed/knowledge_base.jsonl`，存量资产处置总表如下：

| 资产存放位置 | 现有规模与实测真相 | 核心病灶诊断（R1 + R2 联合定位） | v2.0 确定性处置动作 | 目标 `discipline` / `doc_type` / `authority_tier` |
| :--- | :--- | :--- | :--- | :--- |
| `data/raw/gov/reg_761.html`（替代残缺的 `sources/SRC00419.txt`） | **重要修正**：本地旧缓存 `SRC00419.txt` 实测仅剩 50 条且缺失最关键的第六十二条法定定义！而中国政府网源站 HTML 完整含 6 章 63 条 | `RT-R2-P0-01`：依赖残缺 `SRC00419.txt` 无法达成 63 条 100% 保真 | **【弃用 `SRC00419.txt`，直连重抓官方 HTML】** 用 `httpx.Client(trust_env=False)` 直连 `https://www.gov.cn/zhengce/content/202306/content_6888799.htm` 存至 `data/raw/gov/reg_761.html`，完整解析 **全 6 章 63 条（含第 10 条与第 62 条全部 15 款定义）** | `airworthiness_compliance` / `law_regulation` / **`T1_mandatory_law_reg`** |
| `data/raw/gov/CCAR_92_2024.html`（《民用无人驾驶航空器运行安全管理规则》CCAR-92部） | 原始 HTML 完整含 A~K 章 189 条正文（`第92.1条`~`第92.1103条`），但尾部 `<h4>相关文档</h4>` 链接了外部相关解读附件（若不截断将污染末条 `第92.1103条`）；旧入库丢 104 条且漏 `92.301(b)生产许可证。` | 短行过滤挖空子款、无行首锚点串号、尾部 `相关文档` 未截断污染末条 | **【截断尾部链接区 + 行首状态机无损解析】** 在 `<h4>相关文档</h4>` 前截断，精准还原正文 **189/189 条及全部 `(a)(b)(c)` 子款（100%）** | `airworthiness_compliance` / `law_regulation` / **`T1_mandatory_law_reg`** |
| `data/raw/gov/POL-*.html` & `CASE-*.html`（6 份官方政策与典型案例） | 6 个完好官方 HTML，现入库 14 块 | 完好有效，需映射新三轴 Schema | **【保留并补齐三轴元数据】** | `overall_design` 或 `airworthiness_compliance` / `policy_industry_case` / **`T3`** |
| `data/inbox/fulltext/`（现有全部 **18 个文件**逐一核查清分） | • **11 个唯一完好可读英文综述 PDF**（10 篇已在 `retrieval_manifest.csv` 登记 + 1 篇未登记独立综述 `UAV Communication Networks Issues A Review.pdf`）；<br>• **4 个重复副本 PDF**（2 个同 SHA-256 + 2 个同 DOI/同题名异版排版）；<br>• **1 个 `.wxdownload` 残片**；<br>• **1 个 0 页损坏 PDF**；<br>• **1 个 25 页 0 字无文本层扫描件** | `RT-R1-P0-02`, `RT-R2-P1-02`：旧代码 `>4` 丢弃 96.65% 正文，且未隔离异版重复件 `sensors-15` 与 `Survey of Important` | **【18 文件精确四分类处置】**：<br>1. **彻底拦截残片（1个）**：`Urban air mobility A...pdf.wxdownload`；<br>2. **四重隔离重复副本（4个）**：`Electric Power Syste...pdf`（重复 `Ashkan_Barzkar`）、`machines-09-00197.pdf`（重复 `Fourlas`）、`sensors-15-18666-v2.pdf`（同 DOI 重复 `Di_Sante`）、`Survey of Important ...mmunication Networks.pdf`（同 DOI 重复 `Lav_Gupta`）；<br>3. **隔离损坏/扫描件（2个，列入清单 B 替换）**：`PAPER_EN_2023_Chang...pdf`（0页损坏）、`Review of designs an...pdf`（25页0字扫描件，期间回退用 `summaries/` 摘要）；<br>4. **全量结构化入库（11个完好唯一 PDF）**：在 `expansion_registry.json` 补登第 11 篇，开启 `extract_tables=True`、清洗 PUA 乱码、保留真实页码全量入库（释放 **~650–800 条**切片）！ | 按篇精准映射六大学科 / `academic_paper` / **`T4_peer_reviewed_paper_granted_patent`** |
| `data/inbox/summaries/` + `retrieval_manifest.csv` 中 55 件中国专利 | 授权发明 `CN...B` **16 件**；未审申请 `CN...A` **36 件**（其中 `CN113665782A` 注明“视为撤回”）；实用新型 `CN...U` **3 件** | 66% 未审申请无 `authority_tier` 与 `legal_status` 区分 | **【严格分级打标 + 精选 10 件 `CN...B` 列入清单 B 补全文】**：`CN...B -> granted_invention_B (T4)`；在审 `CN...A -> pending_application_A (T5)`；`CN...U -> utility_model_U (T5)`；`CN113665782A -> withdrawn_or_invalid (T5)` | 对应六大学科 / `patent_document` / **`T4`（仅 B） / `T5`（A、U、撤回）** |
| `data/inbox/summaries/` 中 43 篇中文核心期刊综述记录 | 来自《航空学报》《空气动力学学报》《力学学报》等，当前均为摘要 | 缺正文参数表与设计曲线 | **【保留高质量摘要 + 精选 7 篇中文核心顶刊列入清单 B 补 PDF 全文】**（连同 2 篇外文损坏替换件与 3 部工程手册章节合组为 `MAN-LIT-01~12`） | 对应六大学科 / `academic_paper` / **`T4`** |
| `data/raw/legacy_seed_kb.jsonl` 中 30 条国标目录（`STD-GB-C0001~0030`） | 全为目录元数据；且 **`STD-GB-C0012` 标准号被截断为 `GB/T47827`**（原文为 `GB/T 47827.1-2026`），**`STD-GB-C0003`（`GB/T 39567-2020`）把英文翻译版日期 `2023-11-02` 当发布日致晚于实施日 `2021-07-01`** | `RT-R1-P0-01` 目录充正文 + `RT-R2-P2-01` 两条元数据脏字段 | **【修复脏字段 + 降级物理隔离 + 覆盖自动淘汰】** 修复 `GB/T 47827.1-2026` 与 `GB/T 39567-2020` 发布日（`2020-12-14`）；标为 `standard_catalog_meta (T5)` 移出默认技术池；当 `data/inbox/standards/` 补入同归一化号全文时自动淘汰空壳 | 对应学科 / `standard_catalog_meta` / **`T5`**（补全文后升 **`T2`/`T3`**） |
| `data/raw/legacy_seed_kb.jsonl` & `sources/SRC00462~520`（NASA Glenn 气动文档） | 原 14 条被挤占致入库为 0 | 闲置丢失 | **【唤醒重入库 + 清单 A 扩充采集】** 剔除水火箭/模型火箭 2 页，恢复全部航空升力/推进条目 | `aerodynamics` 或 `propulsion_energy` / `engineering_manual` / **`T3`** |
| `data/raw/px4_zh/`（391 个官方中文飞控页） | `[:5]` 截断且错分进 `structure_materials` | 截断 + 污染复材学科 | **【解除截断 + 严格归入 `flight_control_nav` / `propulsion_energy`】** | `flight_control_nav` 或 `propulsion_energy` / `engineering_manual` / **`T5`** |
| `data/raw/sources/SRC00001~00418`（编译安装/商店/MAVLink C++）与 `SRC00553.pdf`（英文超纲赛题） | 81+ 个编译/商店噪声页；MAVLink C++ 冒充复材；`SRC00553.pdf` 含深空卫星且错标中文 | 严重跨界污染源 | **【永久拉黑剔除】**（仅保留中文低空赛事 `SRC00552.pdf` 与 `SRC00554.pdf` 标 `competition_spec / T5`） | **永久隔离不入库** |

---

## 2. 清单 A：`[Executor]` 自动采集、结构化编纂与入库清单（27 项实测魔数通过公开源 + 6 组 120 张公式卡）

> **R2 核验净化说明**：已移除旧版张冠李戴的 `P020220130551287357296.pdf` 与外网 WAF 拦截的 `EASA SC-VTOL-01`（均已转入第 3 章清单 B 人工补料）。下方全部 **27 项公开源（A1 法规与适航 8 项 + A2 NASA 3 项 + A3 arXiv 16 项）** 均已在本机通过 `DualRouteVerifiedDownloader` 实测校验 HTTP 200 及 `%PDF-` / `PK\x03\x04` 文件头魔数。

### A1. 中国政府网行政法规与民航局官方《专用条件》、适航标准全文（8 项，含 **4 部完整《专用条件》**，闭环 `RT-R1-P0-01`, `RT-R2-P0-01`）

| 编号 | 所属学科 `discipline` | 规章 / 专用条件标准全称与实测条款头编码 | 权威等级 | 公开获取源（国内政务源默认 `trust_env=False` 直连，全部实测 HTTP 200） | `[Executor]` 下载存放目标路径（主方案与本清单 100% 统一） | 切分与入库策略 |
| :--- | :--- | :--- | :---: | :--- | :--- | :--- |
| `AUTO-REG-01` | `airworthiness_compliance` | 《无人驾驶航空器飞行管理暂行条例》（国务院、中央军委令第761号，全6章63条） | **`T1`** | 官方 HTML 直链：`https://www.gov.cn/zhengce/content/202306/content_6888799.htm` | `D:\WorkSpace\空天大数据及应用课程作业\大作业\data\raw\gov\reg_761.html` | 替代残缺 `SRC00419.txt`；`LegalClauseASTParser` 无损解析 `第一条`~`第六十三条`（第62条按 `（一）`~`（十五）` 一级款保底自包含切分） |
| `AUTO-AIRW-01` | `airworthiness_compliance` | 《亿航EH216-S型无人驾驶航空器系统专用条件》（文号：**`SC-21-002`**，32页 PDF，实测 91 条正文：`PEU.A000 ~ PEU.J055`） | **`T2`** | 公示页：`https://www.caac.gov.cn/PHONE/XXGK_17/XXGK/BZGF/ZYTJHHM/202202/t20220222_211914.html`<br>PDF 直链：`https://www.caac.gov.cn/PHONE/XXGK_17/XXGK/BZGF/ZYTJHHM/202202/P020220222611863596239.pdf` | `D:\WorkSpace\空天大数据及应用课程作业\大作业\data\raw\caac_sc\SC-21-002_EH216-S_专用条件.pdf` | 校验 `%PDF-`；保留第2页型号特征总述（2座/30km/25min/8轴16桨），过滤目录点线，按 `A章~J章 > B.x > PEU.Xxxx` 完整入库 |
| `AUTO-AIRW-02` | `airworthiness_compliance` | 《TP500型无人驾驶航空器系统专用条件》（文号：**`SC-21-003`**，28页 PDF，实测 70 条正文：`第TP.A001条 ~ 第TP.H007条`） | **`T2`** | 公示页：`https://www.caac.gov.cn/PHONE/XXGK_17/XXGK/BZGF/ZYTJHHM/202312/t20231208_222274.html`<br>PDF 直链：`https://www.caac.gov.cn/PHONE/XXGK_17/XXGK/BZGF/ZYTJHHM/202312/P020231208581302428343.pdf` | `D:\WorkSpace\空天大数据及应用课程作业\大作业\data\raw\caac_sc\SC-21-003_TP500_专用条件.pdf` | 校验 `%PDF-`；保留第2页型号总述（500km航程/500kg载重），过滤目录点线，按 `A章~H章 > 第TP.Xxxx条` 完整入库 |
| `AUTO-AIRW-03` | `airworthiness_compliance` | 《V2000CG型无人驾驶航空器系统专用条件》（文号：**`SC-21-004`**，32页 PDF，实测 77 条正文：`AEC.2000 ~ AEC.2840`） | **`T2`** | 公示页：`http://www.caac.gov.cn/PHONE/XXGK_17/XXGK/BZGF/ZYTJHHM/202312/t20231208_222273.html`<br>PDF 直链：`http://www.caac.gov.cn/PHONE/XXGK_17/XXGK/BZGF/ZYTJHHM/202312/P020231208580548172121.pdf` | `D:\WorkSpace\空天大数据及应用课程作业\大作业\data\raw\caac_sc\SC-21-004_V2000CG_专用条件.pdf` | 校验 `%PDF-`；保留第2页型号总述（2000kg总重/400kg载荷/复合翼），兼容 `D1~I1` 节头，按 `AEC.xxxx` 完整入库 |
| `AUTO-AIRW-04` | `airworthiness_compliance` | 《沃飞AE200-100型电动垂直起降航空器专用条件（征求意见稿）及编制说明》（文号：**`SC-21-006`**，DOCX 双附件，实测 94 条正文：`VHS.2000 ~ VHS.2778`） | **`T2`** | 通知页：`https://www.caac.gov.cn/PHONE/HDJL/YJZJ/202312/t20231201_222195.html`<br>专用条件 DOCX：`https://www.caac.gov.cn/PHONE/HDJL/YJZJ/202312/P020231201323470753292.docx`<br>编制说明 DOCX：`https://www.caac.gov.cn/PHONE/HDJL/YJZJ/202312/P020231201317653596621.docx` | 附件1：`D:\WorkSpace\空天大数据及应用课程作业\大作业\data\raw\caac_sc\SC-21-006_AE200-100_专用条件征求意见稿.docx`<br>附件2：`D:\WorkSpace\空天大数据及应用课程作业\大作业\data\raw\caac_sc\SC-21-006_AE200-100_专用条件编制说明.docx` | 校验 `PK\x03\x04`；保留前部型号特征总述（6人座/2500kg/248km/h/200km），过滤 Word `\t页码` 目录段，按 `A章~H章 > C.5/H.1 > VHS.xxxx` 及编制说明章节完整入库 |
| `AUTO-AIRW-05` | `airworthiness_compliance` | 《民用无人驾驶航空器系统适航审定管理程序》（文号：`AP-21-AA-2022-71`，民航规〔2022〕64号） | **`T2`** | PDF 直链：`http://www.caac.gov.cn/XXGK/XXGK/GFXWJ/202302/P020230213509928643135.pdf` | `D:\WorkSpace\空天大数据及应用课程作业\大作业\data\raw\caac_sc\AP-21-AA-2022-71_适航审定管理程序.pdf` | `doc_type="special_condition"`, `record_kind="airworthiness_procedure_fulltext"`；统一由 `caac_sc/` 入口解析 |
| `AUTO-AIRW-06` | `airworthiness_compliance` | 《中型民用无人驾驶航空器系统适航标准及符合性指导材料（试行）》（文号：`AC-92-AA-2024-02`，民航适函〔2024〕52号） | **`T2`** | PDF 直链：`https://www.caac.gov.cn/XXGK/XXGK/GFXWJ/202408/P020240807518082185594.pdf` | `D:\WorkSpace\空天大数据及应用课程作业\大作业\data\raw\caac_sc\AC-92-AA-2024-02_中型无人机适航标准试行.pdf` | `doc_type="special_condition"`, `record_kind="airworthiness_standard_fulltext"`；开启表格提取保留符合性方法矩阵 |
| `AUTO-AIRW-07` | `airworthiness_compliance` | 《无人驾驶航空器系统作业飞行技术规范》（民航行业标准：`MH/T 1069-2018`） | **`T3`** | PDF 直链：`http://www.caac.gov.cn/PHONE/XXGK_17/XXGK/BZGF/HYBZ/201904/P020240719361941543191.pdf` | `D:\WorkSpace\空天大数据及应用课程作业\大作业\data\inbox\standards\STD_MHT_1069-2018_无人驾驶航空器系统作业飞行技术规范.pdf` | `doc_type="technical_standard"`, `record_kind="standard_fulltext"` |

### A2. NASA 公开权威技术报告与基础航空气动源（3 项，默认 `trust_env=True` 代理下载，全部实测 HTTP 200 `%PDF-`）

| 编号 | 所属学科 `discipline` | 文献 / 技术报告标准全称 | 权威等级 | 公开获取源（直链） | `[Executor]` 下载存放目标路径 | 切分与入库策略 |
| :--- | :--- | :--- | :---: | :--- | :--- | :--- |
| `AUTO-NASA-01` | `overall_design` | Wayne Johnson, Christopher Silva, Eduardo Solis (NASA Ames): *Concept Vehicles for VTOL Air Taxi Operations* (2018) | **`T3`** | `https://rotorcraft.arc.nasa.gov/Publications/files/Johnson_Silva_ARF2018.pdf` | `D:\WorkSpace\空天大数据及应用课程作业\大作业\data\raw\nasa\NASA_2018_Johnson_Silva_VTOL_Concept_Vehicles.pdf` | 提取 NASA 四大基准 UAM 构型（四旋翼、复合翼 Lift+Cruise、并列双旋翼、倾转旋翼）定尺参数表与质量分解表 |
| `AUTO-NASA-02` | `overall_design` | Wayne Johnson, Christopher Silva (NASA Ames): *NASA Concept Vehicles and the Engineering Development of Urban Air Mobility* (`20210026170`) | **`T3`** | `https://ntrs.nasa.gov/api/citations/20210026170/downloads/1521_Johnson%20%26%20Silva_122721%20.pdf` | `D:\WorkSpace\空天大数据及应用课程作业\大作业\data\raw\nasa\NASA_2021_UAM_Engineering_Development_20210026170.pdf` | 全量提取含表格与页码，覆盖 NDARC 多学科设计权衡与气动声学/电池敏感度 |
| `AUTO-NASA-03` | `aerodynamics` / `propulsion_energy` | NASA Glenn Research Center: *Beginner's Guide to Aeronautics — Lift, Drag, Airfoils & Propeller Thrust*（7 页注册集：`lift_equation`, `what_is_lift`, `bernoulli_and_newton`, `drag_equation`, `propeller_thrust`, `inclination_effects_on_lift`, `shape_effects_on_lift`） | **`T3`** | 唤醒本地 `legacy_seed_kb.jsonl` 航空切片 + 补齐抓取 `https://www1.grc.nasa.gov/beginners-guide-to-aeronautics/` 上述全部 7 页（v2.1 要求补抓缺失的 `inclination_effects_on_lift.html` 与 `shape_effects_on_lift.html`；若任一页面 404 则同步清理 `expansion_registry.json`，保证磁盘文件与注册表 100% 一致） | `D:\WorkSpace\空天大数据及应用课程作业\大作业\data\raw\nasa\bga_html\` | 接入 `lookup_registry_file()`，修正 `propeller_thrust.html` 归口 `propulsion_energy`，彻底闭环 `L3_03` 跨语种气动检索 |

### A3. 六大核心学科 arXiv 开放获取高价值研究论文全文（16 项，全部实测 `%PDF-` 直链可用）

| 编号 | 所属学科 `discipline` | 论文精确英文标题与作者（发表年份） | 权威等级 | 公开获取 PDF 直链（`arxiv.org`） | `[Executor]` 下载存放目标路径 |
| :--- | :--- | :--- | :---: | :--- | :--- |
| `AUTO-ARXIV-01` | `overall_design` | *Large-scale multidisciplinary design optimization of the NASA lift-plus-cruise concept using a novel aircraft design framework* (Sarojini et al., 2023) | **`T4`** | `https://arxiv.org/pdf/2304.14889.pdf` | `D:\WorkSpace\空天大数据及应用课程作业\大作业\data\inbox\fulltext\ARXIV_2304.14889_NASA_LiftPlusCruise_MDO.pdf` |
| `AUTO-ARXIV-02` | `overall_design` | *Future Pathways for eVTOLs: A Design Optimization Perspective* (Janning et al., 2024) | **`T4`** | `https://arxiv.org/pdf/2412.18078.pdf` | `D:\WorkSpace\空天大数据及应用课程作业\大作业\data\inbox\fulltext\ARXIV_2412.18078_Future_Pathways_eVTOL_Optimization.pdf` |
| `AUTO-ARXIV-03` | `overall_design` | *Battery-Electric Powertrain System Design for the HorizonUAM Multirotor Air Taxi Concept* (Jäger & Bertram, DLR, 2023) | **`T4`** | `https://arxiv.org/pdf/2309.10631.pdf` | `D:\WorkSpace\空天大数据及应用课程作业\大作业\data\inbox\fulltext\ARXIV_2309.10631_HorizonUAM_Multirotor_Powertrain_Sizing.pdf` |
| `AUTO-ARXIV-04` | `aerodynamics` | *Wind Tunnel Testing and Aerodynamic Characterization of a QuadPlane Uncrewed Aircraft System* (Mathur & Atkins, 2023) | **`T4`** | `https://arxiv.org/pdf/2301.12316.pdf` | `D:\WorkSpace\空天大数据及应用课程作业\大作业\data\inbox\fulltext\ARXIV_2301.12316_QuadPlane_Wind_Tunnel_Aerodynamics.pdf` |
| `AUTO-ARXIV-05` | `aerodynamics` | *Design Optimization of eVTOL Propellers using a Viscous-Extension Discrete Vortex Method* (Kumar & Pathmanabhan, 2026) | **`T4`** | `https://arxiv.org/pdf/2604.16501.pdf` | `D:\WorkSpace\空天大数据及应用课程作业\大作业\data\inbox\fulltext\ARXIV_2604.16501_eVTOL_Propeller_Optimization.pdf` |
| `AUTO-ARXIV-06` | `aerodynamics` | *Bioinspired Drone Rotors for Reduced Aeroacoustic Noise and Improved Efficiency* (Prakhar & Seo, 2025) | **`T4`** | `https://arxiv.org/pdf/2501.01577.pdf` | `D:\WorkSpace\空天大数据及应用课程作业\大作业\data\inbox\fulltext\ARXIV_2501.01577_Drone_Rotor_Aeroacoustic_Noise.pdf` |
| `AUTO-ARXIV-07` | `aerodynamics` | *Shielding of rotor noise by plates and wings* (Carley, 2022) | **`T4`** | `https://arxiv.org/pdf/2202.13936.pdf` | `D:\WorkSpace\空天大数据及应用课程作业\大作业\data\inbox\fulltext\ARXIV_2202.13936_Rotor_Noise_Shielding_Wings.pdf` |
| `AUTO-ARXIV-08` | `structure_materials` | *A comparative study of uncertainty quantification methods in gust response analysis of a Lift-Plus-Cruise eVTOL aircraft wing* (Wang & Warner, 2025) | **`T4`** | `https://arxiv.org/pdf/2501.03964.pdf` | `D:\WorkSpace\空天大数据及应用课程作业\大作业\data\inbox\fulltext\ARXIV_2501.03964_eVTOL_Wing_Gust_Response.pdf` |
| `AUTO-ARXIV-09` | `structure_materials` | *A failure mode dependent continuum damage model for laminated composites with optimized model parameters: Application to curved beams* (Rai & Patel, 2025) | **`T4`** | `https://arxiv.org/pdf/2509.19051.pdf` | `D:\WorkSpace\空天大数据及应用课程作业\大作业\data\inbox\fulltext\ARXIV_2509.19051_Laminated_Composite_Beam_Damage.pdf` |
| `AUTO-ARXIV-10` | `structure_materials` | *Lift augmentation by incorporating bend twist coupled composites in flapping wing* (Kumar & Samanta, 2025) | **`T4`** | `https://arxiv.org/pdf/2505.23372.pdf` | `D:\WorkSpace\空天大数据及应用课程作业\大作业\data\inbox\fulltext\ARXIV_2505.23372_Bend_Twist_Coupled_Composites_Wing.pdf` |
| `AUTO-ARXIV-11` | `propulsion_energy` | *Thermo-mechanical level-set topology optimization of a load carrying battery pack for electric aircraft* (Guibert et al., UCSD, 2023) | **`T4`** | `https://arxiv.org/pdf/2307.16521.pdf` | `D:\WorkSpace\空天大数据及应用课程作业\大作业\data\inbox\fulltext\ARXIV_2307.16521_Load_Carrying_Battery_Pack_Thermo_Mech.pdf` |
| `AUTO-ARXIV-12` | `propulsion_energy` | *System-level thermal and electrical modeling of battery systems for electric aircraft design* (Kuijpers et al., 2024) | **`T4`** | `https://arxiv.org/pdf/2408.16494.pdf` | `D:\WorkSpace\空天大数据及应用课程作业\大作业\data\inbox\fulltext\ARXIV_2408.16494_Electric_Aircraft_Battery_Thermal_Model.pdf` |
| `AUTO-ARXIV-13` | `propulsion_energy` | *Universal Battery Performance and Degradation Model for Electric Aircraft* (Bills, Sripad, Viswanathan, CMU, 2020) | **`T4`** | `https://arxiv.org/pdf/2008.01527.pdf` | `D:\WorkSpace\空天大数据及应用课程作业\大作业\data\inbox\fulltext\ARXIV_2008.01527_Electric_Aircraft_Battery_Degradation.pdf` |
| `AUTO-ARXIV-14` | `flight_control_nav` | *Incremental Nonlinear Fault-Tolerant Control of a Quadrotor with Complete Loss of Two Opposing Rotors* (Sun, de Visser, Chu, TU Delft, 2020) | **`T4`** | `https://arxiv.org/pdf/2002.07837.pdf` | `D:\WorkSpace\空天大数据及应用课程作业\大作业\data\inbox\fulltext\ARXIV_2002.07837_Quadrotor_INDI_Fault_Tolerant_Control.pdf` |
| `AUTO-ARXIV-15` | `flight_control_nav` | *Quad-cone-rotor: A Novel Tilt Quadrotor with Severe-fault-tolerant Ability* (2021) | **`T4`** | `https://arxiv.org/pdf/2108.08520.pdf` | `D:\WorkSpace\空天大数据及应用课程作业\大作业\data\inbox\fulltext\ARXIV_2108.08520_Tilt_Quadrotor_Fault_Tolerant.pdf` |
| `AUTO-ARXIV-16` | `flight_control_nav` | *Long Distance GNSS-Denied Visual Inertial Navigation for Autonomous Fixed Wing Unmanned Air Vehicles: SO(3) Manifold Filter based on Virtual Vision Sensor* (Gallo & Barrientos, 2023) | **`T4`** | `https://arxiv.org/pdf/2303.03804.pdf` | `D:\WorkSpace\空天大数据及应用课程作业\大作业\data\inbox\fulltext\ARXIV_2303.03804_GNSS_Denied_Visual_Inertial_Navigation_UAV.pdf` |

> *合计核对*：`A1 (1 部行政法规官方 HTML + 4 部专用条件 + 2 部适航程序/标准 + 1 部民航行标 = 8 项)` + `A2 (2 份 NASA PDF + 1 组 NASA Glenn HTML = 3 项)` + `A3 (16 篇 arXiv PDF)` = **27 项公开外部源**，全部经本机魔数校验可直下无死链！

### A4. 六大学科结构化航空工程设计准则与标准 LaTeX 公式卡（6 组共 `>= 120` 张，`T3`）

由 `scripts/build_formula_cards.py` 生成至 `D:\WorkSpace\空天大数据及应用课程作业\大作业\data\curated\aero_engineering_formula_cards.jsonl`（权威源 URI 统一采用 `local://curated/aero_engineering_formula_cards/<CARD_ID>`，并在卡片正文注明经典教材章节）：
- `AUTO-CARD-01`（`overall_design`, `>=20` 张）：电动 Breguet 方程、多阶段任务能量闭合、空机结构质量分数回归、$(W/S)\text{-}(T/W)$ 约束图、尾容量与静稳定裕度；
- `AUTO-CARD-02`（`aerodynamics`, `>=20` 张）：ISA 标准大气、单层与 Leishman 共轴双桨动量理论、BEMT 实度与 $FM$、低雷诺数翼型分离泡、叶尖马赫数激波发散与 FW-H 气动噪声标度律；
- `AUTO-CARD-03`（`structure_materials`, `>=20` 张）：机动/突风 $V\text{-}n$ 包线、限制载荷刚度 vs 极限载荷强度准则、半椭圆升力梁精确挠度闭式公式、CLT 层合板 $[A,B,D]$、Tsai-Wu/Hashin 准则、盒梁扭转与湿热/BVID 许用应变；
- `AUTO-CARD-04`（`propulsion_energy`, `>=20` 张）：无刷电机电压/效率方程、螺旋桨 $C_T, C_P, J, \eta_p$ 相似律、锂电池内阻+Bernardi 可逆熵热方程、双热路绝热温升与三阶段 PCM 相变散热网络；
- `AUTO-CARD-05`（`flight_control_nav`, `>=20` 张）：6-DOF 刚体动力学、混控分配矩阵与单发失效（OEI）六向力矩球可控性充要判据、INDI 增量动态逆、倾转走廊上下界与 ES-EKF 视觉/惯性组合导航；
- `AUTO-CARD-06`（`airworthiness_compliance`, `>=20` 张）：761 号令五类机型充要不等式组（含农用植保执照豁免）、CCAR-92 证件矩阵、SAE ARP4761 失效概率分配、JARUS SORA 风险矩阵与 `GB 42590-2023` 17 项安全检查表。

---

## 3. 清单 B：需人类手动新增精确补料清单（共 38 项，受版权 / 登录墙 / 验证码 / 外网 WAF 限制）

以下 **38 项文献** 由人类下载 PDF 后直接拖入对应 `data\inbox\<子目录>\` 即可由 `ingest.py` 自动识别入库并自动替换同号空壳目录或纯摘要记录。

> **2026-12-06 清单 B 实际入库核查（35/38 已入库，3/38 扫描手册隔离可选）**：
> - **`B1` 标准全文（11/11）**：`MAN-STD-01~11` 全部落盘 `data\inbox\standards\` 并入库（其中 `MAN-STD-01` `GB 42590-2023` 与 `MAN-STD-06` `GB/T 38058-2019` 原件为曲线图无文字层扫描件，已通过 `RapidOCR` 300 DPI + `simsun.ttc` 无损合成双层可检索 PDF 并淘汰旧目录空壳 `STD-GB-C0018` / `STD-GB-C0013`）。
> - **`B2` 政策与规章（5/5）**：`MAN-POL-01~05` 全部落盘 `data\inbox\policies\` 并入库（含 `REG_CCAR-21-R5`）。
> - **`B3` 期刊综述与工程手册（9/12）**：`MAN-LIT-01~09` 全部落盘并完成正文入库/覆盖；`MAN-LIT-10/11/12`（三部经典工程手册扫描件）因原书为整页无文字层扫描件，继续隔离在 `data\inbox\00\_unmatched_or_scan\`，当前仍由 126 张标准 LaTeX 公式卡覆盖对应工程公式需求，保持可选增补状态。
> - **`B4` 发明专利正文（10/10）**：`MAN-PAT-01~10` 全部落盘 `data\inbox\patents_granted\` 并入库；其中 `MAN-PAT-02`（落盘文件对应公开号 `CN112520024A`）与 `MAN-PAT-05`（落盘文件对应公开号 `CN108190000A`）经项目所有者确认保留 `A` 版公开说明书正文用于设计技术参考，并已在 `data/curated/expansion_registry.json` 如实标注版本说明。

### B1. 强制性 / 推荐性国家标准、行业标准与国际适航标准全文（11 项，新增 `MAN-STD-11` EASA SC-VTOL）

| 补料编号 | 所属六大学科 | 文献类型 | 精确全称 / 标准标题 | 精确标准号与发布年份 | 补盲价值说明 | 推荐人类获取途径 | 精确目标存放目录路径与规范文件名 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `MAN-STD-01` | `airworthiness_compliance` | 强制性国家标准（`T2`） | 《民用无人驾驶航空器系统安全要求》 | `GB 42590-2023`（2023发布，2024-06-01实施） | **【最高优必补】** 替换 `STD-GB-C0018` 空壳，补齐 1.33 倍静强度、30%±2% SOC 10m 自由跌落、电子围栏、远程识别等全部 17 章强标正文 | 国家标准全文公开系统 `openstd.samr.gov.cn` 或校园网标准库 | `D:\WorkSpace\空天大数据及应用课程作业\大作业\data\inbox\standards\STD_GB_42590-2023_民用无人驾驶航空器系统安全要求.pdf` |
| `MAN-STD-02` | `airworthiness_compliance` | 强制性国家标准（`T2`） | 《民用无人驾驶航空器系统运行识别规范》 | `GB 46750-2025`（2025-10-31发布） | 替换 `STD-GB-C0027` 空壳，补齐广播式与网络式运行识别报文帧结构、功率与更新率阈值 | `openstd.samr.gov.cn` | `D:\WorkSpace\空天大数据及应用课程作业\大作业\data\inbox\standards\STD_GB_46750-2025_民用无人驾驶航空器系统运行识别规范.pdf` |
| `MAN-STD-03` | `airworthiness_compliance` | 强制性国家标准（`T2`） | 《民用无人驾驶航空器实名登记和激活要求》 | `GB 46761-2025`（2025-10-31发布） | 替换 `STD-GB-C0029` 空壳，补齐实名激活状态机、未激活限飞锁死与 UOM 接口要求 | `openstd.samr.gov.cn` | `D:\WorkSpace\空天大数据及应用课程作业\大作业\data\inbox\standards\STD_GB_46761-2025_民用无人驾驶航空器实名登记和激活要求.pdf` |
| `MAN-STD-04` | `aerodynamics` | 推荐性国家标准（`T3`） | 《民用轻小型无人机系统抗风性要求及试验方法》 | `GB/T 38930-2020`（2020-06-02发布） | 补齐 1~7 级抗风风速阈值、阵风/切变风试验剖面与悬停漂移包线 | `openstd.samr.gov.cn` | `D:\WorkSpace\空天大数据及应用课程作业\大作业\data\inbox\standards\STD_GBT_38930-2020_民用轻小型无人机系统抗风性要求及试验方法.pdf` |
| `MAN-STD-05` | `flight_control_nav` | 推荐性国家标准（`T3`） | 《轻小型多旋翼无人机飞行控制与导航系统通用要求》 | `GB/T 38997-2020`（2020-07-21发布） | 替换 `STD-GB-C0008` 空壳，补齐姿态控制精度、定点悬停误差上限与失联返航指标 | `openstd.samr.gov.cn` | `D:\WorkSpace\空天大数据及应用课程作业\大作业\data\inbox\standards\STD_GBT_38997-2020_轻小型多旋翼无人机飞行控制与导航系统通用要求.pdf` |
| `MAN-STD-06` | `overall_design` | 推荐性国家标准（`T3`） | 《民用多旋翼无人机系统试验方法》 | `GB/T 38058-2019`（2019-10-18发布） | 替换 `STD-GB-C0013` 空壳，补齐平飞速度、升限、续航及高低温湿热振动试验规程 | `openstd.samr.gov.cn` | `D:\WorkSpace\空天大数据及应用课程作业\大作业\data\inbox\standards\STD_GBT_38058-2019_民用多旋翼无人机系统试验方法.pdf` |
| `MAN-STD-07` | `propulsion_energy` | 推荐性国家标准（`T3`） | 《无人驾驶航空器用锂离子电池和电池组规范》 | `GB/T 46460-2025`（2025发布） | 替换 `STD-GB-C0030` 空壳，补齐高倍率放电温升上限、针刺热失控抑制与低气压试验阈值 | `openstd.samr.gov.cn` | `D:\WorkSpace\空天大数据及应用课程作业\大作业\data\inbox\standards\STD_GBT_46460-2025_无人驾驶航空器用锂离子电池和电池组规范.pdf` |
| `MAN-STD-08` | `airworthiness_compliance` | 推荐性国家标准（`T3`） | 《民用无人机可靠性飞行试验要求与方法》 | `GB/T 44717-2024`（2024-09-29发布） | 替换 `STD-GB-C0026` 空壳，补齐 MTBF 统计抽样方案与责任故障判据 | `openstd.samr.gov.cn` | `D:\WorkSpace\空天大数据及应用课程作业\大作业\data\inbox\standards\STD_GBT_44717-2024_民用无人机可靠性飞行试验要求与方法.pdf` |
| `MAN-STD-09` | `overall_design` | 航空行业标准（`T3`） | 《多旋翼无人机系统通用要求》 | `HB 8566-2019` | 补齐航空工业级多旋翼总体结构模态隔离、EMC 与环境严酷度等级 | 高校图书馆万方中外标准库 | `D:\WorkSpace\空天大数据及应用课程作业\大作业\data\inbox\standards\STD_HB_8566-2019_多旋翼无人机系统通用要求.pdf` |
| `MAN-STD-10` | `overall_design` | 民航行业标准（`T3`） | 《城市场景物流电动多旋翼无人驾驶航空器（轻小型）系统技术要求》 | `MH/T 6126-2022` | 补齐城市末端物流货舱锁止、社区噪声限值与紧急备降伞联动规范 | 中国民航局标准库 / 民航出版社 | `D:\WorkSpace\空天大数据及应用课程作业\大作业\data\inbox\standards\STD_MHT_6126-2022_城市场景物流电动多旋翼无人驾驶航空器系统技术要求.pdf` |
| `MAN-STD-11` | `airworthiness_compliance` | 欧洲航空安全局适航标准（`T3`） | *Special Condition for Small-Category VTOL Aircraft (SC-VTOL-01 / Issue 2)* | `EASA SC-VTOL`（因 EASA 站点启用浏览器 WAF 质询拦截脚本直连，转人工浏览器下载） | 补齐国际 eVTOL Basic / Enhanced 分级、$10^{-9}$ 灾难级单点失效防护与多发重构对标标准 | 人类通过普通浏览器打开 `https://www.easa.europa.eu/en/document-library/product-certification-consultations/special-condition-vtol` 点击下载 PDF | `D:\WorkSpace\空天大数据及应用课程作业\大作业\data\inbox\standards\STD_EASA_SC-VTOL-01_Small_Category_VTOL.pdf` |

### B2. 民航适航审定与国家部委低空政策受限文件（5 项，新增 `MAN-POL-05` `SC-21-001`）

| 补料编号 | 所属六大学科 | 文献类型 | 精确全称 / 文件标题 | 精确发文字号与年份 | 补盲价值说明 | 推荐人类获取途径 | 精确目标存放目录路径与规范文件名 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `MAN-POL-01` | `airworthiness_compliance` | 民航适航咨询通告（`T2`） | 《民用无人驾驶航空器系统适航安全评定指南》 | `AC-92-AA-2024-01`（民航适函〔2024〕5号，2024-02-05） | 补齐存量设计定型中大型无人机申请特殊适航证的安全评定检查单与试飞细则 | 中国民航局适航司 / `amos.caac.gov.cn` | `D:\WorkSpace\空天大数据及应用课程作业\大作业\data\inbox\policies\POL_AC-92-AA-2024-01_民用无人驾驶航空器系统适航安全评定指南.pdf` |
| `MAN-POL-02` | `airworthiness_compliance` | 民航适航咨询通告（`T2`） | 《限用类无人驾驶航空器系统适航标准》 | `AC-21-AA-2026-44` | 补齐通用限用类无人机适航技术条款 | `www.caac.gov.cn` 规范性文件专栏 | `D:\WorkSpace\空天大数据及应用课程作业\大作业\data\inbox\policies\POL_AC-21-AA-2026-44_限用类无人驾驶航空器系统适航标准.pdf` |
| `MAN-POL-03` | `airworthiness_compliance` | 交通运输部部门规章（`T1`） | 《民用航空产品和零部件合格审定规定》（第五次修订） | `CCAR-21-R5` | 补齐第 21.17 条专用条件上位母法与 TC/STC/PC/CTSOA 审定规章 | `www.caac.gov.cn` 规章库 | `D:\WorkSpace\空天大数据及应用课程作业\大作业\data\inbox\policies\REG_CCAR-21-R5_民用航空产品和零部件合格审定规定.pdf` |
| `MAN-POL-04` | `overall_design` | 四部委联合路线图（`T3`） | 《通用航空装备创新应用实施方案（2024—2030年）》 | `工信部联重装〔2024〕52号` | 补齐 400Wh/kg 与 500Wh/kg 航空电池及百千瓦级电推进国家里程碑定量指标 | 工信部官网 `www.miit.gov.cn` | `D:\WorkSpace\空天大数据及应用课程作业\大作业\data\inbox\policies\POL_MIIT-2024-52_通用航空装备创新应用实施方案2024-2030.pdf` |
| `MAN-POL-05` | `airworthiness_compliance` | 民航局适航专用条件（`T2`） | 《CH-4B固定翼无人机系统大兴安岭运行场景适航要求专用条件》 | `SC-21-001`（2021-10-20发布） | 补充大型长航时固定翼无人机林业应急场景适航专用条件正文（注：民航局公开目录通知未直接附带该早期单行本直链，需在 AMOS 下载） | 民航局适航审定管理运行系统 `amos.caac.gov.cn` 专用条件库 | `D:\WorkSpace\空天大数据及应用课程作业\大作业\data\inbox\policies\POL_SC-21-001_CH-4B固定翼无人机系统专用条件.pdf` |

### B3. 核心学术期刊全文（7 篇中文顶刊 + 2 篇外文损坏替换件）与经典航空设计手册章节（3 部）（共 12 项）

| 补料编号 | 所属六大学科 | 文献类型 | 精确全称 / 文章或手册章节标题 | 精确 DOI / 期卷年份 / 编著者 | 补盲价值说明 | 推荐人类获取途径 | 精确目标存放目录路径与规范文件名 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `MAN-LIT-01` | `overall_design` | 中文顶刊综述全文（`T4`） | 《电动垂直起降飞行器的技术现状与发展》 | DOI: `10.7527/S1000-6893.2023.29937`；《航空学报》2024 | 补齐全球主流 eVTOL 型号总重、航程、速度、盘载荷与动力参数对比大表 | 中国知网 CNKI 或《航空学报》官网 | `D:\WorkSpace\空天大数据及应用课程作业\大作业\data\inbox\papers\PAPER_ZH_2024_航空学报_电动垂直起降飞行器的技术现状与发展.pdf` |
| `MAN-LIT-02` | `aerodynamics` | 中文核心综述全文（`T4`） | 《无人机动力布局与桨机气动耦合效应研究综述》 | DOI: `10.16615/j.cnki.1674-8190.2025.06.01`；《航空工程进展》2025 | 补齐牵引桨/推进桨/翼尖桨滑流对机翼升阻比增量与尾翼干扰规律 | 中国知网 CNKI | `D:\WorkSpace\空天大数据及应用课程作业\大作业\data\inbox\papers\PAPER_ZH_2025_航空工程进展_无人机动力布局与桨机气动耦合效应研究综述.pdf` |
| `MAN-LIT-03` | `aerodynamics` | 中文顶刊综述全文（`T4`） | 《临近空间太阳能无人机增升减阻技术综述》 | DOI: `10.7527/S1000-6893.2023.29644`；《航空学报》2024 | 补齐低雷诺数层流分离泡控制与高升力翼型族（FX63-137 / S1223）极曲线对比 | 中国知网 CNKI | `D:\WorkSpace\空天大数据及应用课程作业\大作业\data\inbox\papers\PAPER_ZH_2024_航空学报_临近空间太阳能无人机增升减阻技术综述.pdf` |
| `MAN-LIT-04` | `structure_materials` | 中文核心综述全文（`T4`） | 《无人机轻量化：材料—结构—制造融合进展与挑战》 | 《航空工程进展》2025（`expansion_registry.json` 自动绑定该原题名替换摘要） | 补齐碳纤维/芳纶/PMI 泡沫夹芯选材性能表、共固化/RTM 减重比与拓扑优化准则 | 中国知网 CNKI | `D:\WorkSpace\空天大数据及应用课程作业\大作业\data\inbox\papers\PAPER_ZH_2025_航空工程进展_无人机轻量化材料结构制造融合进展与挑战.pdf` |
| `MAN-LIT-05` | `structure_materials` | 中文顶刊综述全文（`T4`） | 《纤维增强复合材料疲劳性能评估与损伤机制研究进展》 | DOI: `10.6052/0459-1879-25-400`；《力学学报》2025 | 补齐复材三阶段疲劳 S-N 寿命模型与刚度退化判据 | 中国知网 CNKI 或《力学学报》官网 | `D:\WorkSpace\空天大数据及应用课程作业\大作业\data\inbox\papers\PAPER_ZH_2025_力学学报_纤维增强复合材料疲劳性能评估与损伤机制研究进展.pdf` |
| `MAN-LIT-06` | `propulsion_energy` | 中文顶刊综述全文（`T4`） | 《电动垂直起降飞行器电驱系统研究进展综述》 | DOI: `10.7527/S1000-6893.2025.32000`；《航空学报》2025 | 补齐航空高功重比（`5~15 kW/kg`）永磁电机、SiC 电调与绕组油冷/风冷极限电流密度 | 中国知网 CNKI | `D:\WorkSpace\空天大数据及应用课程作业\大作业\data\inbox\papers\PAPER_ZH_2025_航空学报_电动垂直起降飞行器电驱系统研究进展综述.pdf` |
| `MAN-LIT-07` | `propulsion_energy` | 中文顶刊综述全文（`T4`） | 《分布式电推进飞机设计技术综述》 | DOI: `10.7527/S1000-6893.2020.24037`；《航空学报》2021 | 补齐 DEP 气动推进耦合增升系数、BLI 收益与混电质量模型 | 中国知网 CNKI | `D:\WorkSpace\空天大数据及应用课程作业\大作业\data\inbox\papers\PAPER_ZH_2021_航空学报_分布式电推进飞机设计技术综述.pdf` |
| `MAN-LIT-08` | `flight_control_nav` | 外文顶刊完好替换件（`T4`） | *A review of UAV autonomous navigation in GPS-denied environments* | DOI: `10.1016/j.robot.2023.104533`；Chang et al., *Robotics and Autonomous Systems*, 2023 | **【必读：直接覆盖替换同名 0 页损坏文件】** 人类下载完好 PDF 后，**必须使用下方完全相同的文件名直接覆盖替换** `data\inbox\fulltext\` 中现有的 0 页损坏件 `PAPER_EN_2023_Chang_...pdf`（请先删除旧损坏件或确认覆盖，**严禁**另存为 `(1)` 副本），从而恢复 VIO/LiDAR-SLAM 精度对比表 | ScienceDirect（校园网订阅） | `D:\WorkSpace\空天大数据及应用课程作业\大作业\data\inbox\fulltext\PAPER_EN_2023_Chang_A_review_of_UAV_autonomous_navigation_in_GPS_denied_environments.pdf` |
| `MAN-LIT-09` | `flight_control_nav` | 外文顶刊文字版替换件（`T4`） | *Review of designs and flight control techniques of hybrid and convertible VTOL UAVs* | DOI: `10.1016/j.ast.2021.107035`；Ducard & Allenspach, *Aerospace Science and Technology*, 2021 | **【无文本扫描件替换】** 替换 25页0字扫描件（`expansion_registry.json` 显式绑定 DOI `10.1016/j.ast.2021.107035`） | ScienceDirect 或 ETH Research Collection | `D:\WorkSpace\空天大数据及应用课程作业\大作业\data\inbox\papers\PAPER_EN_2021_Ducard_Review_of_designs_and_flight_control_techniques_of_hybrid_and_convertible_VTOL_UAVs.pdf` |
| `MAN-LIT-10` | `overall_design` | 权威工程设计手册（`T3`） | 《飞机设计手册 第5册：民用飞机总体设计》核心章节（质量估算、气动布局选型与重心包线章） | 《飞机设计手册》总编委会编，航空工业出版社 | 补齐总体定尺流程、部件重量经验系数与重心包线核算表 | 高校图书馆电子书库（文字版/OCR版 PDF） | `D:\WorkSpace\空天大数据及应用课程作业\大作业\data\inbox\handbooks\HDBK_飞机设计手册第5册_总体设计核心章节.pdf` |
| `MAN-LIT-11` | `structure_materials` | 权威工程设计手册（`T3`） | 《飞机设计手册 第10册：复合材料结构设计》核心章节（层合板铺层准则、机翼盒段与胶螺连接设计章） | 《飞机设计手册》总编委会编，航空工业出版社 | 补齐碳纤维对称均衡铺层 10% 法则、翼梁腹板铺层与连接边距工程规范 | 高校图书馆电子书库 | `D:\WorkSpace\空天大数据及应用课程作业\大作业\data\inbox\handbooks\HDBK_飞机设计手册第10册_复合材料结构设计核心章节.pdf` |
| `MAN-LIT-12` | `structure_materials` | 权威工程材料手册（`T3`） | 《中国航空材料手册（第2版）第6卷：复合材料》核心章节（T300/T700/T800 碳纤维环氧预浸料力学许用值表） | 中国航空材料手册编辑委员会编，中国标准出版社 | 补齐国产碳纤维预浸料模量与拉压剪许用强度表 | 高校图书馆标准与手册库 | `D:\WorkSpace\空天大数据及应用课程作业\大作业\data\inbox\handbooks\HDBK_中国航空材料手册第6卷_碳纤维复合材料许用值表.pdf` |

### B4. 经实质审查授权的高价值中国发明专利说明书全文（`CN...B`，10 项，闭环 `RT-R2-P2-01` 著录核准）

| 补料编号 | 所属六大学科 | 文献类型 | 精确专利名称 | 精确授权公告号、专利权人与核准日期 | 补盲价值说明 | 推荐人类获取途径 | 精确目标存放目录路径与规范文件名 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `MAN-PAT-01` | `overall_design` | 授权发明专利全文（`T4`） | 《一种复合翼无人机》 | `CN106394856B`（北京星网船电科技有限公司，2019-07-02 授权公告） | 补齐翼身融合中央 S 形翼型负扭转角分布与碳纤维快拆结构实施例 | CNIPA `pss-system.cponline.cnipa.gov.cn` 或 Google Patents | `D:\WorkSpace\空天大数据及应用课程作业\大作业\data\inbox\patents_granted\PAT_CN106394856B_一种复合翼无人机.pdf` |
| `MAN-PAT-02` | `overall_design` | 授权发明专利全文（`T4`；经Owner批准采用 `CN112520024A` 公开文本入库） | 《一种倾转翼无人机》 | `CN112520024B`（杭州巨泳科技有限公司，2025-02-11 授权公告；本地PDF对应同案公开文本 `CN112520024A`） | 补齐倾转短舱四连杆旋转机构运动学尺寸与弹簧减振刚度参数 | CNIPA 专利检索系统 | `D:\WorkSpace\空天大数据及应用课程作业\大作业\data\inbox\patents_granted\PAT_CN112520024B_一种倾转翼无人机.pdf` |
| `MAN-PAT-03` | `aerodynamics` | 授权发明专利全文（`T4`） | 《一种气动复合控制的无尾飞翼布局无人机及其控制方法》 | `CN111470032B`（中国航天空气动力技术研究院，2022-04-22 授权公告） | 补齐无尾飞翼后缘喷气狭缝无舵面三轴力矩控制耦合方程 | CNIPA 或 Google Patents | `D:\WorkSpace\空天大数据及应用课程作业\大作业\data\inbox\patents_granted\PAT_CN111470032B_一种气动复合控制的无尾飞翼布局无人机及其控制方法.pdf` |
| `MAN-PAT-04` | `aerodynamics` | 授权发明专利全文（`T4`） | 《一种低噪声无人机旋翼/螺旋桨》 | `CN105620727B`（中国科学院合肥物质科学研究院，2018-03-20 授权公告） | 补齐仿生锯齿与展向弦长扭转旋翼声压级（dBA）实测降噪量实施例 | CNIPA 或 Google Patents | `D:\WorkSpace\空天大数据及应用课程作业\大作业\data\inbox\patents_granted\PAT_CN105620727B_一种低噪声无人机旋翼螺旋桨.pdf` |
| `MAN-PAT-05` | `structure_materials` | 授权发明专利全文（`T4`；经Owner批准采用 `CN108190000A` 公开文本入库） | 《碳纤维复合材料无人机多墙式机翼》 | `CN108190000B`（江苏恒神股份有限公司，2024-04-05 授权公告；本地PDF对应同案公开文本 `CN108190000A`） | 补齐碳纤维多墙式机翼盒段铺层序列、RTM 固化工艺曲线与翼根金属接头胶螺连接参数 | CNIPA 或 Google Patents | `D:\WorkSpace\空天大数据及应用课程作业\大作业\data\inbox\patents_granted\PAT_CN108190000B_碳纤维复合材料无人机多墙式机翼.pdf` |
| `MAN-PAT-06` | `propulsion_energy` | 授权发明专利全文（`T4`） | 《无人机电机和螺旋桨的组合测试方法、装置及介质》 | `CN115583363B`（南昌三瑞智能科技有限公司，2024-04-12 授权公告） | 补齐电机-电调-变螺距螺旋桨风洞拉力台架测试规程与力效（g/W）优选判据 | CNIPA 专利检索系统 | `D:\WorkSpace\空天大数据及应用课程作业\大作业\data\inbox\patents_granted\PAT_CN115583363B_无人机电机和螺旋桨的组合测试方法装置及介质.pdf` |
| `MAN-PAT-07` | `propulsion_energy` | 授权发明专利全文（`T4`） | 《一种用于无人机燃料电池的散热系统》 | `CN112421071B`（**中国科学院广州能源研究所**，授权发明专利） | 补齐机载能源吸热单元-传热通路-金属机体蒙皮耦合对流换热强化结构设计 | CNIPA 或 Google Patents (`CN112421071B`) | `D:\WorkSpace\空天大数据及应用课程作业\大作业\data\inbox\patents_granted\PAT_CN112421071B_一种用于无人机燃料电池的散热系统.pdf` |
| `MAN-PAT-08` | `flight_control_nav` | 授权发明专利全文（`T4`） | 《一种考虑状态约束的倾转旋翼无人机过渡段固定时间控制方法》 | `CN120066112B`（河海大学，2025-07-25 授权公告） | 补齐倾转旋翼纵向切换非线性方程、倾转走廊计算式与障碍李雅普诺夫控制器增益 | CNIPA 专利检索系统 | `D:\WorkSpace\空天大数据及应用课程作业\大作业\data\inbox\patents_granted\PAT_CN120066112B_一种考虑状态约束的倾转旋翼无人机过渡段固定时间控制方法.pdf` |
| `MAN-PAT-09` | `flight_control_nav` | 授权发明专利全文（`T4`） | 《一种无人机故障检测及冗余控制方法及系统》 | `CN115610680B`（航天时代飞鹏有限公司，2023-01-17 申请公布，**2024-10-11 授权公告**） | 补齐执行器故障残差检测阈值公式与伪逆控制分配重构矩阵完整推导 | CNIPA 专利检索系统 | `D:\WorkSpace\空天大数据及应用课程作业\大作业\data\inbox\patents_granted\PAT_CN115610680B_一种无人机故障检测及冗余控制方法及系统.pdf` |
| `MAN-PAT-10` | `airworthiness_compliance` | 授权发明专利全文（`T4`） | 《一种无人机系统安全能力等级检验及围栏管理系统及方法》 | `CN110589018B`（中国民航科学技术研究院，2019-12-20 申请公布，**2021-02-26 授权公告**） | 补齐民航航科院无人机安全能力分级量化检验指标与动态电子围栏缓冲区公式 | CNIPA 或 Google Patents | `D:\WorkSpace\空天大数据及应用课程作业\大作业\data\inbox\patents_granted\PAT_CN110589018B_一种无人机系统安全能力等级检验及围栏管理系统及方法.pdf` |

---

## 4. 统一目录契约与 `expansion_registry.json` 免手工填表自动入库规范（闭环 `RT-R2-P1-02`）

所有路径在主架构方案第 2.2 节与本清单中 **100% 一一对齐**：

```text
D:\WorkSpace\空天大数据及应用课程作业\大作业\data\
├── raw\
│   ├── gov\                      # reg_761.html(新抓全63条)、CCAR_92_2024.html(全189条)、6份政策案例HTML
│   ├── caac_sc\                  # [Executor 自动下载] SC-21-002/003/004/006(双docx) 4部专用条件 + AP-21-AA-2022-71 + AC-92-AA-2024-02
│   ├── nasa\                     # [Executor 自动下载] NASA 2018/2021 UAM基准构型报告 + bga_html/ 气动原理页
│   └── px4_zh\                   # 既有 PX4 中文飞控文档缓存（解除 [:5] 截断，严格限定飞控/动力学科）
├── curated\
│   ├── expansion_registry.json               # 统一机器可读文件/前缀->(discipline, doc_type, authority_tier, canonical_code, source_url)注册表
│   └── aero_engineering_formula_cards.jsonl  # [Executor 结构化编纂] 六大学科 >=120 张标准 LaTeX 公式与准则卡
└── inbox\
    ├── retrieval_manifest.csv    # 既有 114 条专利与综述元数据清单
    ├── RETRIEVAL_NOTES.md        # 既有首轮检索执行说明
    ├── fulltext\                 # 11篇完好唯一既有OA综述 + [Executor 自动下载] 16篇arXiv论文PDF + MAN-LIT-08覆盖修复件
    ├── standards\                # [AUTO-AIRW-07 MH/T 1069 + 人类拖入 MAN-STD-01~11] 国标/行标/EASA SC-VTOL全文
    ├── policies\                 # [人类拖入 MAN-POL-01~05] CCAR-21-R5、AC-92-AA-2024-01、SC-21-001、四部委方案
    ├── papers\                   # [人类拖入 MAN-LIT-01~07, 09] 中文顶刊综述全文及 Ducard 2021 文字版替换件
    ├── handbooks\                # [人类拖入 MAN-LIT-10~12] 《飞机设计手册》《中国航空材料手册》核心章节
    └── patents_granted\          # [人类拖入 MAN-PAT-01~10] 经实质审查授权发明专利说明书全文 (PAT_CN*B_*.pdf)
```

### 归一化消重与热升级替换规则
1. **标准号去分隔符归一化消重**：以 `norm_std = re.sub(r"[\s/_—:：.-]+", "", code).upper()` 为唯一主键（例如文件名 `STD_GBT_38997-2020_...` 与存量空壳 `GB/T38997-2020` 均归一化为 `"GBT389972020"`），一旦 `standards/` 存在全文，自动 100% 淘汰同键 `standard_catalog_meta` 空壳记录！
2. **论文与专利精确升级替换**：`expansion_registry.json` 将 `MAN-LIT-01~09` 与 `MAN-PAT-01~10` 的规范文件名直接映射至对应的 DOI、专利号与 `retrieval_manifest.csv` 原始条目 ID；同时对未知增量论文采用去标点/去空格小写题名归一化 `re.sub(r"[\W_]+", "", title).lower()` 匹配，确保 `MAN-LIT-04`（去冒号破折号文件名）与 `MAN-LIT-09` 100% 自动升级替换原有的纯摘要切片！

---

## 5. 扩展后六大专业知识库规模与红队门禁达标总览

| 六大核心工程学科 `discipline` | 重构前有效纯净切片 | Stage 2（存量无损修复 + 清单 A 自动入库）实测切片 | 叠加清单 B（35/38 实测入库 + 目录/`[n]` 清洗后）实测切片 | Gate 2 / Phase B 核心硬指标锁定状态 |
| :--- | ---: | ---: | ---: | :--- |
| **`overall_design`** | `0` | **498 条** | **652 条** | 独立总体学科建制，`>=20` 张定尺公式卡 + NASA UAM 报告 + arXiv/中文 MDO 全文 + `HB 8566` / `MH/T 6126` / `GB/T 38058` |
| **`aerodynamics`** | `~18 条` | **287 条** | **347 条** | NASA Glenn 翼型升力恢复 + `>=20` 张旋翼/低雷诺数公式卡 + `GB/T 38930` 抗风标准 + 中英文气动与降噪全文 |
| **`structure_materials`** | **`0 条`** | **384 条** | **441 条** | 100% 清除接线/MAVLink 假复材，`>=20` 张层合板/盒梁准则卡 + 复材疲劳/轻量化核心综述与结构专利全文 |
| **`propulsion_energy`** | `~25 条` | **576 条** | **686 条** | `>=20` 张电机配桨/双热路/PCM 公式卡 + `GB/T 46460-2025` 电池标准 + DEP/电驱热管理全文 |
| **`flight_control_nav`** | `~140 条` | **851 条** | **1,108 条** | `>=20` 张 OEI 力矩球/INDI/倾转走廊/VIO 公式卡 + `GB/T 38997-2020` + Ducard/Chang 替换全文与飞控专利（技术正文 `1,107` + 目录 `1`） |
| **`airworthiness_compliance`** | `~81 条` | **827 条** | **1,158 条** | **761 号令全 63 条 + CCAR-92 全 189 条 + CCAR-21-R5 + `SC-21-001/002/003/004/006` + `GB 42590/46750/46761` + `EASA SC-VTOL`（技术正文 `1,136` + 目录 `22`）** |
| **全库合计** | **695 条（掺水残缺）** | **3,423 条** | **4,392 条**（176 唯一源，中文 `1,964` / `44.72%`，英文 `2,428`） | **专用条件/适航文件完备、LaTeX 公式卡 `126` 张（超 `>=120`）、`section` `[n]` 噪声 `0`、PUA 乱码 `0`、CAAC 页眉噪声 `0`、PX4 刷机/焊接噪声 `0`** |

---

## 6. v2.1 Gate 2 R1 语料治理与模型权重完整性增补修订清单

为配合主架构方案第七章（v2.1）完成 Gate 2 Round 2 终审闭环，`[Executor]` 在重建知识库与索引前必须一并执行以下 6 项精确净化与校验：

1. **前置模型权重完整性补全（极关键）**：确认 `D:\WorkSpace\空天大数据及应用课程作业\大作业\models\bge-m3\sparse_linear.pt` 已下载落盘（官方标准字节数 `3,516 bytes`，SHA-256 `45c93804d2142b8f6d7ec6914ae23a1eee9c6a1d27d83d908a20d2afb3595ad9`），随后重新执行 `scripts/ingest_kb.py` 以使用真实训练的 BGE-M3 稀疏线性头重建 `LanceDB` 的 `sparse_json` 列（彻底消除此前因缺少 `sparse_linear.pt` 引发的随机权重与枢纽霸榜）。
2. **民航局专用条件/程序 PDF 页码页眉剥离**：在 `ingest_caac_special_conditions_and_airworthiness()` 中清除 `第 X 页 / 共 Y 页` 与 `第X 页共Y 页` 页眉页脚残余（归零 `SC-21-002-C0001` 与 `AP-21-AA-2022-71` 4 处页码噪声）。
3. **专利法律状态后缀优先与 `patents_granted/` `U` 映射修复**：`_classify_patent_status_and_tier()` 按专利号后缀（`B/A/U/Y`）优先判定，`CN110513217A` 修正回 `pending_application_A`（不再因备注提及另案实用新型而被误判为 `utility_model_U`）；`ingest_inbox_supplement_dirs()` 补齐 `U/Y -> utility_model_U (T5)` 并尊重注册表 `legal_status`。
4. **PX4 刷机/编译/焊接/调试噪声精确过滤**：从 `propulsion_energy` 与 `flight_control_nav` 彻底剔除残余 ~24 片 `Bootloader Flashing/更新`、`make px4_fmu`、`st-flash write`、`canbootloader`、`Debugging with GDB`、`Sampling Profiler`、硬件接线/焊接与非电推 DroneCAN 外设（RTK GPS/灯光）噪声，同时严格保留电调校准（`C0233`）、罗盘补偿（`C0008`）、飞行终止（`C0025`）、飞控减振（`C0067`）、着陆检测（`C0030`）与 VTOL 构型（`C0104`）等核心工程文档。
5. **注册表字段激活与语言判定修复**：`ingest.py` 正式读取 `expansion_registry.json` 的 `prefix_rules`、`gb_catalog_fixes`、`disposition` 与 `legal_status` 并清理死字段；修复 `ingest.py:L2619` manifest 硬编码 `"language": "zh"` 问题，改为基于实际文本动态检测；`AUTO-NASA-03` 确保磁盘 HTML 文件数与注册表条目 100% 一致。
6. **人类补料覆盖警示与全仓 SHA-256 收口**：`MAN-LIT-08` 明确要求人类下载完好 PDF 后**直接覆盖替换** `data\inbox\fulltext\` 下同名 0 页损坏件（严禁另存副本）；`[Executor]` 完工后须输出 `data\deliverables_sha256.json` 锁定全仓核心交付物哈希。
