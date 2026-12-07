# 低空飞行器设计领域智能问答与多智能体评测系统

《空天大数据及应用》课程大作业项目——**基于大语言模型的低空飞行器设计领域智能问答 Agent 设计**。

## 一、 核心架构特性

1. **高信噪比中文主导多源异构知识库（680+ 条精品切片，中文占比 > 80%）**
   - **法规与适航规章全文**：按 `章 → 节 → 第X条` 树状切分《无人驾驶航空器飞行管理暂行条例》（国务院令第761号）与《民用无人驾驶航空器运行安全管理规则》（CCAR-92部）核心设计/适航/运行风险条款，配套结构化国家标准目录元数据（区分 `GB` 强制性与 `GB/T` 推荐性标准及条文边界）。
   - **产业应用案例与赛事技术细则**：解析公开低空物流、应急救援、空地协同挑战赛任务书与政府公开典型应用场景，保留完整 Markdown 性能指标表格。
   - **专利、综述与双语工程技术文档**：覆盖中国发明专利主权项、核心期刊中文综述、PX4 官方中文构型/减振/电池/飞控文档及 NASA/ArduPilot/MAVLink 精选英文规范（100% 剥离学术 PDF 文末参考文献噪声）。

2. **零额外显存三路混合检索与精排（`LanceDB` + `BAAI/bge-m3`）**
   - 每个切片在编码侧注入 `[类别 | 标题 | 文号/编号 | 章节]` 上下文前缀（`max_length=2048`）。
   - 采用嵌入式无锁列式库 `LanceDB` 支持**多进程并发只读访问**（网页演示与基准评测可同时运行，无文件锁冲突）与前置 SQL 元数据过滤（Pre-filtering）。
   - 复用单模型 `BAAI/bge-m3` 完成 **Dense 稠密向量 + Learned Sparse 学习型稀疏权重** 混合召回（严格剔除零分无关项），并通过 **ColBERT 多向量细粒度交互** 二阶段重排输出 Top-6 证据。

3. **受控双模式对比：基础线性 RAG vs. `LangGraph` 自适应闭环多智能体**
   - **模式 A（`basic_rag`）**：原问题经 BGE-M3 三路混合精排取 Top-6 证据，单次生成带 `[Chunk_ID]` 回答。
   - **模式 B（`multi_agent`）**：基于 `LangGraph` 编排五步闭环状态机——`Planner & Router`（复杂度识别 + 1~3 正交子查询 + 类别路由 + 中英双语术语扩展）→ `Quota Hybrid Retriever`（每子问题保底配额合并，消除跨学科证据饥饿与幽灵编号）→ `Corrective Supplement`（低置信子查询自动放宽过滤条件补检 1 轮）→ `Cross-Domain Synthesizer` → `Grounded Verifier`（句级引用、标准号与定量数值原文核验及按需单次修正）。

4. **本机 CUDA 模型与 DeepSeek API 双后端无缝切换**
   - 日常开发与全量评测默认连接本机 8k 上下文 `Qwen3-8B` 服务（`http://127.0.0.1:8080/v1`）。
   - 现场交付演示支持通过环境变量 `DEEPSEEK_API_KEY` 或网页顶部工具栏一键切换至 **DeepSeek API**（`deepseek-chat` / `deepseek-reasoner`），无需重启服务。

5. **60 题四层难度黄金评测集与全自动双层量化评估**
   - 覆盖 **L1 单跳精确条款查询（15 题）**、**L2 多约束设计选型（15 题）**、**L3 跨源/跨语种多跳综合论证（20 题）** 与 **L4 知识库盲区抗幻觉拒答（10 题）**。
   - 一键输出 `Hit@6`、`Recall@6`、多跳全命中率、`MRR`、关键要点准确率、原子事实忠实度、句级引用精确率、盲区诚实拒答率、延迟/Token 代价及人工盲审抽检一致性（`Cohen's κ`）。

---

## 二、 快速运行指南

### 1. 激活环境与构建知识库索引

```powershell
conda activate lowaltitude-agent
python scripts/ingest_kb.py
```

### 2. 启动推理后端（二选一或同时就绪）

- **方式 A：本机 RTX 4060 Ti / Linux L40 本地模型服务（默认）**
  ```powershell
  python scripts/run_llm.py
  ```
- **方式 B：最终交付演示连接 DeepSeek API**
  ```powershell
  $env:DEEPSEEK_API_KEY = "sk-..."
  $env:LOWALT_LLM_PROVIDER = "deepseek"
  ```
  （亦可在启动网页后直接在页面右上角切换为 `DeepSeek API` 并填入 Key。）

### 3. 启动交互问答与评测看板网页

```powershell
python scripts/run_app.py
```
浏览器访问 `http://127.0.0.1:8000`，支持单模式问答、**同题双模式并排对照运行**、LangGraph 轨迹透视及 60 题评测看板。

### 4. 运行 60 题双模式基准对比实验与工程自检

```powershell
# 默认使用本机模型完成生成与裁判评估（可与网页服务同时运行）
python scripts/run_eval.py

# 可选：切换 DeepSeek API 作为独立裁判或生成后端
python scripts/run_eval.py --judge-provider deepseek

# 运行语法、单元测试与知识库质量校验
powershell -ExecutionPolicy Bypass -File scripts/check.ps1
```
