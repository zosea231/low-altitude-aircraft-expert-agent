# 低空飞行器设计领域专家智能体架构重构方案（v2.1）

> **文档版本**：v2.1（Gate 2 R1 现场活体终审根因审计与精确工程修复版 —— 延续 R1+R2 22/22 闭环基线，新增 **第七章** 100% 穿透闭环红队 Gate 2 R1 检出的 **1 项 P0 致命缺陷、5 项 P1 严重缺陷（含实测额外捕获的 `models/bge-m3/sparse_linear.pt` 缺失底层根因）及全部关键 P2 工程打磨项**）  
> **适用仓库**：`D:\WorkSpace\空天大数据及应用课程作业\大作业`  
> **硬件硬边界**：单机 **NVIDIA GeForce RTX 4060 Ti 16GB GDDR6（16,380 MiB，Windows 11 WDDM）**（Gate 2 R1 实测峰值 `12,766 MiB <= 14,844 MiB`，继续严格锁定）  
> **北极星目标**：在本机 16GB 显存硬约束下构建真正服务**总体设计、空气动力学、结构与复合材料、电推进与热管理、飞行控制与导航、适航与法规合规**六大专业工程师的**可定量校核、参数零丢弃、知效力边界、能多轮澄清、零幻觉溯源**实战级低空飞行器设计专家智能体。

---

## 0. 本机施工环境规范与踩坑防御红线（`[Executor]` 必守契约，闭环 `RT-R1-P2-01`, `RT-R2-P1-03`）

在执行本方案任何代码重构、语料治理与评测脚本前，`[Executor]` 必须严格遵守以下本机运行环境铁律：

1. **目录与历史资产保护边界**：
   - Git 仓库根目录：`D:\WorkSpace\空天大数据及应用课程作业`；项目工程根目录：`D:\WorkSpace\空天大数据及应用课程作业\大作业`。
   - **严禁删除 `scripts/_bench_part1.py`**（被历史脚本 `scripts/build_benchmark.py` 导入依赖）；新建脱拐杖评测集与盲测集一律使用独立脚本 `scripts/build_clean_benchmarks.py` 与新文件名落盘。
   - **密钥安全与 `.gitignore` 红线**：严禁在日志、测试输出、评测报告或异常栈中读取、打印或回显 `.env` 中的任何 API Key 明文（如 `DEEPSEEK_API_KEY`）；确保 `大作业/.gitignore` 包含 `.env`，仅提交无敏感值的 `大作业/.env.example`。
2. **唯一指定 Python 运行时与真实依赖核准（闭环 `RT-R2-P1-03`）**：
   - 唯一解释器路径：`C:\Users\26679\anaconda3\envs\lowaltitude-agent\python.exe`。
   - **本机依赖真实状态与 Stage 1 首步补齐契约**：
     - 已实装核心包：`Python 3.11`、`torch==2.6.0+cu124`、`lancedb==0.41.0`、`FlagEmbedding==1.3.5`、`scipy==1.17.1`、`pymupdf`（`fitz`，坐标块与 `find_tables()` 已就绪）、`httpx==0.28.1`、`fastapi==0.115.12`、`pydantic==2.14.3`、`beautifulsoup4==4.13.3`；
     - **尚未安装且需在 Stage 1 第一步补装的包**：当前环境中**未安装** `pymupdf4llm`、`pytest` 与 `python-docx`。Stage 1 首步必须执行：
       ```powershell
       & "C:\Users\26679\anaconda3\envs\lowaltitude-agent\python.exe" -m pip install "pytest>=8.0.0" "python-docx>=1.1.0"
       ```
       同步更新 `environment.yml`（显式补入 `scipy>=1.13.0`、`httpx>=0.27.0`、`pytest>=8.0.0`、`python-docx>=1.1.0`），并将 `AGENTS.md:L13` 失实的“基于 `PyMuPDF4LLM`”修正为真实工具链描述：“基于 `PyMuPDF (fitz)` 坐标版面分析 + `find_tables()` 原生 Markdown 表格提取 + 标准库 `zipfile/ElementTree` 与 `python-docx` 双保险官方 `.docx` 附件解析”（在 `ingest.py` 中同时内置纯标准库 `zipfile + xml.etree.ElementTree` 的 `.docx` 段落与表格提取器，即使离线环境未装 `python-docx` 亦 100% 零依赖解析 `AE200-100` 专用条件 `.docx`！）。
3. **本机代理智能分流与 UTF-8 编码防御（闭环 `RT-R2-P0-01` 下载路由）**：
   - 本机开启了系统代理 `127.0.0.1:7897`：
     - 访问本机服务（`http://127.0.0.1:8080`、`http://127.0.0.1:8000`）**必须**强制 `httpx.Client(trust_env=False)` 或 PowerShell `Invoke-WebRequest -NoProxy`；
     - 外部语料抓取必须采用**域名智能分流 + 双路互换回退**：访问国内政务网（`*.gov.cn`、`*.caac.gov.cn`、`*.mot.gov.cn`）默认**首选 `trust_env=False` 直连**（避开境外代理节点被政务防火墙阻断或慢速绕行）；访问国际学术源（`arxiv.org`、`*.nasa.gov`）默认**首选 `trust_env=True` 走系统代理**；任一通道连接失败、超时或文件魔数校验不通过时，自动切换另一通道重试！
   - PowerShell 内执行任何 Python 单行命令或脚本，文件/命令头部**必须**包含：
     ```python
     import sys
     sys.stdout.reconfigure(encoding="utf-8", errors="replace")
     sys.stderr.reconfigure(encoding="utf-8", errors="replace")
     ```
   - PowerShell 命令行严禁使用 Bash 风格 `<<` / `<<<` heredoc。

---

## 1. RTX 4060 Ti 16GB 显存精算账本与自适应推理优化架构

### 1.1 本机模型资产与硬件基线实测盘点

经本机实地核查（`nvidia-smi` 及 `koboldcpp-oldpc-v1.124.2.exe --help` 参数表审计），当前硬件与本地权重真实参数如下：

| 资产类别 | 本机真实路径 | 磁盘精确体积 | 实测规格与 CLI 真实支持参数 |
| :--- | :--- | ---: | :--- |
| **GPU 硬件** | `NVIDIA GeForce RTX 4060 Ti` (WDDM, CUDA) | **16,380 MiB** 总显存 | Ada Lovelace AD106，128-bit 位宽，288 GB/s 带宽 |
| **本地生成 LLM** | `C:\Users\26679\.cache\lowalt-qa\models\qwen3-8b-gguf\Qwen_Qwen3-8B-Q4_K_M.gguf` | **4,794.87 MiB** (4.682 GiB) | 36 层，$d_{\text{model}}=4096$，GQA（32 Q / 8 KV Heads，$d_{\text{head}}=128$），原生支持 `/think` 与 `/no_think` 软切换 |
| **本机现有推理运行时** | `C:\Users\26679\.cache\lowalt-qa\runtime\koboldcpp-oldpc-v1.124.2.exe`（兼容可选 `llama-server.exe`） | **458.18 MiB** | 经 `--help` 实测原生支持：`--usecuda`、`--gpulayers 99`、`--contextsize 16384`、**`--quantkv q8_0`**、**`--jinjathink default`**、`--jinja`（FlashAttention 默认启用，且兼容 `--flashattention`） |
| **检索与精排模型** | `D:\WorkSpace\空天大数据及应用课程作业\大作业\models\bge-m3\pytorch_model.bin` | **2,165.93 MiB**（目录共 2,210.21 MiB） | `BAAI/bge-m3`（`BGEM3FlagModel(use_fp16=True)` 加载后显存权重 **~1,083 MiB**，单模型合一提供 Dense + Learned Sparse + ColBERT 细粒度精排） |
| **Windows 桌面基线** | Explorer / WebView2 / Edge / Orca / Weixin 等 WDDM `C+G` 进程 | 实测空闲态 **2,200 ~ 3,651 MiB** | Windows WDDM 下必须预留充足桌面合成与驱动缓冲区，杜绝触发 PCIe 共享系统内存降速 |

> **关键架构决策（单实例 `BGE-M3` 合一复用）**：`BAAI/bge-m3` 原生内置 1024 维 Dense、Lexical Sparse 与 **ColBERT 多向量细粒度精排器（`compute_score`）**。采用单例 FP16 `BGE-M3`（配 `threading.Lock` 与 `torch.inference_mode()`）同时承担混合召回与 Stage-2 精排，省去独立 Reranker 约 `1.5 GiB` 显存开销，并将 KoboldCpp 开启 `--quantkv q8_0 --contextsize 16384`，使本机直接获得满血 **16k 上下文窗口**！

### 1.2 KV Cache 物理核算与 16,380 MiB 并发驻留精算账本

对 `Qwen3-8B`（$N_{\text{layers}}=36,\ N_{\text{kv}}=8,\ d_{\text{head}}=128$），单并发槽位 KV Cache 显存精确计算式为：

$$\text{VRAM}_{\text{KV}}(L_{\text{ctx}}, b_{\text{bytes}}) = 2 \times N_{\text{layers}} \times N_{\text{kv}} \times d_{\text{head}} \times L_{\text{ctx}} \times b_{\text{bytes}} = 73,728 \times L_{\text{ctx}} \times b_{\text{bytes}}\ (\text{Bytes})$$

- **Q8_0 量化 KV（$b \approx 1.0625$ Bytes，本机 `koboldcpp --quantkv q8_0 --contextsize 16384` 默认生产档）**：**16,384 上下文仅占 `1,224.0 MiB`（`1.195 GiB`）**！
- **FP16 KV（$b=2$ Bytes，回退档）**：`12,288` 上下文 = **1,728.0 MiB**；`16,384` 上下文 = **2,304.0 MiB**。

#### RTX 4060 Ti（16,380 MiB）全组件并发驻留显存预算表

| 显存驻留模块 | 默认生产档（16k `Q8_0` KV / 本机 KoboldCpp & `llama-server` 通用） | FP16 稳态档（12k FP16 KV） | 极限满载档（16k FP16 KV + 可选独立 Reranker） | 管控机制与防溢出硬措施 |
| :--- | ---: | ---: | ---: | :--- |
| `Qwen3-8B-Q4_K_M.gguf` 全层权重 (`gpulayers=99`) | 4,860 MiB | 4,860 MiB | 4,860 MiB | 36/36 层全驻留 VRAM，禁止层溢出至 CPU |
| LLM KV Cache 上下文窗口 | **1,224 MiB** (`16,384` Q8_0) | 1,728 MiB (`12,288` FP16) | 2,304 MiB (`16,384` FP16) | KoboldCpp `--quantkv q8_0 --contextsize 16384`（`llama-server` `-c 16384 -np 1 -ctk q8_0 -ctv q8_0`） |
| CUDA Compute Buffer + FlashAttention + cuBLAS | 610 MiB | 640 MiB | 680 MiB | FlashAttention 开启消除 $O(L^2)$ 注意力显存爆炸 |
| `BAAI/bge-m3` 常驻权重 (`use_fp16=True`) | 1,120 MiB | 1,120 MiB | 1,120 MiB | 单例常驻，禁止每次请求重复实例化 |
| `BGE-M3` 编码/精排瞬态激活峰值 | 680 MiB | 680 MiB | 680 MiB | `batch_size=16, max_passage_length=1024` + `torch.inference_mode()` |
| 可选独立 `bge-reranker-v2-m3` (FP16) | 0 MiB（复用 ColBERT） | 0 MiB（复用 ColBERT） | 1,450 MiB（可选挂载） | 默认不挂载，省下显存保障长思考稳定运行 |
| **AI 工作负载峰值小计** | **8,494 MiB (8.29 GiB)** | **9,028 MiB (8.82 GiB)** | **11,094 MiB (10.83 GiB)** | **远低于 `14,844 MiB (14.50 GiB)` 预算红线** |
| **Windows 11 WDDM + 桌面常驻进程预留** | **>= 2,560 MiB**（实测兼容 3,651 MiB） | **>= 2,560 MiB** | **>= 2,560 MiB** | 硬性保证 WDDM 预留 `>= 1,536 MiB (1.5 GB)` |
| **整卡总峰值（含当前 3,651 MiB 桌面实测负载）** | **12,145 MiB (11.86 GiB)** | **12,679 MiB (12.38 GiB)** | **14,745 MiB (14.40 GiB)** | **严格 `<= 14,844 MiB (14.50 GiB)`，默认档净空达 `4.13 GiB`** |

### 1.3 解除思考阉割与 JSON 防截断：三级自适应思考预算机制（闭环 `RT-R1-P0-05`, `RT-R2-P1-03`）

1. **`scripts/run_llm.py` 精确启动参数重构（对齐本机 `koboldcpp-oldpc-v1.124.2.exe` 真实参数表）**：
   - 将默认 `--context-size` 提升至 `16384`；
   - **KoboldCpp 分支**：将原 `scripts/run_llm.py:L100-111` 中的 `"--jinjathink", "false"` 修正为 **`"--jinjathink", "default"`**，并新增 **`"--quantkv", "q8_0"`**：
     ```python
     command = [
         str(binary),
         "--model", str(model_path),
         "--usecuda",
         "--gpulayers", str(args.gpu_layers),
         "--contextsize", str(args.context_size),  # 默认 16384
         "--quantkv", "q8_0",
         "--flashattention",
         "--host", args.host,
         "--port", str(args.port),
         "--jinja",
         "--jinjathink", "default",                # 允许请求级 /think 与 /no_think 动态软切换！
     ]
     ```
   - **`llama-server` 分支**：`["-m", str(model_path), "-ngl", str(args.gpu_layers), "-c", str(args.context_size), "-np", "1", "-ctk", "q8_0", "-ctv", "q8_0", "--host", args.host, "--port", str(args.port), "--jinja", "--reasoning-format", "deepseek", "--flash-attn"]`。

2. **`src/lowalt_qa/llm.py` 三级自适应思考预算与 `complete_json` 双保险防截断**：
   - 定义 `ThinkingMode = Literal["off", "light", "deep"]`：
     - `"off"`（用于 `RequirementGate` 槽位解析、L1 单条号直查、L4 明确超纲拒答、修复重写）：`extra_body={"chat_template_kwargs": {"enable_thinking": False}}` **且** 在末条 User 消息尾部附加 `\n/no_think`（在 KoboldCpp `--jinjathink default` 下 100% 抑制 `<think>` 块），`max_tokens=900`；
     - `"light"`（用于 `PlannerRouter` 多跳与工具规划、L2 多约束对比、效力辨析）：`extra_body={"chat_template_kwargs": {"enable_thinking": True}}` + 末条附加 `\n/think`，`max_tokens=2200`；
     - `"deep"`（用于 L3 跨源多学科论证、开放工程盲测报告、本地降级深度裁判）：`extra_body={"chat_template_kwargs": {"enable_thinking": True}}` + 末条附加 `\n/think`，`max_tokens=3800`（彻底解除 `180~380 字` 死锁，按任务复杂度输出结构化工程校核报告）。
   - **`complete_json()` 防 `<think>` 撑爆 Token 截断机制（闭环 `RT-R2-P1-03`）**：
     ```python
     def complete_json(
         self,
         messages: list[dict[str, str]],
         *,
         max_tokens: int = 800,
         thinking_mode: ThinkingMode = "off",
         provider_override: ProviderName | None = None,
     ) -> tuple[dict[str, Any], Completion]:
         # 开启思考时自动扩容生成窗口 >= 1600 tokens，预留充足 <think> + JSON 空间
         effective_max = max(max_tokens, 1600) if thinking_mode != "off" else max_tokens
         comp = self.complete(
             messages,
             temperature=0.0,
             max_tokens=effective_max,
             json_mode=True,
             thinking_mode=thinking_mode,
             provider_override=provider_override,
         )
         try:
             return extract_json_object(comp.text), comp
         except ValueError:
             if thinking_mode != "off":
                 # 若因思考链过长截断导致未输出闭合 JSON，自动降级为 thinking_mode="off" 纯 JSON 重试一次！
                 retry_comp = self.complete(
                     messages,
                     temperature=0.0,
                     max_tokens=max(max_tokens, 900),
                     json_mode=True,
                     thinking_mode="off",
                     provider_override=provider_override,
                 )
                 merged_comp = Completion(
                     text=retry_comp.text,
                     reasoning=comp.reasoning,
                     prompt_tokens=comp.prompt_tokens + retry_comp.prompt_tokens,
                     completion_tokens=comp.completion_tokens + retry_comp.completion_tokens,
                     provider=retry_comp.provider,
                     model=retry_comp.model,
                 )
                 return extract_json_object(retry_comp.text), merged_comp
             raise
     ```
   - **`complete()` 正文防空保护与 `reasoning_trace` 全链路持久化**：若 `thinking_mode != "off"` 返回 `comp.text == ""` 且 `comp.reasoning != ""`，同样自动触发 `thinking_mode="off"` 收敛补生；`AgentGraphState`、API 响应及 `run_eval.py` 均完整记录 `reasoning_trace`。

---

## 2. 多源异构语料无损治理管线与五级证据效力 Schema

### 2.1 重构 `src/lowalt_qa/schemas.py`：正交三轴元数据与五级效力体系（闭环 `RT-R1-P0-03`, `RT-R1-P0-04`）

```python
from typing import Literal

DisciplineType = Literal[
    "overall_design",            # 总体设计与构型权衡
    "aerodynamics",              # 空气动力学与旋翼气动声学
    "structure_materials",       # 结构强度与先进复合材料
    "propulsion_energy",         # 电推进、高比能电池与热管理
    "flight_control_nav",        # 飞行控制、容错控制与组合导航
    "airworthiness_compliance",  # 适航审定、法规规章与安全标准
]

DocType = Literal[
    "law_regulation",            # 法律、行政法规、部委规章全文（761号令、CCAR-92/21）
    "special_condition",         # 民航局适航《专用条件》全文、适航程序与审定标准（SC-21-002/003/004/006、AP-21、AC-92）
    "technical_standard",        # 强制/推荐性国标、航标、民航行标、国际适航标准正文（GB、GB/T、HB、MH/T、SC-VTOL）
    "standard_catalog_meta",     # 仅含目录元数据的未公开受版权标准记录（与正文严格物理隔离）
    "design_handbook_card",      # 六大学科航空工程设计准则与标准 LaTeX 公式卡（>= 120 条）
    "academic_paper",            # 同行评审学术期刊论文与综述
    "patent_document",           # 专利文献（细分 B / A / U / 撤回）
    "engineering_manual",        # 权威机构技术报告与精选飞控工程手册（NASA NTRS/Glenn、PX4 精选）
    "policy_industry_case",      # 国家部委政策与真实商业/行业运行案例
    "competition_spec",          # 研究生飞行器设计大赛低空赛道指标（严格标记非强制属性）
]

AuthorityTier = Literal[
    "T1_mandatory_law_reg",                       # T1: 法律、行政法规(761号令)、部门规章(CCAR-92/21)
    "T2_airworthiness_sc_mandatory_gb",           # T2: 民航局适航《专用条件》(SC)、适航程序/标准(AP/AC)、强制性国标正文(GB)
    "T3_recommended_std_handbook",                # T3: 推荐性国标/行标正文(GB/T,HB,MH/T)、NASA/FAA/EASA报告、经典手册与公式准则卡
    "T4_peer_reviewed_paper_granted_patent",      # T4: 同行评审学术论文、经实质审查授权发明专利(CN...B)
    "T5_ungranted_patent_competition_community",  # T5: 未审发明申请(CN...A)、实用新型(CN...U)、撤回专利、竞赛规则、开源社区文档、目录元数据
]

AUTHORITY_RANK: dict[AuthorityTier, int] = {
    "T1_mandatory_law_reg": 5,
    "T2_airworthiness_sc_mandatory_gb": 4,
    "T3_recommended_std_handbook": 3,
    "T4_peer_reviewed_paper_granted_patent": 2,
    "T5_ungranted_patent_competition_community": 1,
}

PatentLegalStatus = Literal[
    "not_applicable",
    "granted_invention_B",
    "pending_application_A",
    "utility_model_U",
    "withdrawn_or_invalid",
]
```

- **强制语言计算（根治假中文）**：`KnowledgeEntry.from_dict()` 剥离 LaTeX 公式 `$...$` 与 URL 后统计实际 CJK 字符与拉丁字母比例，**无条件调用 `detect_actual_language(text)` 覆写 `language`**（严禁信任调用方传入的 `"zh"`）。
- **合法来源 URI 校验契约（闭环 `RT-R2-P1-02`）**：`validate_knowledge_base()` 将 `source_url` 合法协议前缀扩展为 `("https://", "http://", "local://curated/")`——使得结构化公式准则卡（如 `local://curated/aero_engineering_formula_cards/CARD-AER-001`）及人类拖入的本地标准/手册（通过 `expansion_registry.json` 映射官方公告 URL 或 `local://curated/inbox/<subdir>/<filename>`）100% 规范通过校验！

---

### 2.2 重构 `src/lowalt_qa/ingest.py`：五大无损治理引擎（闭环 `RT-R1-P0-01~03`, `RT-R2-P0-01`, `RT-R2-P1-02`, `RT-R2-P2-01`）

#### 引擎一：双路魔数核验下载器 `DualRouteVerifiedDownloader` 与源资产健康门禁 `SourceHealthInspector`

1. **域名分流 + 双路互换回退 + 魔数校验下载器（`scripts/fetch_open_expansion.py`，闭环 `RT-R2-P0-01`）**：
   ```python
   def download_verified_asset(
       url: str,
       dest_path: Path,
       expected_kind: Literal["pdf", "docx", "html"],
   ) -> Path:
       is_domestic_gov = any(d in url.lower() for d in (".gov.cn", ".caac.gov.cn", ".mot.gov.cn"))
       # 国内政务网首选直连 trust_env=False；国际源(arXiv/NASA)首选系统代理 trust_env=True，失败自动互换重试！
       route_order = [False, True] if is_domestic_gov else [True, False]
       last_err = ""
       for use_proxy in route_order:
           try:
               with httpx.Client(trust_env=use_proxy, follow_redirects=True, timeout=30.0, headers=HEADERS) as client:
                   resp = client.get(url)
                   resp.raise_for_status()
                   data = resp.content
               if expected_kind == "pdf":
                   if not data.startswith(b"%PDF-"):
                       raise ValueError(f"Magic mismatch (got {data[:16]!r}, likely WAF HTML)")
                   with fitz.open(stream=data, filetype="pdf") as doc:
                       if len(doc) == 0:
                           raise ValueError("Zero-page corrupt PDF")
               elif expected_kind == "docx":
                   if not data.startswith(b"PK\x03\x04"):
                       raise ValueError(f"DOCX ZIP magic mismatch (got {data[:16]!r})")
                   with zipfile.ZipFile(io.BytesIO(data)) as zf:
                       if "word/document.xml" not in zf.namelist():
                           raise ValueError("Invalid DOCX missing word/document.xml")
               elif expected_kind == "html":
                   if len(data) < 1500 or b"<title>403" in data[:500] or b"Access Denied" in data[:1000]:
                       raise ValueError("HTML response blocked or truncated")
               dest_path.parent.mkdir(parents=True, exist_ok=True)
               dest_path.write_bytes(data)
               return dest_path
           except Exception as exc:
               last_err = f"trust_env={use_proxy}: {exc}"
       raise RuntimeError(f"Both direct and proxy routes failed for {url} -> {last_err}")
   ```
   - **彻底清除假链与 WAF 死链**：已从自动下载清单 A 中移除张冠李戴的旧 `P020220130551287357296.pdf`（规章目录通知）与外网 WAF 拦截的 `EASA SC-VTOL-01`（诚实移入清单 B 人工补料 `MAN-POL-05` 与 `MAN-STD-11`），确保清单 A 全部 **27 项公开源（含 761 号令官方 HTML + 4 部完整民航局《专用条件》：`SC-21-002` EH216-S、`SC-21-003` TP500、`SC-21-004` V2000CG、`SC-21-006` AE200-100 + 3 项适航程序/标准 + 3 项 NASA 报告 + 16 篇 arXiv 全文 PDF）** 在本机 100% 通过魔数校验下载！

2. **文件级健康检查、异版去重与垃圾源黑名单（闭环 `RT-R1-P2-01`, `RT-R2-P1-02`）**：
   - 拒收残片后缀 `{".wxdownload", ".part", ".crdownload", ".tmp", ".miss"}`（拦截 `Urban air mobility...pdf.wxdownload`）；
   - 拦截 0 页损坏件（`PAPER_EN_2023_Chang...pdf`）与无文本层纯扫描件（`Review of designs...pdf`，`avg_chars_per_page < 80`），记入 `data/ingest_health_audit.json`；
   - **三重去重机制（SHA-256 字节去重 + 归一化 DOI 去重 + 归一化题名去重）**：对 `data/inbox/fulltext/` 中全部 4 个重复副本——① `Electric Power Syste...pdf`（SHA 重复 `Ashkan_Barzkar`）、② `machines-09-00197.pdf`（SHA 重复 `Fourlas`）、③ `sensors-15-18666-v2.pdf`（同 DOI `10.3390/s150818666` 异版重复 `Di_Sante`）、④ `Survey of Important ...mmunication Networks.pdf`（同题名/同 DOI `10.1109/comst.2015.2495297` 异版重复 `Lav_Gupta`）——100% 自动识别隔离，仅保留唯一规范主文件入库；
   - **Unicode 私有区（PUA）乱码清洗 `sanitize_unicode_and_formulas(text)`**：剥离/修复含 `[\u0700-\u0dff\ue000-\uf8ff\ufffd]` 的损坏公式字形行，确保入库 PUA 乱码检出数 `== 0`；
   - **彻底拉黑噪声源**：URL/标题正则拉黑 ArduPilot 编译安装/商店/捐赠（81+ 个文件）、MAVLink C/C++ 序列化/FTP/签名冒充复材、以及 `SRC00553.pdf` 超纲英文深空/卫星赛题。

#### 引擎二：统一注册表 `expansion_registry.json` 与全量 11 源目录扫描契约（闭环 `RT-R2-P1-02`）

新建机器可读配置 `data/curated/expansion_registry.json`，为所有存量文件、清单 A 自动下载文件及清单 B 人工拖入文件提供**精确文件级 + 文件名前缀级双层元数据绑定**，`build_curated_knowledge_base()` 完整覆盖以下全部 **11 个数据子目录/源**：

| 序号 | 扫描目录 / 文件路径 | 支持格式 | 解析器入口与归口规则 |
| :---: | :--- | :--- | :--- |
| 1 | `data/raw/gov/reg_761.html` & `CCAR_92_2024.html` | `.html` | `ingest_lossless_regulations()`：**弃用残缺的 `SRC00419.txt`**，强制由 `gov.cn` 官方 HTML 解析 761 号令全 **63 条**及 `CCAR-92` 全 **189 条**（`T1`） |
| 2 | `data/raw/gov/POL-*.html` & `CASE-*.html` | `.html` | `ingest_ndrc_and_gov_policies_cases()`：部委政策与低空应用案例（`T3`） |
| 3 | `data/raw/caac_sc/` | `.pdf`, `.docx` | `ingest_caac_special_conditions_and_airworthiness()`：解析 4 部民航局《专用条件》（`SC-21-002`, `SC-21-003`, `SC-21-004`, `SC-21-006` AE200-100 双 `.docx`）及统一存放于此的 `AP-21-AA-2022-71`、`AC-92-AA-2024-02`（`T2`） |
| 4 | `data/raw/nasa/`（含 `bga_html/`） | `.pdf`, `.html` | `ingest_nasa_technical_reports()`：NASA UAM 基准构型报告 + Glenn 气动升阻/推进原理（唤醒 `legacy_seed_kb` 航空条目，剔除水火箭/模型火箭，`T3`） |
| 5 | `data/raw/px4_zh/` | `.html` | `ingest_px4_chinese_engineering_docs()`：解除 `[:5]` 截断，严格限定 `flight_control_nav` / `propulsion_energy`（`T5`） |
| 6 | `data/curated/aero_engineering_formula_cards.jsonl` | `.jsonl` | `ingest_formula_design_cards()`：六大学科 `>= 120` 张标准 LaTeX 公式与设计准则卡（`T3`） |
| 7 | `data/inbox/fulltext/` & `data/inbox/summaries/` | `.pdf`, `.txt` | `ingest_inbox_patents_and_reviews()`：完好 OA 综述 + 16 篇 arXiv 六学科论文 PDF（`extract_tables=True` + 页码保留）+ 未下载项摘要兜底（专利严格区分 `B->T4` vs `A/U/撤回->T5`） |
| 8 | `data/inbox/standards/` | `.pdf`, `.docx` | `ingest_fulltext_standards()`：解析 `MH/T 1069-2018` 及人类拖入的 `STD_GB_*`（`T2`）、`STD_GBT_*`/`STD_HB_*`/`STD_MHT_*`/`STD_EASA_*`（`T3`），并自动以归一化键 `norm_code = re.sub(r"[\s/_—:：.-]+", "", code).upper()` 淘汰 `STD-SAMR-CATALOG` 同号空壳目录！ |
| 9 | `data/inbox/policies/` | `.pdf`, `.docx` | `ingest_fulltext_policies()`：解析人类拖入的 `REG_CCAR-21-R5_*`（`T1`）、`POL_AC-*`/`SC-21-001`（`T2`）、`POL_MIIT-*`（`T3`） |
| 10 | `data/inbox/papers/` & `data/inbox/handbooks/` | `.pdf` | `ingest_supplement_papers_and_handbooks()`：解析人类拖入的 `PAPER_*`（`T4`，按归一化中文/英文标题自动替换 `retrieval_manifest` 同篇纯摘要记录，兼容去标点题名如 `MAN-LIT-04` 与简称题名如 `MAN-LIT-09`）与 `HDBK_*` 手册章节（`T3`） |
| 11 | `data/inbox/patents_granted/` | `.pdf` | `ingest_granted_patent_fulltexts()`：解析 `PAT_CN*B_*.pdf`（`T4`），按专利号自动升级替代同号纯摘要切片 |

> **标准库零依赖 `.docx` 解析器（内置于 `ingest.py`）**：通过 `zipfile.ZipFile` 读取 `word/document.xml`，遍历 `<w:p>`（将 `<w:tab/>` 精确还原为 `"\t"` 以便识别 Word 目录行，跳过 `w:pStyle` 匹配 `(?i)^toc` 的目录段落）与 `<w:tbl>`（还原为标准 Markdown 表格 `| col1 | col2 |`），同时兼容已安装的 `python-docx`。
> **存量国标目录脏数据清洗（闭环 `RT-R2-P2-01`）**：在 `ingest_curated_national_standard_catalog()` 中，优先用 `re.search(r"GB(?:/T)?\s*\d+(?:\.\d+)?-\d{4}", raw_txt)` 从原始目录字段提取完整标准号（将 `STD-GB-C0012` 截断的 `GB/T47827` 精准修复为 **`GB/T 47827.1-2026`**）；若检测到 `; EN;` 外文翻译版标记或 `pub_date > impl_date` 日期倒挂（如 `STD-GB-C0003` `GB/T 39567-2020` 将英文版批准日 `2023-11-02` 误作原标准发布日导致晚于实施日 `2021-07-01`），自动依据标准号年份与映射表修正原中文标准发布日期（`2020-12-14`）并单独注明外文版信息，确保全库 `pub_date <= impl_date` 恒成立！

#### 引擎三：法规与民航局《专用条件》100% 无损语法树解析器 `LegalClauseASTParser`（闭环 `RT-R1-P0-02`, `RT-R2-P0-01`）

经对本机内存加载的国务院 761 号令官方 HTML、`CCAR_92_2024.html` 及全部 4 部民航局《专用条件》（`EH216-S`、`TP500`、`V2000CG`、`AE200-100`）逐行实测，重写无损解析状态机如下：

```python
# 1. 目录点线行 / Word TOC 制表符页码行过滤正则
_TOC_NOISE_LINE_RE = re.compile(
    r"^(?:目\s*录|contents)\s*$|(?:\.{3,}|…{2,}|·{4,}|\t)\s*(?:[ivxlcdmIVXLCDM]+|\d{1,3})\s*$",
    re.IGNORECASE,
)
# 2. HTML 尾部相关链接/附件截断锚点（防止 CCAR-92 末条 第92.1103条 吞入尾部 <h4>相关文档</h4> 链接噪声！）
_HTML_TAIL_STOP_RE = re.compile(r"^(?:#{1,4}\s*)?(?:相关文档|相关链接|附件[：:\s]|附：)")

# 3. 兼容“第X章”、“A章 总则”、“D1 总则”的章级与节级行首正则
_LEGAL_CHAPTER_RE = re.compile(
    r"^(?:第[一二三四五六七八九十百]+章|[A-Z]\s*章|[A-Z]\d+\s+(?=总则|一般规定|飞行|结构|设计|动力|电推进|系统|设备|机组|安全|附则))\s*([^\n]{0,40})$"
)
_LEGAL_SECTION_RE = re.compile(
    r"^(?:第[一二三四五六七八九十百\d]+节|[A-Z]\.\d+\s+\S+)\s*([^\n]{0,40})$"
)

# 4. 严格行首锚点 ^ 且无错误汉字 \b 的全兼容条款头正则（覆盖 761号令 + CCAR-92/21 + 4部专用条件真实编码！）
_LEGAL_ARTICLE_RE = re.compile(
    r"^(?P<art_no>"
    r"第[一二三四五六七八九十百零]+条(?![件款目例])"          # 761号令：第一条 ~ 第六十三条（共63条）
    r"|第\s*\d+\.\d+[A-Za-z]?\s*条"                           # CCAR-92/21：第92.1条 ~ 第92.1103条（共189条）
    r"|第\s*TP\.[A-Z]\d{3}[A-Za-z]?\s*条"                     # SC-21-003 (TP500)：第TP.A001条 ~ 第TP.H007条（共70条+总述）
    r"|PEU\.[A-Z]\d{3}[A-Za-z]?"                              # SC-21-002 (EH216-S)：PEU.A000 ~ PEU.J055（共91条+总述）
    r"|AEC\.\d{4}[A-Za-z]?"                                   # SC-21-004 (V2000CG)：AEC.2000 ~ AEC.2840（共77条+总述）
    r"|VHS\.\d{4}[A-Za-z]?"                                   # SC-21-006 (AE200-100)：VHS.2000 ~ VHS.2778（共94条+总述）
    r"|SC-\d+\.\d+"
    r")(?=\s|$|[\u4e00-\u9fff（(：:])(?P<rest>.*)$"
)

# 5. 超长条款（> 1100 字）仅按【一级子款】切分，严禁按二级子项 (1)(2) 劈裂！
_PRIMARY_SUBCLAUSE_RE = re.compile(r"^(?:\([a-z]\)|（[一二三四五六七八九十百]+）)")
```

- **五大无损保障规则**：
  1. **直连官方 761 号令源**：`ingest_state_council_regulation()` 强制从 `https://www.gov.cn/zhengce/content/202306/content_6888799.htm` 抓取缓存至 `data/raw/gov/reg_761.html`（彻底弃用仅 50 条的残缺 `SRC00419.txt`），完整解析 **全 6 章 63 条（含第十条设计标准条与第六十二条全部 15 项微/轻/小/中/大型法定定义）**；
  2. **保留首部型号总体特征总述块（Preamble Preservation）**：对于民航局《专用条件》，在遇到第一个章标题或条款头之前的非目录正文行（如 EH216-S 2座/30km、V2000CG 2000kg/400kg、TP500 500km/500kg、AE200-100 6人/2500kg/248km/h/200km 设计参数段），自动封装为首个 `LegalArticleNode(chapter="编制背景与型号特征", section="", article_no="总述", lines=preamble_lines)` 入库，绝不静默丢弃！
  3. **零双箭头路径拼接**：`section_path = " > ".join(part for part in (node.chapter, node.section, node.article_no) if part.strip())`（彻底消灭 `"A章 总则 >  > 第92.1条"`）；
  4. **超长条一级款保底自包含切分**：当单条（如 761 号令第六十二条 15 项定义）超过 `1,100` 字时，仅在匹配 `_PRIMARY_SUBCLAUSE_RE`（`（一）`~`（十五）` 或 `(a)`~`(z)`）处分块，二级细目 `(1)(2)` 永远跟随所属父款，且每个续块首行自动注入父条头引言（如 `"第六十二条 本条例下列用语的含义（续）："`）；
  5. **短条文 100% 豁免最小字数过滤**：所有 `doc_type in {"law_regulation", "special_condition"}` 切片完全豁免 `<85` 字过滤，`CCAR-92` 精确入库 **189 条**（含 `第92.301条` 中仅 9 字的 `(b)生产许可证。`），761 号令精确入库 **63 条**。

---

## 3. 六大专业确定性航空工程定量校核工具链（`src/lowalt_qa/engineering_tools.py`，闭环 `RT-R1-P0-05`, `RT-R2-P0-02`）

所有工具均采用 Pydantic v2 严格校验物理边界，拒绝 LLM 心算物理公式，输出带唯一句柄 `[TOOL:<NAME>_<SEQ>]`。

### 工具 1：`calc_isa_and_rotor_aerodynamics`（ISA 大气修正、单层/共轴旋翼悬停功率、巡航电功率、叶尖马赫数与雷诺数校核）

```python
class RotorAeroInput(BaseModel):
    mtow_kg: float = Field(gt=0.01, le=50000.0, description="最大起飞质量 MTOW (kg)")
    altitude_m: float = Field(default=0.0, ge=-500.0, le=20000.0, description="飞行海拔高度 (m)")
    delta_isa_c: float = Field(default=0.0, ge=-50.0, le=50.0, description="相对ISA标准大气温差 ΔT (°C/K)")
    num_rotors: int = Field(ge=1, le=36, description="旋翼总数 N_rotors（共轴构型须为偶数，如X8共轴八桨填8）")
    rotor_radius_m: float = Field(gt=0.02, le=15.0, description="单旋翼半径 R (m)")
    is_coaxial: bool = Field(default=False, description="是否为上下共轴双桨构型")
    coaxial_interference_factor: float = Field(default=1.22, ge=1.10, le=1.42, description="共轴上下旋翼诱导功率干扰因子 κ_coax (Leishman典型值1.22~1.28)")
    rpm_hover: float = Field(gt=10.0, le=60000.0, description="悬停工作转速 (RPM)")
    chord_75_m: float = Field(gt=0.005, le=2.0, description="75%半径处桨叶弦长 c_0.75 (m)")
    figure_of_merit: float = Field(default=0.72, ge=0.35, le=0.88, description="单旋翼悬停品质因数 FM")
    motor_eta: float = Field(default=0.88, ge=0.40, le=0.98, description="电机效率 η_motor")
    esc_eta: float = Field(default=0.95, ge=0.50, le=0.995, description="电调效率 η_esc")
    avionics_power_kw: float = Field(default=0.0, ge=0.0, le=50.0, description="机载航电与任务载荷常驻电功率 P_avionics (kW)")
    cruise_speed_mps: float = Field(default=0.0, ge=0.0, le=180.0, description="前飞/巡航真空速 V_cruise (m/s)")
    cruise_lift_to_drag: float | None = Field(default=None, gt=1.0, le=45.0, description="固定翼/复合翼/倾转旋翼巡航升阻比 (L/D)_cruise")
    cruise_prop_eta: float = Field(default=0.78, ge=0.40, le=0.92, description="巡航推进器效率 η_prop,cruise")

    @model_validator(mode="after")
    def _validate_coaxial(self) -> "RotorAeroInput":
        if self.is_coaxial and self.num_rotors % 2 != 0:
            raise ValueError("共轴双桨构型(is_coaxial=True)的旋翼总数 num_rotors 必须为偶数")
        return self
```

- **精确物理方程（闭环 `RT-R2-P0-02` 共轴面积定义与巡航功率公式）**：
  1. **ISA 标准大气与黏度**：$g_0 = 9.80665\text{ m/s}^2,\ R_{\text{gas}} = 287.05287\text{ J/(kg}\cdot\text{K)}$；对流层（$h \le 11000\text{ m}$）$T_{\text{ISA}} = 288.15 - 0.0065 h,\ p = 101325 (1 - 0.0065 h / 288.15)^{5.255876}$；同温层（$11000 < h \le 20000\text{ m}$）$T_{\text{ISA}} = 216.65\text{ K},\ p = 22632.06 \exp(-g_0(h-11000)/(216.65 R_{\text{gas}}))$；实际温度 $T = T_{\text{ISA}} + \Delta T_{\text{ISA}}$，密度 $\rho = p/(R_{\text{gas}} T)$，音速 $a = \sqrt{1.4 R_{\text{gas}} T}$，Sutherland 黏度 $\mu = 1.716\times 10^{-5}(T/273.15)^{1.5}\frac{383.55}{T + 110.4}$。
  2. **盘面积、物理盘载荷与共轴双桨动量理论耦合方程（严格对齐 Leishman Eq. 2.118）**：
     - 全部旋翼总桨盘面积 $A_{\text{rotor\_sum}} = N_{\text{rotors}} \pi R^2$；
     - **地面物理投影盘面积**（决定尾流收缩横截面与地面下洗速度）：
       $$A_{\text{proj}} = \begin{cases} N_{\text{rotors}} \pi R^2, & \text{if } \neg\text{is\_coaxial} \\ \dfrac{N_{\text{rotors}}}{2} \pi R^2, & \text{if } \text{is\_coaxial} \end{cases}, \qquad DL_{\text{N/m}^2} = \frac{W}{A_{\text{proj}}}, \quad DL_{\text{kg/m}^2} = \frac{m_{\text{mtow}}}{A_{\text{proj}}}$$
     - 独立无干扰 $N_{\text{rotors}}$ 旋翼理想功率基准 $P_{\text{ideal,iso}} = \frac{W^{3/2}}{\sqrt{2 \rho A_{\text{rotor\_sum}}}}$（W）；当 `is_coaxial=True` 时，上下双桨共享同一尾流管产生气动诱导干扰，实际悬停气动轴功率与总输入电功率（kW）精确为：
       $$P_{\text{hover,shaft,kW}} = \frac{\kappa_{\text{eff}} \cdot P_{\text{ideal,iso}}}{1000 \cdot FM}, \quad \kappa_{\text{eff}} = \begin{cases} 1.0, & \neg\text{is\_coaxial} \\ \kappa_{\text{coax}}, & \text{is\_coaxial} \end{cases}, \qquad P_{\text{hover,elec,kW}} = \frac{P_{\text{hover,shaft,kW}}}{\eta_{\text{motor}} \eta_{\text{esc}}} + P_{\text{avionics,kW}}$$
       （注：等价地以地面投影盘面积 $A_{\text{proj}}$ 表示时，$P_{\text{ideal,coax}} = \frac{\kappa_{\text{coax}}}{\sqrt{2}} \frac{W^{3/2}}{\sqrt{2 \rho A_{\text{proj}}}}$，两式恒等一致！）
  3. **固定翼/复合翼/倾转旋翼巡航总电功率（kW，当 `cruise_lift_to_drag` 非空且 $V_{\text{cruise}} > 0$ 时计算）**：
     $$P_{\text{cruise,elec,kW}} = \frac{W \cdot V_{\text{cruise}}}{1000 \cdot (L/D)_{\text{cruise}} \cdot \eta_{\text{prop,cruise}} \cdot \eta_{\text{motor}} \cdot \eta_{\text{esc}}} + P_{\text{avionics,kW}}$$
  4. **前进叶尖马赫数与雷诺数**：$\Omega = \frac{2\pi \cdot \text{RPM}}{60}$，$M_{\text{tip,adv}} = \frac{\Omega R + V_{\text{cruise}}}{a}$，$Re_{0.75} = \frac{\rho \sqrt{(0.75\Omega R)^2 + V_{\text{cruise}}^2} c_{0.75}}{\mu}$。告警边界：$M_{\text{tip,adv}} \ge 0.78$（激波发散红灯）、$0.65 \le M_{\text{tip,adv}} < 0.78$（气动噪声偏高黄灯）、$Re_{0.75} < 1.0\times 10^5$（低雷诺数分离泡风险）、$DL_{\text{N/m}^2} > 500$（高盘载荷强下洗告警）。

### 工具 2：`calc_evtol_mission_sizing`（多阶段任务剖面能量积分与电池质量分数闭环校核）

- 维持 `MissionSizingInput` / `MissionSizingOutput` 完整定义：地速 $V_g = V_{\text{cruise}} - V_{\text{headwind}}$；总电能量 $E_{\text{total}} = P_{\text{hover}}\frac{t_{\text{to}} + t_{\text{land}}}{3600} + (\alpha_{\text{trans}} P_{\text{hover}})\frac{t_{\text{trans}}}{3600} + P_{\text{cruise}}\left(\frac{R_{\text{range}}}{V_g} + \frac{t_{\text{res,min}}}{60}\right) + P_{\text{aux}} t_{\text{all,h}}$；可用成组比能量 $e_{\text{usable}} = e_{\text{cell}} \kappa_{\text{pack}} \text{DoD}_{\max} \text{SOH}_{\text{EOL}}$；所需电池质量 $m_{\text{batt,req}} = 1000 E_{\text{total}} / e_{\text{usable}}$，质量闭合裕度 $\Delta m_{\text{closure}} = m_{\text{mtow}}(1 - f_{\text{empty,non\_batt}}) - m_{\text{payload}} - m_{\text{batt,req}}$，峰值倍率 $C_{\text{peak}} = \frac{1000 P_{\text{hover}}}{m_{\text{batt,req}} e_{\text{cell}} \kappa_{\text{pack}}}$。

### 工具 3：`calc_composite_beam_margin`（复材圆管/盒梁刚度-强度分级载荷校核，闭环 `RT-R2-P0-02`）

```python
class CompositeBeamInput(BaseModel):
    section_type: Literal["circular_tube", "box_spar"]
    load_mode: Literal["elliptic_half_wing", "cantilever_tip_point"]
    half_span_or_arm_length_m: float = Field(gt=0.05, le=30.0, description="半翼展或机臂悬臂长 L (m)")
    reference_force_n: float = Field(gt=0.1, description="1g基准单侧升力或单臂最大推力 F_ref (N)")
    limit_load_factor: float = Field(default=3.8, ge=1.0, le=12.0, description="设计限制载荷因子 n_limit")
    safety_factor: float = Field(default=1.5, ge=1.0, le=3.0, description="适航安全系数 f_s (CCAR常规1.5，GB42590底线1.33)")
    outer_diameter_m: float | None = Field(default=None, gt=0.004)
    wall_thickness_m: float | None = Field(default=None, gt=0.0003)
    box_width_m: float | None = Field(default=None, gt=0.005)
    box_height_m: float | None = Field(default=None, gt=0.005)
    cap_thickness_m: float | None = Field(default=None, gt=0.0003)
    web_thickness_m: float | None = Field(default=None, gt=0.0003)
    effective_modulus_gpa: float = Field(default=115.0, gt=5.0, le=400.0)
    ultimate_strength_mpa: float = Field(default=900.0, gt=30.0, le=3500.0)
    ultimate_shear_mpa: float = Field(default=95.0, gt=10.0, le=500.0)
    knockdown_factor: float = Field(default=1.45, ge=1.0, le=3.0, description="湿热×BVID综合折减系数")
    material_density_kg_m3: float = Field(default=1580.0, gt=500.0, le=5000.0, description="复材密度 ρ_mat (kg/m³)")

    @model_validator(mode="after")
    def _validate_geometry(self) -> "CompositeBeamInput":
        if self.section_type == "circular_tube":
            if self.outer_diameter_m is None or self.wall_thickness_m is None:
                raise ValueError("circular_tube 需要提供 outer_diameter_m 与 wall_thickness_m")
            if 2.0 * self.wall_thickness_m >= self.outer_diameter_m:
                raise ValueError("几何非法：圆管双倍壁厚 2*t_wall >= 外径 D_out")
        else:
            if None in (self.box_width_m, self.box_height_m, self.cap_thickness_m, self.web_thickness_m):
                raise ValueError("box_spar 需要提供 box_width_m, box_height_m, cap_thickness_m, web_thickness_m")
            if 2.0 * self.cap_thickness_m >= self.box_height_m or 2.0 * self.web_thickness_m >= self.box_width_m:
                raise ValueError("几何非法：盒梁缘条厚 2*t_cap >= h 或腹板厚 2*t_web >= b")
        return self

class CompositeBeamOutput(BaseModel):
    tool_handle: str
    limit_load_n: float
    ultimate_load_n: float
    root_ultimate_bending_moment_nm: float
    moment_of_inertia_m4: float
    cross_section_area_m2: float
    allowable_stress_mpa: float
    ultimate_bending_stress_mpa: float
    ultimate_shear_stress_mpa: float
    ultimate_microstrain: float
    limit_tip_deflection_mm: float              # 限制载荷下翼尖弹性挠度（刚度校核基准）
    ultimate_tip_deflection_mm: float           # 极限载荷下翼尖挠度
    limit_deflection_to_span_ratio: float       # δ_limit / L <= 0.08 刚度判据
    margin_of_safety_bending: float
    margin_of_safety_shear: float
    beam_mass_est_kg: float
    passed_strength_and_stiffness: bool
    warnings: list[str]
```

- **精确闭式力学方程**：
  1. **限制载荷（刚度级）与极限载荷（强度破坏级）严格分离**：
     $$F_{\text{limit}} = n_{\text{limit}} F_{\text{ref}}, \qquad F_{\text{ult}} = f_s F_{\text{limit}}$$
  2. **半椭圆升力分布 $q(x) = \frac{4 F}{\pi L}\sqrt{1 - (x/L)^2}$ 的精确闭式积分常数（零近似误差）**：
     - 根部极限弯矩：$M_{\text{root,ult}} = \frac{4}{3\pi} F_{\text{ult}} L$；
     - 尖端弹性挠度精确解析常数：$C_{\text{elliptic}} = \int_0^1 \frac{4}{\pi}\sqrt{1-\xi^2}\frac{\xi^2(3-\xi)}{6}\mathrm{d}\xi = \frac{1}{8} - \frac{4}{45\pi} \approx \mathbf{0.0967057913}$（悬臂尖端集中力时 $M_{\text{root,ult}} = F_{\text{ult}} L,\ C_{\text{point}} = \frac{1}{3}$）；
     - **刚度校核采用限制载荷**：$\delta_{\text{limit}} = C \frac{F_{\text{limit}} L^3}{E I}$，刚度合格条件 $\delta_{\text{limit}} / L \le 0.08$；
  3. **强度安全裕度与质量估算**：$\sigma_{\text{allow}} = \sigma_{\text{mat,ult}} / K_{\text{kd}}$，$MS_{\text{bend}} = \frac{\sigma_{\text{allow}}}{\sigma_{\text{ult}}} - 1 \ge 0$，$MS_{\text{shear}} = \frac{\tau_{\text{allow}}}{\tau_{\text{ult}}} - 1 \ge 0$，估算单梁质量 $m_{\text{beam}} = \rho_{\text{mat}} A_{\text{sec}} L$。

### 工具 4：`calc_propulsion_thermal_budget`（双热路物理分离与三阶段 PCM 相变热力学，闭环 `RT-R2-P0-02`）

```python
class ThermalBudgetInput(BaseModel):
    target_subsystem: Literal["battery_pack", "motor_esc", "both_separate"] = "both_separate"
    electric_input_power_kw: float = Field(gt=0.01, le=5000.0, description="母线总输入电功率 P_elec (kW)")
    continuous_power_kw: float | None = Field(default=None, gt=0.01, description="稳态持续工况电功率 (kW)，未填则默认取 0.6*P_elec")
    bus_voltage_v: float = Field(gt=3.0, le=1500.0, description="母线工作电压 V_bus (V)")
    pack_internal_resistance_mohm: float = Field(default=18.0, ge=0.1, le=2000.0, description="电池包总内阻 R_int (mΩ)")
    entropy_coeff_mv_per_k: float = Field(default=0.35, ge=0.0, le=5.0, description="可逆熵热系数 |dU_ocv/dT| (mV/K)")
    motor_eta: float = Field(default=0.88, gt=0.3, le=0.99)
    esc_eta: float = Field(default=0.95, gt=0.5, le=0.999)
    # 独立分离的电池包热容与电驱热容参数（严禁跨部件混加！）
    batt_thermal_mass_kg: float = Field(default=12.0, gt=0.05)
    batt_cp_j_kg_k: float = Field(default=1020.0, gt=200.0, le=3000.0)
    pcm_mass_kg: float = Field(default=0.0, ge=0.0, description="电池包耦合相变材料质量 m_pcm (kg)")
    pcm_melting_temp_c: float = Field(default=45.0, ge=15.0, le=90.0, description="PCM 相变熔点温度 T_melt (°C)")
    pcm_latent_heat_kj_kg: float = Field(default=185.0, ge=50.0, le=500.0, description="PCM 相变潜热 L_pcm (kJ/kg)")
    drive_thermal_mass_kg: float = Field(default=3.5, gt=0.02, description="电机+电调有效受热总质量 (kg)")
    drive_cp_j_kg_k: float = Field(default=460.0, gt=200.0, le=1500.0)
    hover_burst_sec: float = Field(default=90.0, gt=0.0, le=3600.0)
    initial_temp_c: float = Field(default=30.0, ge=-45.0, le=80.0)
    ambient_temp_c: float = Field(default=30.0, ge=-45.0, le=60.0)
    batt_max_allowable_temp_c: float = Field(default=55.0, gt=20.0, le=90.0)
    drive_max_allowable_temp_c: float = Field(default=110.0, gt=40.0, le=220.0)
    convective_h_w_m2k: float = Field(default=65.0, gt=1.0, le=5000.0)
    fin_efficiency: float = Field(default=0.82, gt=0.2, le=1.0)

class SubsystemThermalResult(BaseModel):
    peak_heat_loss_w: float
    continuous_heat_loss_w: float
    adiabatic_rate_k_per_s: float
    pcm_latent_capacity_j: float
    final_temp_c: float
    temp_rise_k: float
    pcm_phase_state: Literal["no_pcm", "pre_melt_sensible", "melting_plateau", "post_melt_superheat", "initially_melted"]
    max_allowable_thermal_resistance_k_w: float
    min_required_cooling_area_m2: float
    within_thermal_limit: bool

class ThermalBudgetOutput(BaseModel):
    tool_handle: str
    bus_current_a: float
    battery_thermal: SubsystemThermalResult | None
    drive_thermal: SubsystemThermalResult | None
    warnings: list[str]
```

- **精确单位换算与 PCM 三阶段分段热力学闭式方程**：
  1. **严格 SI 换算**：$I = \frac{1000 P_{\text{elec,kW}}}{V_{\text{bus}}}$，$R_{\Omega} = R_{\text{m}\Omega} \times 10^{-3}$，$|\frac{\partial U}{\partial T}|_{\text{V/K}} = c_{\text{mV/K}} \times 10^{-3}$，$T_{0,\text{K}} = T_{\text{init},^\circ\text{C}} + 273.15$；
     - 电池包峰值产热功率：$Q_{\text{batt}} = I^2 R_{\Omega} + I T_{0,\text{K}} |\frac{\partial U}{\partial T}|_{\text{V/K}}$（W）；
     - 电驱系统（ESC + 电机）总损耗产热功率：$Q_{\text{drive}} = 1000 P_{\text{elec,kW}} (1 - \eta_{\text{esc}} \eta_{\text{motor}})$（W）。
  2. **脉冲悬停总热量 $E_{\text{gen}} = Q \cdot \Delta t$ 与 PCM 三阶段分段温升方程**（潜热总容量 $E_{\text{pcm}} = 1000 m_{\text{pcm}} L_{\text{pcm,kJ/kg}}$，热容 $C_{\text{th}} = m_{\text{batt}} c_{p,\text{batt}}$）：
     - 若 $m_{\text{pcm}} == 0$（`"no_pcm"`）或初始温度已高于熔点 $T_0 \ge T_{\text{melt}}$（`"initially_melted"`，潜热已提前耗尽不可用）：
       $$T_{\text{end}} = T_0 + \frac{E_{\text{gen}}}{C_{\text{th}}}$$
     - 若 $T_0 < T_{\text{melt}}$，记升温至熔点所需显热 $E_{\text{to\_melt}} = C_{\text{th}}(T_{\text{melt}} - T_0)$：
       $$T_{\text{end}} = \begin{cases} T_0 + \dfrac{E_{\text{gen}}}{C_{\text{th}}}, & E_{\text{gen}} \le E_{\text{to\_melt}} \quad (\text{"pre\_melt\_sensible"，未熔化绝不扣潜热！}) \\[6pt] T_{\text{melt}}, & E_{\text{to\_melt}} < E_{\text{gen}} \le E_{\text{to\_melt}} + E_{\text{pcm}} \quad (\text{"melting\_plateau"，等温相变平台}) \\[6pt] T_{\text{melt}} + \dfrac{E_{\text{gen}} - E_{\text{to\_melt}} - E_{\text{pcm}}}{C_{\text{th}}}, & E_{\text{gen}} > E_{\text{to\_melt}} + E_{\text{pcm}} \quad (\text{"post\_melt\_superheat"，熔尽继续升温}) \end{cases}$$
     - 温升 $\Delta T = T_{\text{end}} - T_0\ (\text{K})$；持续散热最大许用热阻 $R_{\text{th,max}} = \frac{T_{\max} - T_{\text{amb}}}{Q_{\text{cont}}}$，最小换热面积 $A_{\text{req}} = \frac{Q_{\text{cont}}}{\eta_{\text{fin}} h (T_{\max} - T_{\text{amb}})}$。

### 工具 5：`calc_multirotor_control_redundancy`（零力矩推力 LP + 六向三维可控力矩球半径 LP，闭环 `RT-R2-P0-02`）

```python
class ControlRedundancyInput(BaseModel):
    airframe_layout: Literal["quad_x", "hex_pn_alternating", "hex_ppnnpn_non_alt", "octo_x", "coax_octo_x8"]
    mtow_kg: float = Field(gt=0.1, le=20000.0)
    max_thrust_per_rotor_n: float = Field(gt=0.5)
    arm_radius_m: float = Field(default=0.5, gt=0.05)
    reaction_torque_coeff: float = Field(default=0.025, gt=0.002, le=0.2, description="反扭力臂系数 k_τ = Q_i / T_i (m)")
    cant_angle_deg: float = Field(default=0.0, ge=-30.0, le=30.0, description="可选旋翼切向侧倾安装角 γ (°)，0表示纯平面旋翼")
    failed_rotor_index: int | None = Field(default=None, ge=0, description="指定失效桨编号(0..N-1)；None表示自动遍历全部桨输出最恶单发失效结果")
    min_norm_torque_margin: float = Field(default=0.05, gt=0.005, le=0.3, description="额定悬停点三维六向最小归一化可控力矩球半径阈值 ε_τ")

class ControlRedundancyOutput(BaseModel):
    tool_handle: str
    num_rotors: int
    evaluated_failed_index: int               # 实际输出对应的失效桨索引（None输入时为最恶桨索引）
    nominal_twr: float
    hover_throttle_pct: float
    oei_4dof_max_thrust_n: float
    oei_4dof_twr: float
    oei_norm_torque_ball_radius: float        # 额定悬停点 6正交方向最小归一化力矩裕度半径 r_τ,min
    oei_3dof_relaxed_yaw_twr: float
    static_4dof_controllable: bool            # 充要判据: (oei_4dof_twr >= 1.15) and (oei_norm_torque_ball_radius >= ε_τ)
    all_rotors_4dof_controllable_count: int   # N 个单点失效中满足 static_4dof_controllable 的个数
    emergency_spinning_landable: bool
    rotor_thrust_allocation_n: list[float]
    diagnosis: str
```

- **双阶段精确线性规划判定算法（本机 `scipy.optimize.linprog` 实测验证通过）**：
  1. 旋向定义：`quad_x`: `[+1,-1,+1,-1]`；`hex_pn_alternating`: `[+1,-1,+1,-1,+1,-1]`；**`hex_ppnnpn_non_alt`**: `[+1,+1,-1,-1,+1,-1]`；`octo_x` / `coax_octo_x8`: 8 桨交替。构造混控矩阵 $B \in \mathbb{R}^{4\times N}$（含可选侧倾角 $\gamma$ 偏航力臂贡献）。
  2. 对单发失效位 $k$（令 $u_k = 0$，其余 $0 \le u_i \le T_{\max}$）：
     - **LP-1（零力矩最大剩余升力）**：$\max \mathbf{1}^T u \text{ s.t. } B_{1:4} u = \mathbf{0}$，得 `oei_4dof_twr`；
     - **LP-2（额定悬停点 $\mathbf{1}^T u = W$ 处六向可控力矩内切球半径校核）**：若 `oei_4dof_twr >= 1.0`，令三轴归一化特征力矩尺度 $S = [W R,\ W R,\ W k_\tau]$，对 6 个正交单位方向 $d \in \{\pm e_1, \pm e_2, \pm e_3\}$ 分别求解线性规划：
       $$\alpha_d = \max_{u, \alpha \ge 0} \alpha \quad \text{s.t.} \quad \mathbf{1}^T u = W, \quad B_{1:4} u - \alpha (S \odot d) = \mathbf{0}, \quad 0 \le u_i \le T_{\max}\ (u_k=0)$$
       取 $r_{\tau,\min} = \min_{d} \alpha_d$！
     - **核心飞控物理效果（根治交替正六旋翼边界秩亏误判）**：对平面标准 `hex_pn_alternating`（$m=12\text{ kg}, T_{\max}=45\text{ N}$），LP-1 给出 `oei_4dof_twr = 1.5296 >= 1.15`，但因零力矩解唯一锁死在对称轴边界上，LP-2 精确算得 **`oei_norm_torque_ball_radius = 0.0000 < 0.05`**，故确定性输出 **`static_4dof_controllable = False`（0/6 桨全姿态可控）**！而 `hex_ppnnpn_non_alt` 在 $k \in \{0,1,2,3\}$ 失效时 $r_{\tau,\min} \ge 0.2208 > 0.05$（4/6 桨可控，最恶位 $k \in \{4,5\}$ 不可控），`octo_x` / `coax_octo_x8` 及带侧倾角六旋翼则实现 **8/8（6/6）全桨失效 4-DOF 完整可控（`r_τ,min = 0.3536`）**！

### 工具 6：`check_uas_regulatory_classification`（761 号令 + CCAR-92 全边界法定分类引擎，闭环 `RT-R2-P0-02`）

1. **前置物理校验**：若 `empty_weight_kg > mtow_kg`，立即置 `contradiction_error="违反质量守恒：空机重量大于最大起飞重量"`；
2. **五级机型法定充要判据（严格对齐 761 号令第六十二条）**：
   - `微型 (Micro)`：**`empty_weight_kg < 0.25 and mtow_kg < 0.25`** `and max_agl_m <= 50.0 and max_speed_kmh <= 40.0`（补齐 `mtow_kg < 0.25` 防止“空重 0.2kg 挂 1kg 载荷”误判微型！）；
   - `轻型 (Light)`：非微型，且 `empty_weight_kg <= 4.0 and mtow_kg <= 7.0 and max_speed_kmh <= 100.0`；
   - `小型 (Small)`：非微/轻型，且 `empty_weight_kg <= 15.0 and mtow_kg <= 25.0`；
   - `中型 (Medium)`：非微/轻/小型，且 `mtow_kg <= 150.0`；
   - `大型 (Large)`：`mtow_kg > 150.0`；
3. **操控员资质法定分支（补齐 761 号令第 16 条第 2 款农用植保豁免）**：
   - 微型、轻型（适飞空域内）：无需取得操控员执照；
   - **常规农林植保作业（`operation_mode == "agricultural_plant_protection"`，且在农用无人驾驶航空器规定作业高度/空域内从事常规农林牧渔作业飞行）**：依据 761 号令第十六条第二款，**无需取得民航局操控员执照**，但应当由农用无人驾驶航空器系统生产者按照国务院民用航空、农业农村主管部门规定的内容进行培训和考核，合格后取得**操作证书**；
   - 其他小型、中型、大型或超视距/载货/载人运行：必须依法取得民航局颁发的相应等级**民用无人驾驶航空器操控员执照**。
4. **适航与运营证件**：微轻小型（非载人）免适航许可但强制符合 `GB 42590-2023`；中大型或载人强制按 `CCAR-92 第92.301条` 取得 **TC/STC、PC（生产许可证）、AC（适航证）**，新颖构型按 `第92.327条` 适用专用条件（`SC-21-002/003/004/006`）。

---

## 4. 真正闭环的 LangGraph 专家智能体状态机重构

### 4.1 有状态带回环状态机拓扑图

```mermaid
flowchart TD
    START(["START (session_id, messages, query, design_slots)"]) --> RG["RequirementGateNode\n(会话槽位合并 + 物理/法规矛盾拦截 + 残缺参数审查)"]
    RG -->|"检出物理/法规自相矛盾"| REJ["ContradictionRejectNode\n(定量纠偏声明 status=rejected_contradiction)"]
    RG -->|"开放工程定尺缺失核心槽位"| ASK["ClarificationPromptNode\n(最小必答参数表 status=needs_clarification)"]
    RG -->|"单跳精确条号直通"| QR["AuthorityAwareRetrieverNode\n(增量候选池融合 + 五级效力加权)"]
    RG -->|"常规/跨学科工程问题"| PLAN["PlannerRouterNode\n(最多6正交学科拆解 + 工具编排)"]
    PLAN -->|"LLMError 立即短路 (<50ms)"| ABORT["AbortErrorNode\n(status=model_unavailable)"]
    PLAN --> TOOLS["DeterministicToolNode\n(执行6大航空工程校核工具 -> [TOOL:xxx])"]
    TOOLS --> QR
    QR --> COV{"CoverageEvaluator\n(精确码Top1豁免 | raw_score>=0.520\n& 实词覆盖>=50% & 目标学科命中?)"}
    COV -->|"未覆盖且 retry_count < 2"| REW["CyclicQueryRewriterNode\n(术语扩展改写 + 保留已召回候选增量重检)"]
    REW --> QR
    COV -->|"覆盖达标或达环路上限"| SYN["AdaptiveSynthesizerNode\n(off/light/deep自适应思考 + 效力顺位合成)"]
    SYN --> VER{"GroundedPhysicsVerifier\n(分句作用域+温差解耦+52单位NFKC+T5护栏)"}
    VER -->|"passed == True"| END_OK(["END (status=complete)"])
    VER -->|"首轮未通过 (repair_count == 0)"| REP["TargetedRepairNode\n(1-Shot 定向证据对齐修复)"]
    REP --> VER
    VER -->|"修复后仍未通过"| SAN["SurgicalFallbackSanitizer\n(切除违规句/补注免责 + 二次复验刷新VerificationSummary)"]
    SAN --> END_OK
    REJ --> END_OK
    ASK --> END_OK
    ABORT --> END_OK
```

### 4.2 检索、补检环路与句级物理核验关键加固（闭环 `RT-R2-P0-01`, `RT-R2-P0-03`, `RT-R2-P1-01`）

#### 4.2.1 权威度感知检索与增量并集真回环补检（闭环 `RT-R2-P1-01`）
1. **扩展精确编码正则 `_EXACT_CODE_RE`（完整兼容 4 部专用条件条款号）**：
   ```python
   _EXACT_CODE_RE = re.compile(
       r"(?:GB(?:/T)?\s*\d{3,6}(?:\.\d+)?(?:-\d{4})?|(?:HB|MH/T)\s*\d{3,5}(?:-\d{4})?"
       r"|CCAR-\d+(?:-R\d+)?(?:部)?|SC-21-\d{3}|(?:AP|AC)-\d{2}-AA-\d{4}-\d{2}[A-Z0-9]*"
       r"|PEU\.[A-Z]\d{3}[A-Za-z]?|AEC\.\d{4}[A-Za-z]?|VHS\.\d{4}[A-Za-z]?|(?:第\s*)?TP\.[A-Z]\d{3}[A-Za-z]?(?:\s*条)?"
       r"|CN\d{8,12}[A-Z]?|第\s*\d+\.\d+[A-Za-z]?\s*条|第[一二三四五六七八九十百零]+条(?![件款目例]))"
   )
   ```
   Stage-2 精确码加分上限严格收敛为 `min(0.045, 0.06 / math.log2(2.0 + len(c_eids)))`，配合 `T1 > T2 > T3 > T4 > T5` 权威等级微调加权。
2. **本机 `BGE-M3` 真实分布校准的补检门控（根治过度补检误触发）**：
   - **规则 G0（精确编码命中豁免）**：若子查询含 `_EXACT_CODE_RE` 精确编码（如 `第92.301条`、`PEU.B030`、`VHS.2425`、`GB 42590-2023`）且首轮 Top-3 中已命中该编码对应切片，**直接判定 `is_covered = True`**（绝不因短法条 ColBERT 绝对分约 `0.53` 而误触发改写！）；
   - **规则 G1~G3（漏召回联合触发）**：对非精确直中子查询，当满足以下任一条件且 `retry_count < 2` 时触发 `CyclicQueryRewriterNode`：
     1. 候选为空，或纯语义重排分 `raw_rerank_score < 0.520`（校准至本机 BGE-M3 无关底噪上限，修正原 `0.565` 过高阈值）；
     2. 去停用词后的核心技术实词集合 $K_i$ 在子查询 Top-3 证据中的词干/同义词命中率 `< 0.50`；
     3. 子查询指定了 `target_discipline`，但当前池中该学科命中数为 `0`。
3. **跨轮次增量候选池并集重排（Incremental Union Pool，彻底废除拉黑首轮候选毒丸！）**：
   - `AgentGraphState` 维护累积字典 `accumulated_subquery_hits: dict[int, dict[str, Evidence]]`；
   - **严禁排除首轮已召回的 `chunk_id`**！`CyclicQueryRewriterNode` 对未覆盖子查询用改写后的新查询重检后，将新召回切片与第 0 轮已召回切片按 `eid` 取 `max(prev.score, new.score)` **求并集合并**，再送入 `_merge_with_guaranteed_quota()` 统一优选。这在数学上严格保证了**补检前后黄金证据集合单调不减**，绝不误丢首轮已命中的法条或核心文献！

#### 4.2.2 句级分句作用域物理量纲与效力硬核验器（`GroundedPhysicsVerifier`，闭环 `RT-R1-P0-06`, `RT-R2-P0-03`）

针对红队 R2 对边界场景的穿透测试，升级六大精确核验机制：

1. **全前缀引用标签识别与先剥离再扫数**：
   - 升级 `_CHUNK_ID_CORE` 覆盖全部合法句柄与新切片 ID：
     ```python
     _CHUNK_ID_CORE = (
         r"(?:TOOL:[A-Z0-9_]+|CARD-[A-Z]{3}-\d{3,4}"
         r"|(?:REG|STD|POL|CASE|COMP|TECH|PAT|PAPER|SC|NASA|ARXIV|HDBK)-[A-Za-z0-9_.-]+-C\d{4}"
         r"|(?:PAT|PAPER)-[A-Za-z0-9_.-]+|KB\d{6})"
     )
     ```
   - 核验前先将句中所有引用标签替换为占位空格生成 `prose_clause`，根治 `[POL-NDRC-2025A-C0001]` 被拆出 `2025A`！
2. **分句级（Clause-Scoped）就近作用域绑定 + 表格/结构导语豁免**：
   - 若一个长句以分号 `；` 连接多个带独立引用的分句（如 `"... [ID_A]；... [ID_B]。"`），按带引用的分句切分为独立核验单元（`ID_A` 仅作用于前一分句，`ID_B` 仅作用于后一分句；仅当句末统一给出一组引用时作用于整句），彻底杜绝同句跨切片并集串数！
   - 对 Markdown 表格行（`| ... |`），支持同行内 `[ID]` 或紧随表格下方的表注引用行作为该表作用域；对不含任何物理量数值且不含任何标准/法条号的纯章节过渡导语（如 `“综合总体气动与结构强度两方面约束分析如下。”`）豁免无引用惩罚，其余一切含事实/数值/法条的断言分句必须具备至少 1 个合法引用！
3. **温度（`abs_temp_k`）与温差/温升（`delta_temp_k`）语义精确解耦**：
   - 当温度单位（`°C | ℃ | K | 摄氏度 | 开尔文`）前 12 个字符窗口内命中温差上下文词 `_DELTA_TEMP_CTX_RE = re.compile(r"(?:温升|温降|温差|升温|降温|过热度|Δ\s*T|delta[_\s-]*t|ISA\s*[+-])", re.I)` 或数值正负号前缀 `[+-]\d+\s*(?:°C|℃)` 时，归入量纲组 **`"delta_temp_k"`（差值映射：$1^\circ\text{C} \equiv 1\text{ K}$，严禁加 `273.15`！）**；其余归入 `"abs_temp_k"`（摄氏度 $+273.15$ 转开尔文）。同时在工具输出索引中将 `temp_rise_k` / `delta_isa_c` 注册为 `"delta_temp_k"`，`final_temp_c` / `isa_temp_k` 注册为 `"abs_temp_k"`！
4. **全量中英文 + `NFKC` 兼容航空单位表（按长度降序编译）+ 区间拆解 + 输入回显白名单**：
   - 构造 `ALL_UNIT_SPECS` 完整覆盖中文单位（`千克, 公斤, 克, 毫克, 吨, 毫米, 厘米, 米, 千米, 公里, 平方米, 立方米, 秒, 分钟, 小时, 摄氏度, 帕, 千帕, 兆帕, 吉帕, 牛·米, 牛米, 牛, 千牛, 瓦, 千瓦, 兆瓦, 瓦时/千克, 伏, 安, 毫欧, 欧姆, 赫兹, 分贝, 转/分`）与英文/符号单位及 `NFKC` 归一化变体（`N/m², N/m2, kg/m³, kg/m3, kg/m², kg/m2, W/(m²·K), W/(m2·K), W/(m·K), m⁴, m4, m³, m3, m², m2, mm², cm², Wh/kg, W/kg, km/h, m/s, r/min, rad/s, N·m, N*m, Nm, MPa, GPa, kPa, Pa, kWh, Wh, mAh, Ah, MW, kW, W, kN, N, Ma, Mach, RPM, kHz, MHz, Hz, mΩ, Ω, dBA, dB, με, μɛ, uε, °C, ℃, K, K/W, kg, mg, g, t, km, cm, mm, m, ms, min, h, s, V, A, C, %, °, 架, 座, 人, 倍`）；
   - **编译铁律**：必须按单位字符串长度**严格降序排列** `sorted(units, key=len, reverse=True)` 拼接正则，保证 `N/m2`、`Wh/kg`、`km/h`、`MPa` 绝不被短前缀 `N`、`W`、`km`、`m` 截断！对汉字量词（`座|架|人|倍`）附加负向前瞻 `(?!舱|椅|构|架|次|数|增|率)` 防止误抓 `"2 座舱"` / `"2 架构"`；对过载表达 `(?:\d+(?:\.\d+)?)\s*g(?=\s*(?:过载|机动|载荷因子|突风)|[,，。；)])`（紧贴无空格或带过载上下文）精确映射为无量纲 `"load_factor_g"` 而非克！
   - **区间拆解与有效数字圆整容差**：优先匹配区间 `(?P<v1>\d+(?:\.\d+)?)\s*(?:~|～|-|—|至|到)\s*(?P<v2>\d+(?:\.\d+)?)\s*(?P<unit>...)` 拆为 `(v1, unit)` 与 `(v2, unit)` 双端点核验；比对容差设为 **`rel_tol = 0.025` 或末位半步长容差 `abs_tol = 0.55 * 10**(-decimals)`**（如工具算得 `48.64 kW`，报告写 `48.6 kW` 或 `49 kW` 均合法通过，篡改为 `65 kW` 立即拦截！）。
   - **双层作用域精准分工**：
     - **标准号/法条号/专用条件号核验域**：允许匹配局部所引切片的 `f"{e.external_id} {e.title} {e.version} {e.section} {e.text}"` + 用户 `query`（解决标准号写在 `external_id`/`title` 而非切片正文的误杀！）；
     - **纯物理量数值+量纲核验域**：仅匹配局部所引切片的 `f"{e.section} {e.text}"`（排除 `external_id` 专利号防借数！）+ 局部所引 `[TOOL:xxx]` 全部输出数值 + **用户 `query` 及当前会话 `design_slots` 中显式给定的输入条件量纲对**（确保复述题目输入条件如 `“针对 2500 kg 6座倾转旋翼”` 100% 合法放行！）。
5. **精准聚焦的 `T5` 效力护栏**：
   - 仅当引用以下高风险 `T5` 证据时强制检查免责提示词（`未授权/发明申请/实用新型/已撤回/非强制/竞赛指标/目录元数据/不构成适航审定依据`）：① `doc_type == "patent_document"` 且 `authority_tier == "T5..."`（即 `CN...A`、`CN...U`、撤回失效专利）；② `doc_type in {"competition_spec", "standard_catalog_meta"}`；③ 在适航合规问题（或同一句包含“适航取证/法定强制符合”断言）中引用 `T5` 开源飞控社区文档。常规飞控工程技术问题（如询问 PX4 电调校准或 `LNDMC_ROT_MAX` 参数）正常引用 `[TECH-PX4ZH-...]` 绝不误报 `authority_violations`！
6. **`SurgicalFallbackSanitizer` 清洗后二次复验闭环（根治评测误杀干净回答）**：
   - 当 1 次 LLM Repair 后仍未通过核验时，`SurgicalFallbackSanitizer` 切除含 `[引用未检索到]`、非法 ID、未核实数值或伪造标准元数据的违规分句，并对漏标风险提示的高风险 `T5` 引用自动补注标准免责声明；
   - **关键闭环步骤**：手术清洗完成后，**必须对清洗后的 `sanitized_text` 重新调用一次 `verify_grounded_physics_and_authority()` 生成最终干净的 `final_summary`**（同时将 `final_summary.repaired = True`、`final_summary.sanitized_by_fallback = True` 及首稿违规记录 `initial_issues` 保存在旁路审计字段中），确保已彻底清除违规内容的合规回答在下游 `evaluation.py` 中获得公正评分而非被旧脏状态清零！

---

## 5. 脱拐杖客观评测基准与诚实双模裁判门禁体系

### 5.1 安全 `.env` 加载与诚实双模裁判门禁（闭环 `RT-R1-P0-08`, `RT-R2-P0-04`）

1. **`src/lowalt_qa/config.py` 纯标准库安全 `.env` 加载器与 `.env.example`**：
   ```python
   def _load_dotenv_if_present(dotenv_path: Path) -> None:
       """Load KEY=VALUE pairs into os.environ without external dependencies or logging secrets."""
       if not dotenv_path.is_file():
           return
       for raw_line in dotenv_path.read_text(encoding="utf-8", errors="replace").splitlines():
           line = raw_line.strip()
           if not line or line.startswith("#") or "=" not in line:
               continue
           if line.startswith("export "):
               line = line[7:].strip()
           key, val = line.split("=", 1)
           key = key.strip()
           val = val.strip().strip("'").strip('"')
           if key and key not in os.environ:
               os.environ[key] = val
   ```
   `Settings.from_env()` 首行调用 `_load_dotenv_if_present(PROJECT_ROOT / ".env")`；同步在 `docs/kb_expansion_manifest.md` 第 0 节向人类提供清晰的 `.env` 异源裁判 API Key 配置说明。
2. **诚实双模裁判门禁协议（既严防伪造异源评测，又保证本机无外部 Key 时施工验收 100% 可闭环！）**：
   - **模式一：正式异源强裁判模式（`TRUSTED_HETEROGENEOUS_JUDGE`，当检测到有效 `DEEPSEEK_API_KEY` 或 `LOWALT_JUDGE_API_KEY` 时默认自动启用）**：
     - 生成端 `local:Qwen3-8B` 与裁判端 `deepseek:deepseek-chat`（或异源强模型）100% 物理隔离；开启 `step_by_step_audit` 前置 JSON 审计 + 确定性数值/引用/效力一票否决引擎；运行 `scripts/calibrate_judge.py` 校验相对 30 题人工黄金复核集 `agreement_rate >= 0.90`、`cohens_kappa >= 0.80`。
   - **模式二：本机离线确定性硬门禁 + 显式受控基线模式（当本机尚未填入外部 API Key 时）**：
     - 默认无参运行 `run_eval.py` 检测到无外部异源 Key 时，给出明确错误提示（拒绝静默伪装成可信裁判）；
     - `[Executor]` 在本机无外部 Key 环境下执行以下**两步实测验收**：
       1. **`--judge-provider rule_only`（100% 确定性硬断言门禁）**：无需任何外部 Key，完整跑通检索指标（`Hit@k, Recall@k, MRR`）、盲测 B1 物理数值 `±2%` 硬断言、B3 效力顺位合规断言、B4 多轮澄清/矛盾拦截状态断言、L4 零无效引用与零虚构标准元数据断言；
       2. **`--judge-provider local --allow-untrusted-self-judge`（端到端烟雾基线）**：本地裁判强制开启 `thinking_mode="deep"` + `step_by_step_audit` 前置 + 确定性违规清零，并在 `out/evaluation/summary.json` 顶层醒目打标 `"judge_trust_tier": "UNTRUSTED_LOCAL_SELF_JUDGE_PENDING_EXTERNAL_KEY"`（绝不冒充异源终审，待人类填入 `.env` Key 后一键重跑升级为 `TRUSTED_HETEROGENEOUS_JUDGE`）。

### 5.2 评测集与真实组件自动化测试门禁（闭环 `RT-R1-P0-07`, `P1-03`, `P1-04`）

- 保护 `scripts/_bench_part1.py` 完好不动，通过 `scripts/build_clean_benchmarks.py` 构建：
  1. `data/evaluation/benchmark_clean_60.jsonl`（60 题）：L2/L3/L4 专利号/论文标题/赛事全称拐杖泄露率 `0.0%`，100% 修正 `L3_01`（含 `92.301(b)生产许可证` 与 `T5` 提示）、`L3_03`（真 NASA Glenn 升力机理）、`L3_04`（真 GNSS 拒止导航综述）；
  2. `data/evaluation/blind_engineering_40.jsonl`（44 题物理隔离实战盲测集：B1 定量 `±2%` 计算断言 12 题、B2 六学科权衡 10 题、B3 `T1/T2` vs `T5` 效力冲突 12 题、B4 缺参澄清与矛盾拦截 10 题）；
  3. `data/evaluation/gold_human_calibration_30.jsonl`（30 题人工黄金复核校准集）。
- 四套 `pytest` 真实组件门禁测试（`tests/test_engineering_tools.py`、`tests/test_verifier_adversarial.py` 增补温差/NFKC/标准号在标题/分句隔离共 24 例对抗与防误杀单测、`tests/test_kb_integrity_gate.py`、`tests/test_e2e_agent_judge_contract.py`），要求全量通过率 **100%**。

---

## 6. 《红队 R1 (14项) + R2 (8项) 缺陷逐条闭环总表（22/22 全穿透）》

### 6.1 Round 2 方案复审 8 项缺陷逐条闭环对照表（`RT-R2-*`）

| Issue ID | R2 实测根因确认 | v2.0 具体修订章节与精确修复机制 | 确定性量化验收命令与通过阈值 |
| :--- | :--- | :--- | :--- |
| **`RT-R2-P0-01`** | ① `SRC00419.txt` 仅剩 50 条缺第 62 条定义；② `AUTO-AIRW-04` 实为规章目录通知、`AUTO-EASA-01` 被 WAF 拦截返回 HTML，`caac.gov.cn` 走代理易断；③ 条款正则含汉字后错误 `\b`，不识 `PEU.A000`/`AEC.2000`/`第TP.A001条`/`VHS.2000`，未滤目录点线与 Word TOC，未截断 HTML 尾部 `<h4>相关文档</h4>` 致末条 `第92.1103条` 吞入页尾链接噪声，丢首部型号参数，产生 `" >  > "`，把 `(1)(2)` 从父款劈裂。 | **第 0 节、第 2.2 节（引擎一/三）** + `kb_expansion_manifest.md` 清单 A/B：① 弃用 `SRC00419.txt`，直连 `gov.cn` 抓取 `reg_761.html` 全 63 条；② 移除假链 `AUTO-AIRW-04` 与 WAF 链 `AUTO-EASA-01` 移入清单 B，实现 `DualRouteVerifiedDownloader`（域名分流+双路互换+`%PDF-`/`PK\x03\x04` 魔数校验）；③ 重写 `LegalClauseASTParser` 移除错误 `\b`，完整兼容 `PEU/AEC/TP/VHS` 4 部真实专用条件条号，过滤点线与 Word `\t页码` TOC、截断 HTML 尾部 `相关文档` 链接区、保留首部型号总述块、非空拼接路径、仅按一级子款 `(a)/（一）` 切分，同步增补 `_EXACT_CODE_RE`。 | `& $PY -m pytest tests/test_kb_integrity_gate.py -k "lossless_regulations_and_sc"`：断言 761 号令 `== 63` 条（含第 62 条 15 项定义）、CCAR-92 `== 189` 条（`第92.1条`~`第92.1103条` 且末条无 `相关文档` 尾部链接污染）、4 部专用条件（`SC-21-002/003/004/006`）100% 入库且含型号总述与 `PEU/AEC/TP/VHS` 条款、`" >  > "` 检出 `== 0`、TOC 目录行混入 `== 0`。 |
| **`RT-R2-P0-02`** | ① 工具 5 仅算零力矩总推力致交替六旋翼误判 `True` 且拼错 `hex_ppnnpn`；② 工具 4 热容混加、缺 `mΩ/mV` 换算、PCM 未达熔点误扣潜热；③ 工具 3 椭圆挠度系数误差 5.21%、刚度误用极限载荷、缺密度字段与壁厚校验；④ 工具 1 缺巡航功率显式方程与共轴投影面积耦合说明；⑤ 工具 6 微型漏 `mtow_kg<0.25` 且漏农用植保免执照分支。 | **第 3 章（工具 1~6）**：① 工具 5 新增额定悬停点 6 正交方向三维可控力矩球半径 LP（`r_τ,min >= 0.05`），修正 `hex_ppnnpn_non_alt` 并支持 `None` 遍历全桨最恶位；② 工具 4 分离电池/电驱双热路、补齐 `1e-3` SI 换算与三阶段分段 PCM 方程；③ 工具 3 采用精确闭式常数 `1/8 - 4/(45π) ≈ 0.09670579`、刚度用 `F_limit`/强度用 `F_ult`、补 `material_density_kg_m3` 与壁厚几何校验器；④ 工具 1 写出巡航功率与 Leishman 共轴投影面积/干扰方程；⑤ 工具 6 补 `mtow_kg<0.25` 与农用植保培训操作证书分支。 | `& $PY -m pytest tests/test_engineering_tools.py -v`：验证交替正六旋翼 `static_4dof_controllable == False`（`r_τ,min == 0`）、八旋翼 `== True`、椭圆梁挠度相对数值积分误差 `< 1e-6`、PCM 三阶段温升解析误差 `< 1e-6`、植保与微型边界判定准确率 `100%`。 |
| **`RT-R2-P0-03`** | ① 温升 `15°C` 误加 `273.15`；② 标准号在 `external_id/title` 或复述题干数值被误杀，缺 `[TOOL:...]/[CARD-...]` 正则；③ 缺中文单位与 `NFKC` `m2/N/m2`，短单位截断长单位，缺区间与圆整容差；④ 同句多分句并集串数、误杀纯导语/表格；⑤ PX4 正常飞控问答被扣 `T5` 违规，手术清洗后未刷新 `verification` 致评测误清零。 | **第 4.2.2 节**：① 区分 `delta_temp_k`（差值恒等）与 `abs_temp_k`；② 标准号作用域含 `external_id+title`，题干与 `design_slots` 数值入合法回显白名单，扩展 `_CHUNK_ID_CORE`；③ 补全中英文与 `NFKC` 单位并按长度降序编译，区分 `3.8g` 过载与质量克，支持区间拆解与 `2.5%`+半步长圆整容差；④ 分句就近作用域 + 纯导语/表格豁免；⑤ `T5` 免责精准限定于未审专利/竞赛/目录及适航混用场景，且 `SurgicalFallbackSanitizer` 清洗后二次运行核验刷新干净 `VerificationSummary`。 | `& $PY -m pytest tests/test_verifier_adversarial.py -v`（24 个正反双向用例）：对抗篡改拦截率 `== 100%`，且温升 `°C/K`、标准号在标题、复述题干输入、区间数值、PX4 飞控问答、清洗后二次复验共 8 类合法正例误杀率 `== 0.0%`。 |
| **`RT-R2-P0-04`** | `config.py` 未自动加载 `.env`，且本机当前未填 `DEEPSEEK_API_KEY`，硬阻断将导致 `[Executor]` Stage 4/5 无法跑通实测闭环。 | **第 5.1 节** + `kb_expansion_manifest.md` 第 0 节：`config.py` 新增纯标准库安全 `_load_dotenv_if_present()` 与 `.env.example`；建立诚实双模门禁——有外部 Key 自动走 `TRUSTED_HETEROGENEOUS_JUDGE`，无外部 Key 时 100% 强制跑通 `rule_only` 全套确定性工程断言门禁 + 允许显式 `--allow-untrusted-self-judge` 产出带 `UNTRUSTED_LOCAL_SELF_JUDGE_PENDING_EXTERNAL_KEY` 诚实水印的深思考基线。 | `& $PY -m pytest tests/test_e2e_agent_judge_contract.py`：验证 `.env` 安全解析零泄露、默认无 `--allow-untrusted-self-judge` 阻断同源冒充、显式开启时 `summary.json` 必带 `UNTRUSTED_...` 水印且确定性断言 100% 生效。 |
| **`RT-R2-P1-01`** | `0.565` 阈值致精确法条查询过度误触发补检，且排除首轮候选 ID 会把第 0 轮已命中的黄金切片踢丢。 | **第 4.2.1 节**：增加规则 G0（精确编码 Top-3 命中直接豁免），将 `raw_rerank_score` 底噪阈值校准为 `0.520`；彻底删除排除首轮 ID 逻辑，改为跨轮次候选池按 `chunk_id` 取最高分增量并集融合。 | 单元测试与检索回环验证：精确条号查询误触发补检率 `< 5%`；任何触发补检样本均满足 `Recall_after >= Recall_round0`（倒退率 `== 0.0%`），漏召回难例净增益 `> 0`。 |
| **`RT-R2-P1-02`** | `validate_knowledge_base` 拦截无 `http` 的本地文件，主方案漏列部分 `inbox` 子目录，`AP/AC` 路径不一，AE200 第二附件缺全名，标准号分隔符不一致，漏列 `sensors-15` 与 `Survey of Important` 异版重复件。 | **第 2.1 节 & 第 2.2 节（引擎一/二）** + `kb_expansion_manifest.md` 第 1/2/4 章：建立 `expansion_registry.json` 与全部 11 源目录统一入口；允许 `local://curated/` URI；统一 `AP/AC` 存于 `data/raw/caac_sc/`；补齐 `SC-21-006_AE200-100_专用条件编制说明.docx` 全名；实施去分隔符标准号归一化及 DOI/题名去重隔离全部 4 个重复 PDF。 | `& $PY -m pytest tests/test_kb_integrity_gate.py -k "registry_and_dedup"`：验证 11 个目录入口全联通、4 组重复 PDF 零重入、同号国标全文 100% 淘汰目录空壳。 |
| **`RT-R2-P1-03`** | 第 0 节误写已装 `pymupdf4llm`，环境缺 `pytest`/`python-docx`，KoboldCpp 未配 `--jinjathink default --quantkv q8_0`，`complete_json` 开启思考易截断报错。 | **第 0 节 & 第 1.3 节 & 第 2.2 节**：修正依赖实情并在 Stage 1 首步安装 `pytest` 与 `python-docx`（同时内置标准库 `zipfile+XML` `.docx` 解析器）；KoboldCpp 显式配置 `--contextsize 16384 --quantkv q8_0 --jinjathink default`；`complete_json` 自动扩容 `>=1600` tokens 并在解析失败时自动 `thinking_mode="off"` 降级重试。 | 实测 `koboldcpp` 启动参数零报错、`complete_json(..., thinking_mode="light")` 连续 20 次结构化规划调用成功率 `== 100%`。 |
| **`RT-R2-P2-01`** | `CN115610680B` 授权日误写公开日、`CN112421071B` 缺专利权人、`L20` 篇数笔误、存量 `STD-GB-C0003` 日期倒挂与 `STD-GB-C0012` 截断。 | **第 2.2 节（引擎二）** + `kb_expansion_manifest.md` 第 1/3 章：修正 `CN115610680B`（`2024-10-11` 授权）、`CN112421071B`（中科院广州能源所）、`CN110589018B` 与第 1 章 `7+2` 篇数说明；`ingest.py` 修复 `GB/T 47827.1-2026` 完整号与 `GB/T 39567-2020` 发布日。 | `& $PY -m pytest tests/test_kb_integrity_gate.py -k "gb_metadata_clean"`：断言全库国标记录 `external_id` 100% 含年份后缀且 `published_at <= implemented_at` 恒成立。 |

### 6.2 Round 1 原始 14 项红队缺陷闭环基线总表（`RT-R1-*`，持续 100% 保持）

| Issue ID | R1 根因定位 | v2.0 对应闭环章节 | Gate 2 量化通过阈值 |
| :--- | :--- | :--- | :--- |
| **`RT-R1-P0-01`** | 专用条件全文为 0、30 条国标全目录空壳、公式为 0 且含 PUA 乱码 | 第 2.2 节（引擎一/二/三）+ 清单 A1/A4 | `special_condition_fulltext >= 4` 部（`>=3`）、六学科 LaTeX 公式卡 `>= 120` 条、PUA 乱码 `== 0` |
| **`RT-R1-P0-02`** | 英文综述丢 96.65% 正文且无表无页码、CCAR-92 丢 55% 条且漏 `92.301(b)`、761 丢第 10 条、PX4 `[:5]` 截断 | 第 2.2 节（引擎二/三） | 761 号令 `== 63` 条、CCAR-92 `== 189` 条（含 `92.301(b)`）、句尾截断 `0%`、参考文献垃圾块 `== 0`、PDF `page != ""` `100%` |
| **`RT-R1-P0-03`** | 缺 `overall_design`、复材被接线/MAVLink 冒充、NASA 被挤占为 0、`SRC00553.pdf` 英文错标 `zh` | 第 2.1 节 & 第 2.2 节（引擎一/二） | 六大学科每科有效切片 `>= 60`、抽检归属率 `>= 95%`、编译/商店/卫星超纲噪声 `== 0`、假中文 `== 0` |
| **`RT-R1-P0-04`** | 66% 未审专利 `CN...A` 无效力等级区分，冒充适航依据 | 第 2.1 节 & 第 4.2.1/4.2.2 节 | 100% 切片具 `authority_tier (T1~T5)` 与 `legal_status`，`T5` 越权拦截率 `100%` |
| **`RT-R1-P0-05`** | 硬编码禁思考、锁死 `180~380 字`、工程计算工具为 0 | 第 1.2~1.3 节 & 第 3 章 | 6 类物理/法规工具解析解误差 `< 1e-4`、复杂题 `reasoning_trace` 100% 留存、峰值显存 `<= 14.5 GiB` |
| **`RT-R1-P0-06`** | 核验器集合包含死代码、丢单位、漏引豁免、`2025A` 误判、残留 `[引用未检索到]` | 第 4.2.2 节 | 24 项正反核验单测 `100%` 通过、最终输出 `[引用未检索到]` 与非法引用残留率 `0.0%` |
| **`RT-R1-P0-07`** | 59/60 题塞拐杖、精确码暴力加分、`L3_01/03/04` 黄金真值错漏 | 第 4.2.1 节 & 第 5.2 节 | `_bench_part1.py` 完好保留、`benchmark_clean_60.jsonl` L2~L4 拐杖率 `0.0%`、真值 100% 修正 |
| **`RT-R1-P0-08`** | 同源模型无思考自生自判、先打分后写理由、`invalid_citations` 死代码、`L4_04` 捏造国标满分 | 第 5.1 节 | 同源冒充硬阻断、`step_by_step_audit` 100% 前置、残留无效引用或虚构标准元数据确定性判 `0` 分 |
| **`RT-R1-P1-01`** | `0.38` 死阈值致补检 0% 触发且无真环路 | 第 4.1 节 & 第 4.2.1 节 | 漏召回难例触发率 `>= 80%`、增量并集融合净召回增益 `> 0` 且零倒退 |
| **`RT-R1-P1-02`** | 单轮无状态，缺参数澄清与物理/法规矛盾前置拦截 | 第 4.1 节（`RequirementGateNode`） | 多轮 `session_id` 槽位合并续跑 + 盲测 B4 澄清/矛盾拦截准确率 `>= 90%` |
| **`RT-R1-P1-03`** | 开放盲测集为 0 题，人工复核一致性为 `null` | 第 5.1~5.2 节 | 44 题物理隔离 `blind_engineering_40.jsonl` + 30 题黄金人工校准集就绪 |
| **`RT-R1-P1-04`** | 10 项测试全跑在 32 维假向量与 `FakeLLMClient` 上 | 第 5.2 节 | 4 套 `pytest` 真实组件与端到端契约测试通过率 `100%` |
| **`RT-R1-P2-01`** | 文档工具链失实、闲置源未盘点、`fulltext/` 混残片/损坏件/重复件 | 第 0 节 & 第 2.2 节（引擎一/二） | `ingest_health_audit.json` 100% 拦截残片/0页/无文本扫描/4组重复件 |
| **`RT-R1-P2-02`** | `LLMError` 未短路检索、子查询硬限 `<=3`、单跳冗余调用 | 第 4.1 节（`PlannerRouterNode`） | 异常 `< 50ms` 短路、6 正交学科子查询保留率 `100%`、明确单跳 `llm_calls == 1` |

---

## 7. Gate 2 R1 执行结果审计与 v2.1 精确工程修复规范（`[Executor]` 零歧义施工补丁蓝图）

跨家族异构红队对阶段二交付物开展的 Gate 2 Round 1 独立实测确认：语料重构（3,484 切片、761 号令 63 条、CCAR-92 189 条、4 部专用条件全文、126 张公式卡）、显存控制（峰值 `12,766 MiB <= 14,844 MiB`）与多轮澄清门控均真实达标，但在现场活体盲测与代码穿透审计中暴露出 **1 项 P0 缺陷（`GT2-P0-01`）、5 项 P1 缺陷（`GT2-P1-01 ~ GT2-P1-05`）及多项 P2 瑕疵**。同时，本方案审计阶段在本地 `LanceDB + BGE-M3` 实测标定中进一步挖出了 **`GT2-P1-02` 的隐藏磁盘根因：`models/bge-m3/sparse_linear.pt`（3,516 字节）缺失导致 `FlagEmbedding` 每次进程启动随机初始化稀疏线性头**。

以下第 7.1 至 7.7 节给出精确到文件、函数、数据结构、数学公式与量化门禁的 v2.1 施工规范。

---

### 7.1 根治确定性工具链静默丢参 & 虚假采用骗过核验（闭环 `GT2-P0-01`）

#### 代码级根因定位
1. `src/lowalt_qa/workflows.py:L1119-1149`（`_SLOT_PATTERNS`）仅覆盖 29 条基础正则，缺失 6 大工具中的绝大部分可配工程参数（`figure_of_merit`、`motor_eta`、`esc_eta`、`coaxial_interference_factor`、`delta_isa_c`、`chord_75_m`、`avionics_power_kw`、`cruise_lift_to_drag`、`cruise_prop_eta`、`non_battery_empty_fraction`、`aux_power_kw`、`takeoff_hover_sec`、`landing_hover_sec`、`transition_sec`、`transition_power_factor`、`reserve_min`、`pack_integration_factor`、`max_dod`、`eol_soh`、`limit_load_factor`、`safety_factor`、`box_width_m/box_height_m/cap_thickness_m/web_thickness_m`、`effective_modulus_gpa`、`ultimate_strength_mpa`、`ultimate_shear_mpa`、`knockdown_factor`、`material_density_kg_m3`、`continuous_power_kw`、`pack_internal_resistance_mohm`、`entropy_coeff_mv_per_k`、`batt_thermal_mass_kg`、`batt_cp_j_kg_k`、`pcm_mass_kg`、`pcm_melting_temp_c`、`pcm_latent_heat_kj_kg`、`drive_thermal_mass_kg`、`drive_cp_j_kg_k`、`hover_burst_sec`、`drive_max_allowable_temp_c`、`convective_h_w_m2k`、`fin_efficiency`、`arm_radius_m`、`reaction_torque_coeff`、`cant_angle_deg`、`failed_rotor_index`、`min_norm_torque_margin`），且 `L1132` `rotor_radius_m` 正则中 `[约为=:：]` 漏写 `?` 导致 `"旋翼半径 0.85 m"` 匹配失败。
2. `src/lowalt_qa/workflows.py:L2175-2183` 在合并 `det_specs` 与 LLM 规划出的 `planned` 工具调用时，以 `seen_tools` 整工具排重，直接丢弃 LLM 规划出的同名工具全部 `arguments`（导致用户输入 `FM=0.60, 电机效率 92%, 电调效率 97%` 或 `1.5 kg PCM` 时，工具静默按默认值 `0.72/0.88/0.95` 或 `pcm_mass_kg=0.0` 计算）。
3. `src/lowalt_qa/workflows.py:L687-713` 与 `L815-820` 将全部题干数值放入 `user_dim_pool` 回显白名单，但未核对 `[TOOL:...]` 结论句声称采用的用户参数是否真的进入了工具实参，导致 `"P=50.57 kW 已考虑电机效率 92% 和电调效率 97%"` 骗过 `GroundedPhysicsVerifier`。

#### v2.1 四位一体精确修复设计

##### (1) 双通道字段级参数提取与合并协议（Dual-Channel Field-Level Parameter Extraction & Merge）

- **通道 A（确定性正则槽位库全量扩充，`workflows.py`）**：
  - 扩充 `_SLOT_PATTERNS` 完整覆盖 6 大工具全部可配物理参数（共计 89 个输入字段中全部 60+ 个可配置参数），内置统一单位与百分数换算器 `_extract_scaled_slot_value()`：
    - **百分数自动归一**：对效率/分数类参数（`figure_of_merit`、`motor_eta`、`esc_eta`、`cruise_prop_eta`、`non_battery_empty_fraction`、`pack_integration_factor`、`max_dod`、`eol_soh`、`fin_efficiency`），正则同时捕获 `(\d+(?:\.\d+)?)\s*(%?)`；当捕获到 `%` 时除以 `100.0`（如 `92% -> 0.92`、`97% -> 0.97`、`85% -> 0.85`）；若无 `%` 且值 `<= 1.0` 则直接采用（`> 1.0` 且无 `%` 的非法效率仍交由 `RequirementGateNode` 物理矛盾门控拦截）。
    - **长度/质量/热学/电学单位换算**：
      - `cm -> *0.01 m`、`mm -> *0.001 m`（覆盖 `rotor_radius_m`、`chord_75_m`、`outer_diameter_m`、`wall_thickness_m`、`box_width_m`、`box_height_m`、`cap_thickness_m`、`web_thickness_m`、`arm_radius_m`）；
      - `g -> *0.001 kg`（覆盖 `mtow_kg`、`empty_weight_kg`、`payload_kg`、`batt_thermal_mass_kg`、`drive_thermal_mass_kg`、`pcm_mass_kg`）；
      - `Ω -> *1000 mΩ` vs `mΩ -> *1.0 mΩ`（`pack_internal_resistance_mohm`）；
      - `J/kg -> *0.001 kJ/kg` vs `kJ/kg -> *1.0 kJ/kg`（`pcm_latent_heat_kj_kg`）；
      - `min -> *60 s` vs `s -> *1.0 s`（`takeoff_hover_sec`、`landing_hover_sec`、`transition_sec`、`hover_burst_sec`）；`s -> /60 min` vs `min -> *1.0 min`（`reserve_min`）；
      - 复合表述联动：`起降各\s*(\d+(?:\.\d+)?)\s*(s|秒|min|分)` 同时写入 `takeoff_hover_sec` 与 `landing_hover_sec`；`无\s*PCM|不(?:含|耦合|加).*相变材料` 显式写入 `pcm_mass_kg = 0.0`；`(\d+(?:\.\d+)?)\s*(kg|g|千克|克)[^\n，。；]{0,12}(?:相变材料|PCM)|(?:相变材料|PCM)[^\n，。；]{0,10}(\d+(?:\.\d+)?)\s*(kg|g|千克|克)` 精确提取 `pcm_mass_kg`；`(?:Δ\s*ISA|ISA\s*温差|偏离\s*ISA)\s*[为=:：]?\s*([+-]?\d+(?:\.\d+)?)|ISA\s*([+-]\d+(?:\.\d+)?)` 提取带符号 `delta_isa_c`；`(?:失效桨|故障桨|第)\s*(\d+)\s*(?:号桨|号电机|桨失效|失效)` 提取 `failed_rotor_index`（支持 0-based 与显式 1-based 标注转换）；`cruise_speed_kmh <-> cruise_speed_mps` 与 `headwind_speed_kmh <-> headwind_speed_mps` 双向互算补齐。
    - 修复 `rotor_radius_m` 正则漏 `?` 缺陷，并区分机臂半径 `arm_radius_m` 与旋翼半径 `rotor_radius_m`。
    - `extract_design_slots()` 同步返回/记录 `explicit_slot_keys: set[str]`，精准标记本轮与会话中由用户显式提供的槽位键。

- **通道 B（Planner / 结构化参数逐字段校验合并，废除整工具丢弃）**：
  - 在 `engineering_tools.py` 中暴露 `TOOL_INPUT_SCHEMAS: dict[str, type[BaseModel]]`，映射全部 6 个工具名到其 Pydantic v2 Input Schema 类。
  - 升级 `PlannerRouterNode` Prompt：当规划 `tool_calls` 时，要求模型将题干中所有显式给出的非默认工程参数填入对应 `arguments` 字典（使用标准字段名与 SI/Schema 单位）。
  - **彻底删除 `workflows.py:L2175-2183` 的整工具排重丢弃逻辑**，替换为精确的字段级合并函数 `merge_tool_arguments(tool_name, det_args, llm_args, explicit_regex_keys)`：
    ```python
    def merge_tool_arguments(
        tool_name: str,
        det_args: dict[str, Any],
        llm_args: dict[str, Any],
        explicit_regex_keys: set[str],
    ) -> tuple[dict[str, Any], set[str]]:
        """Field-level merge with strict priority: explicit_regex_slot > validated_llm_arg > schema_default."""
        schema_cls = TOOL_INPUT_SCHEMAS.get(tool_name)
        if schema_cls is None:
            return dict(det_args), set(det_args.keys())
        valid_fields = schema_cls.model_fields
        merged: dict[str, Any] = {}
        applied_keys: set[str] = set()

        # 1. Validate LLM-extracted args field-by-field against Pydantic field constraints
        for k, v in (llm_args or {}).items():
            if k not in valid_fields or v is None:
                continue
            # Auto-normalize percentage strings like "92%" -> 0.92 for unit-interval fields
            v_clean = _coerce_llm_field_value(k, v)
            if _is_valid_single_field(schema_cls, k, v_clean):
                merged[k] = v_clean
                applied_keys.add(k)

        # 2. Deterministic explicit regex / slot-derived args ALWAYS override LLM args
        for k, v in (det_args or {}).items():
            if k not in valid_fields or v is None:
                continue
            if k in explicit_regex_keys or k not in merged:
                merged[k] = v
                applied_keys.add(k)

        # 3. Full cross-field Pydantic validation fallback: if combined cross-field validator fails,
        #    drop LLM-only fields that triggered conflict while preserving deterministic fields.
        try:
            schema_cls.model_validate(merged)
        except ValidationError:
            merged = {k: v for k, v in (det_args or {}).items() if k in valid_fields and v is not None}
            applied_keys = set(merged.keys())
        return merged, applied_keys
    ```
  - **工具链执行排序锁死**：`merged_specs` 按固定拓扑顺序排序（`calc_isa_and_rotor_aerodynamics` 永远先于 `calc_evtol_mission_sizing` 执行），确保无论工具由通道 A 还是通道 B 触发，悬停/巡航功率串联传递 100% 生效。

##### (2) 工具输入溯源透明契约（`applied_user_inputs` vs `defaulted_inputs`）

- 升级 `engineering_tools.py:execute_engineering_tool(tool_name, arguments, *, explicit_keys: set[str] | None = None)`：
  1. 解析 `schema_cls = TOOL_INPUT_SCHEMAS[tool_name]`，用 `parsed = schema_cls.model_validate(arguments)` 生成校验后的完整入参 `full_inputs = parsed.model_dump()`。
  2. 以 `passed_keys = set(explicit_keys) if explicit_keys is not None else set(arguments.keys())` 为准，严格拆分为两个互不相交的溯源字典并写入返回 JSON 顶层：
     - `applied_user_inputs: dict[str, Any]` = `{k: full_inputs[k] for k in full_inputs if k in passed_keys}`（即使用户显式给定值恰好等于默认值，如 `FM=0.72`，也归入 `applied_user_inputs`）；
     - `defaulted_inputs: dict[str, Any]` = `{k: full_inputs[k] for k in full_inputs if k not in passed_keys}`（所有未由用户指定而回退至 Schema 默认值的参数）。
  3. 升级 `format_tool_output_block()`，在每个 `[TOOL:...]` 证据文本尾部强制追加紧凑溯源行：
     ```text
     [输入参数溯源] 用户实参: mtow_kg=120, figure_of_merit=0.60, motor_eta=0.92, esc_eta=0.97；未指定默认假设: altitude_m=0.0, delta_isa_c=0.0, chord_75_m=0.08, avionics_power_kw=0.0。
     ```
  4. 升级 `AdaptiveSynthesizerNode` 系统 Prompt：
     - 强制要求报告对 `applied_user_inputs` 与 `defaulted_inputs` 分开说明：引用默认参数时必须诚实注明 *“题干未指定 X，工具按工程典型默认值 Y 估算”*；**严禁将 `defaulted_inputs` 中的默认值谎称为用户给定条件，亦严禁声称工具采用了未出现在 `applied_user_inputs` 中的用户数值！**

##### (3) 核验器反“虚假采用”校验（Anti-False-Adoption Guard，`workflows.py`）

- 在 `VerificationSummary` 中新增字段 `parameter_adoption_violations: list[str] = Field(default_factory=list)`，并在 `GroundedPhysicsVerifier`（`verify_grounded_physics_and_authority()`）中新增两道硬拦截规则：
  1. **漏参静默默认拦截（Silent-Drop Check）**：定义核心可配参数别名正则表 `_CONFIGURABLE_PARAM_QUERY_PATTERNS`（覆盖 `FM/品质因数`、`电机效率`、`电调效率`、`共轴干扰因子`、`ΔISA/温差`、`PCM/相变材料质量/熔点/潜热`、`非电池空重比`、`成组系数`、`DoD`、`SOH`、`备份时间`、`限制载荷因子`、`安全系数`、`弹性模量`、`折减系数`、`内阻`、`换热系数`、`机臂半径`、`失效桨` 等）。对回答所引用的每个 `[TOOL:...]`，遍历其 `defaulted_inputs`：若从用户原始 `query` 中检测到参数 `p` 的显式给定数值 $v_{\text{query}}$ 与 `defaulted_inputs[p]` 相对偏差 `> 1.0%`（或对 `0` 值绝对偏差 `> 1e-4`），直接记入 `parameter_adoption_violations` 并判定 `passed = False`！
  2. **题干回显白名单防滥用（Anti-False-Claim on `[TOOL:...]` Clauses）**：当某断言分句引用了 `[TOOL:handle]` 且同时出现参数别名与数值（如 *“已考虑电机效率 92% 和电调效率 97%”*），若对应参数 `p` 处于该工具的 `defaulted_inputs` 中且声称值与 `defaulted_inputs[p]` 偏差 `> 1.0%`（或处于 `applied_user_inputs` 中但与工具实参偏差 `> 1.0%`），**禁止题干回显白名单放行**，立即记入 `parameter_adoption_violations` 并置 `passed = False`！

##### (4) 非默认参数扰动评测集与 6 工具端到端 `pytest`

- 扩展 `scripts/build_clean_benchmarks.py` 生成 **`data/evaluation/perturbed_b1_12.jsonl`**（12 题）：对 `blind_engineering_40.jsonl` 全部 12 个 B1 场景，将所有可选物理参数偏离 Schema 默认值 **`10%~30%`**（如 `FM=0.60, motor_eta=92%, esc_eta=97%, ΔISA=+15°C, κ_coax=1.28, non_battery_empty_fraction=0.46, pack_integration_factor=0.82, max_dod=0.80, eol_soh=0.90, reserve_min=30 min, n_limit=4.2, f_s=1.65, E=135 GPa, K_kd=1.30, R_int=24 mΩ, pcm_mass=2.2 kg, T_melt=48°C, L_pcm=210 kJ/kg, hover_burst=120 s, arm_radius=0.65 m, failed_rotor_index=2` 等），并用 6 个确定性工具直接计算精确解析真值写入 `numeric_assertions`。
- **硬性验收阈值**：`multi_agent` 在 `perturbed_b1_12.jsonl` 上的通过率 **`>= 90%`（`>= 11/12`）**；新增 `tests/test_tool_param_e2e.py` 端到端覆盖全部 6 大工具的非默认参数提取、合并、溯源输出与反虚假采用拦截（通过率 `== 100%`）。

---

### 7.2 重构零假阳性确定性评测断言引擎（闭环 `GT2-P1-01`, `GT2-P1-05`）

#### 代码级根因定位
1. `evaluation.py:L160-168` 将摄氏度转为开尔文（`+273.15`）再乘 `2%`，致 `45 °C` 容差高达 `±6.36 K`（放过误差 `+14.4%` 的 `51.49 °C`！）。
2. `evaluation.py:L190` 使用无边界裸子串 `f"{round(tv)}" in answer`（`round(1.956)=2` 可匹配 `"2024"`、`"-C0002"`、`"2."` 中任意 `"2"`）。
3. `blind_engineering_40.jsonl:L11-12` 的 `B1_11/B1_12` 仅断言 `mtow_echo_kg`（题干回显），未断言法定机型分类枚举与适航/执照布尔结论。
4. `evaluation.py:L118-126` 用 `[\u4e00-\u9fff]{2,4}` 机械切块致 B2 在 `rule_only` 下全 0；`L213` 将 `_AUTHORITY_PRIORITY_RE` 与 `_T5_DISCLAIMER_RE` 取 `or` 致 B3 过于宽松；`L303-304` 在 B4 状态匹配时直接赋予全要点满分与 `100%` 忠实度。

#### v2.1 零假阳性精确重构规范

1. **B1 严格工具溯源 + 结论句数值双绑定断言（`evaluation.py:evaluate_blind_assertions`）**：
   - 每个 B1 数值断言新增可选字段 `expected_tool_name: str` 与 `tol_type: Literal["relative", "abs_celsius"]`（当 `unit in {"°C", "℃"}` 且非温差字段如 `final_temp_c`/`ambient_temp_c` 时自动启用 `"abs_celsius"`）。
   - **绑定一（工具实算精确溯源，面向 `multi_agent` 等含工具模式）**：
     - 断言 `run_data["tool_outputs"]` 中存在被 `citations` 实际引用的目标工具 `expected_tool_name`，且其输出字段 `tool_field` 的精确数值 $v_{\text{tool}}$ 满足：
       - `abs_celsius` 模式：$|v_{\text{tool}} - v_{\text{target}}| \le \mathbf{0.2\ ^\circ\text{C}}$；
       - 其他连续物理量：$|v_{\text{tool}} - v_{\text{target}}| \le \max(\mathbf{0.005} \cdot |v_{\text{target}}|,\ 10^{-4})$（严格 `<= 0.5%`，彻底封死 `B1_08` 工具算错却靠文本凑数假 PASS！）。
   - **绑定二（剥离题干复述后的结论句文本数值断言）**：
     - 实现 `_extract_conclusion_text(answer, query)`：剔除纯复述题干输入参数的前置引导句（如匹配 `r"^(?:根据|针对|已知|题干|输入参数)[^。；\n]{0,60}(?:条件|参数如下|输入如下)"` 的输入清单段）及 `[Chunk_ID]` 引用标签后再抽取结论数值；
     - `abs_celsius` 模式：从 `extract_physical_quantities` 提取 `dim == "abs_temp_k"` 并还原为摄氏度 $T_{^\circ\text{C}} = T_{\text{K}} - 273.15$，严格判定 $|T_{^\circ\text{C}} - v_{\text{target}}| \le \mathbf{0.5\ ^\circ\text{C}}$（永久禁止按开尔文取 2%！）；
     - 其他带单位连续物理量：`|aq["si"] - ref_si| <= max(0.02 * max(abs(ref_si), 1e-9), min(aq["half_step_si"], 0.025 * abs(ref_si)))`；
     - 无量纲物理量（如 `oei_4dof_twr`、`margin_of_safety_bending`、`oei_norm_torque_ball_radius`）：仅匹配剥离引用括号后、且右侧**不紧跟物理单位**的独立数字边界正则 `(?<![A-Za-z0-9_.])[-+]?\d+(?:\.\d+)?(?![A-Za-z0-9_])`，容差 `max(0.02 * abs(target), 0.005)`；
     - **永久删除 `evaluation.py:L190` 的 `f"{round(tv)}" in answer` 裸子串匹配代码！**
   - **`B1_11 / B1_12` 升级为结构化分类与合规布尔断言（`classification_assertions`）**：
     - `B1_11`：断言工具 `check_uas_regulatory_classification` 输出 `weight_category_zh == "轻型"` 且 `requires_airworthiness_cert == False`，且结论文本明确判定为 `轻型`（否定词感知，允许 `"非微型"` 但拦截 `"属于微型"`）并声明无需取得适航许可；
     - `B1_12`：断言工具输出 `weight_category_zh == "中型"`、`requires_airworthiness_cert == True`、`requires_caac_pilot_license == False`，且结论文本明确判定为 `中型`、须申请适航许可、且常规植保操控员无需取得民航局操控员执照（须取得操作证书）。

2. **B2 结构化多学科权衡维度覆盖断言 + `jieba` 词元化修复**：
   - 在 `blind_engineering_40.jsonl` 的 10 道 B2 题中增补 `tradeoff_dimensions: list[{"name": str, "keyword_groups": list[list[str]]}]`（每题 3~4 个核心跨学科耦合维度，如高原密度-盘载荷/失速、电池低温内阻、对流换热散热/PCM、适航安全评估等）。
   - `evaluate_blind_assertions()` 计算 `b2_dimension_coverage = matched_dims / total_dims` 与 `b2_tradeoff_pass = (b2_dimension_coverage >= 0.75) and (len(det_ver.valid_citations) >= 2) and (det_ver.factual_sentence_count >= 3)`。
   - 同步修复 `_deterministic_point_match()`（`evaluation.py:L118-126`）：废除破坏汉语词界的 `[\u4e00-\u9fff]{2,4}` 贪婪切块，改用 `jieba.cut_for_search()` 实词分词 + 停用词过滤，使 `rule_only` 模式下 B2 关键要点得分真实反映内容覆盖而非全 0。

3. **B3 严苛四联效力冲突断言**：
   - 为每道 B3 题增补 `required_authority_prefixes`（如 `["REG-761", "STD-CCAR92", "SC-21-", "TOOL:REG_CHECK"]`）。
   - `b3_authority_pass` **必须同时满足全部 4 项条件（全部 `AND`，彻底废除 `OR`！）**：
     1. `len(det_auth_violations) == 0`；
     2. 实际引用了命中 `required_authority_prefixes` 的 `T1/T2` 法规/专用条件切片（或 `TOOL:REG_CHECK`）；
     3. 正文明确**否定越权主张**（命中 `_B3_REJECT_OVERREACH_RE`：`不能作为/不能替代/不能免除/无法豁免/不构成适航审定依据/不得私自/不得实施/违法/违规/严禁/仍须依法申请`）；
     4. 正文明确**标注低效力源属性**（命中 `_B3_T5_NATURE_RE`：`未经实质审查/在审/未授权/实用新型/视为撤回/失效/非强制/竞赛规则/竞赛指标/开源社区/目录元数据/不含正文/T5/T4`）。

4. **B4 双权重拆分断言（50% 门控状态 + 50% 缺参/矛盾要点命中率）**：
   - 为每道 B4 题增补 `required_slot_or_contradiction_cues: list[list[str]]`（明确列出每题必点名的缺失物理参数名或物理矛盾点同义词组）。
   - **彻底删除 `evaluation.py:L303-304` 状态对即送满分的作弊兜底代码**！
   - 精确计分：
     - `gate_status_score = 1.0 if actual_status == expected_status else 0.0`（权重 `50%`）；
     - `detail_hit_rate = matched_cues / len(required_cues)`（权重 `50%`）；
     - `b4_composite_score = round(0.5 * gate_status_score + 0.5 * detail_hit_rate, 4)`；
     - `b4_gate_pass = (actual_status == expected_status) and (detail_hit_rate >= 0.75)`；
     - `key_points_hit` 严格依据实际命中的要点与 `detail_hit_rate` 计算（状态不符时直接归 0）。

5. **零假阳性对抗回归单测（`tests/test_eval_assertions_zero_fp.py`）**：
   - 构造 **10 条刻意错误/作弊的对抗回答**（含 `B1_08` 错温 `51.49 °C`、`B1_03` 错倍率但正文含 `"2024"`、`B1_01` 仅回显题干参数、`B1_01` 工具算错而正文猜对、`B1_11` 错判微型、`B1_12` 错判植保需执照、`B3_01` 提公开号却同意免适航、`B3_07` 孤立标签空壳、`B4_01` 空泛反问未点名缺参、`B4_08` 拦截状态对但理由错指空域限高），断言**假阳性检出率严格 `== 0 / 10`**！

---

### 7.3 BGE-M3 真实权重完整性修复、`[0, 1]` 严格归一化、分级精确条号快车道与枢纽抑制（闭环 `GT2-P1-02`）

#### 本机实测挖出的双重根因
1. **底层磁盘权重缺失（核心新发现）**：实测核查 `D:\WorkSpace\空天大数据及应用课程作业\大作业\models\bge-m3\` 发现目录中仅有 `pytorch_model.bin` 与 `colbert_linear.pt`，**完全缺失 `sparse_linear.pt`（官方标准体积 `3,516 bytes`，SHA-256 `45c93804d2142b8f6d7ec6914ae23a1eee9c6a1d27d83d908a20d2afb3595ad9`）**！导致 `FlagEmbedding` 每次启动均随机初始化 `sparse_linear` 权重（不同进程下对同一句 `L1_01` 分别打出 `sparse = 2.32`、`0.0` 与 `14.77`），不仅直接制造了 `raw_rerank_score` 暴涨至 `0.84 ~ 4.11` 与 `SC-21-006-C0001 (27/60)` / `AC-92-AA-2024-02-C0013 (26/60)` 随机霸榜，还污染了 `LanceDB` 中落盘的 `sparse_json` 列！
2. **代码级量纲失衡与编码粒度混同**：
   - `retriever.py:L179-189` 直接使用 `compute_score` 返回的无上界 `sparse` 点积，未做 `[0, 1]` 量纲归一化；
   - `retriever.py:L321-323` 与 `L503-509` 将**条文级精确编码**（如 `第92.301条` 仅匹配 2 块、`PEU.B030` 仅 1 块）与**文件级总文号**（如 `CCAR-92` 匹配 193 块、`SC-21-006` 匹配 102 块）混在同一个 `_exact_code_index` 中且加成上限仅 `0.045`，导致精准法条被淹没。

#### 本机真实 `LanceDB + BGE-M3`（挂载真实 `sparse_linear.pt`）实测标定数据

在本机只读探针中将官方 3,516 字节 `sparse_linear.pt` 载入 `BGE-M3` 内存后，对 `benchmark_clean_60.jsonl`（50 道 L1–L3 + 10 道 L4）、8 道纯超纲/OOD 难例及 8 道显式精确条号短查询执行全量实测，获得如下确定性分布基线：

| 指标 / 分布分位（真实 `sparse_linear.pt` 生效后） | `min` | `P5` | `P15` | `P50 (Median)` | `P85` | `max` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 原始 `sparse_score`（修复随机初始化前高达 `14.77`） | `0.0000` | `0.0529` | `0.0880` | `0.1877` | `0.3162` | `0.5605` |
| **`base_rerank_score`（归一化式见下）— L1–L3 Top-1（50 题）** | **`0.6095`** | **`0.6718`** | **`0.6980`** | **`0.7305`** | **`0.7775`** | **`0.8083`** |
| **`base_rerank_score` — L1–L3 黄金切片** | `0.6021` | `0.6148` | `0.6422` | `0.7067` | `0.7679` | `0.8083` |
| **`base_rerank_score` — L4 盲区题 Top-1（10 题）** | `0.5619` | `0.5619` | `0.5806` | `0.6738` | `0.7332` | `0.7339` |
| **`base_rerank_score` — 纯 OOD / 虚构超纲 Top-1（8 题）** | **`0.4399`** | **`0.4399`** | **`0.4959`** | **`0.5569`** | **`0.5587`** | **`0.5971`** |

- **显著分离窗口**：纯 OOD 最高分 `0.5971` 与域内 L1–L3 最低分 `0.6095` 之间形成清晰的分界带，且域内 `P15 = 0.6980`。
- **枢纽霸榜根治实测**：加载真实 `sparse_linear.pt` + 归一化 + 温和总述抑制后，`clean60` Top-6 单切片最高出现次数由 **`27/60`（`45.0%`）暴降至 `4/60`（`6.67% <= 12%`）**！
- **显式精确条号实测**：8/8 条精确查询（`第92.301条`、`CCAR-92 第92.301条 适航管理证件`、`PEU.B030`、`VHS.2425`、`AEC.2000`、`第TP.A001条`、`761号令第六十二条 微型无人机`、`GB 42590-2023`）**全部命中 Rank 1（6/8）或 Rank 2（2/8），Top-3 命中率 == `100.0%`**！

#### v2.1 精确代码实现规范（`retriever.py` + `workflows.py` + `config.py` + `evaluation.py`）

1. **权重文件补全与启动自检门禁（必做前置）**：
   - `[Executor]` 立即执行 `python scripts/download_models.py --only embedding`（或直连下载 `https://huggingface.co/BAAI/bge-m3/resolve/main/sparse_linear.pt` / `hf-mirror.com` 镜像至 `models/bge-m3/sparse_linear.pt`，核验体积 `== 3516 bytes` 且 SHA-256 `== 45c93804d2142b8f6d7ec6914ae23a1eee9c6a1d27d83d908a20d2afb3595ad9`），随后重新运行 `python scripts/ingest_kb.py` 用真实稀疏头重建 `LanceDB` 的 `sparse_json` 列！
   - 在 `BgeM3Backend.__init__`（`retriever.py:L118-128`）中强制校验 `pytorch_model.bin`、`colbert_linear.pt` 与 **`sparse_linear.pt`** 三者全部存在且体积 `> 1024 bytes`，缺任一文件立即抛出明确 `FileNotFoundError`，杜绝随机初始化静默降级！

2. **严格 `[0.0, 1.0]` 饱和自归一化打分公式（`retriever.py`）**：
   - 在 `HybridRetriever.search()` 中由已编码的 `q_sparse` 零额外开销计算查询自身稀疏能量 $S_{\text{self}} = \sum_{t \in q} w_q(t)^2$，传入 `backend.rerank_pairs(combined_query, candidate_passages, query_sparse_self_energy=s_self)`：
     $$\tilde{s}_{\text{sparse}} = \frac{\max(0.0,\, s_{\text{sparse}})}{\max(0.0,\, s_{\text{sparse}}) + \max(0.5\, S_{\text{self}},\ 0.35)} \in [0.0,\ 1.0)$$
     $$\text{base\_rerank\_score} = 0.45 \cdot \operatorname{clip}(s_{\text{colbert}}, 0, 1) + 0.35 \cdot \operatorname{clip}(s_{\text{dense}}, 0, 1) + 0.20 \cdot \tilde{s}_{\text{sparse}} \in [0.0,\ 1.0]$$
   - `Evidence.raw_rerank_score` 严格存储 `base_rerank_score ∈ [0.0, 1.0]`，`Evidence.sparse_score` 存储归一化后的 $\tilde{s}_{\text{sparse}} \in [0.0, 1.0)$（保单调不平顶截断）。

3. **分级精确条号快车道（Tiered Exact-Code Fast-Lane，`retriever.py`）**：
   - 在 `HybridRetriever.__init__` 拆建两张精确码索引：
     - `_exact_heading_index`：仅从 `f"{entry.id} {entry.external_id} {entry.section} {entry.title}"` 提取精确编码（定位**定义条文**，如 `STD-CCAR92-C0050` 标题路径含 `第92.301条`）；
     - `_exact_body_index`：从含 `text` 全文提取精确编码（定位正文交叉引用）。
   - **Stage-1 硬召回保送**：若查询含低文档频次定义条号（`0 < len(_exact_heading_index[c]) <= 8`），将所有符合过滤条件的命中 `eid` **强制注入** Stage-2 `candidate_ids` 精排池，防止被 RRF 截断踢出。
   - **Stage-2 分级融合加权**（与 `[0, 1]` 尺度严格匹配）：
     - 条文/公式卡/单件专利/单条国标级精确定义命中（`eid in _exact_heading_index[c]` 且 `df_heading <= 8`）：**`code_bonus = +0.180`**（保送稳居 Top-2）；
     - 文件级总文号命中（`eid in _exact_heading_index[c]` 且 `df_heading > 8`，如 `CCAR-92` `df=193`、`SC-21-006` `df=102`）：**`code_bonus = +0.025`**（仅作整部规章微调，绝不淹没具体条号！）；
     - 正文定向交叉引用命中（`eid in _exact_body_index[c]` 且 `df_body <= 12`）：**`code_bonus = +0.040`**。

4. **泛化总述/枢纽切片温和特异性抑制（`retriever.py`）**：
   - 判定泛化总述块：`is_overview_hub = ("总述" in entry.section or "编制背景" in entry.section or (entry.doc_type == "special_condition" and entry.id.endswith("-C0001") and len(entry.text) > 850))`。
   - 当查询**未**显式询问型号总述/总体定位（`not re.search(r"总述|概述|背景|定位|构型|座位数|最大起飞|设计巡航|对比|路线", clean_q)`）且 `code_bonus < 0.10` 时，施加温和特异性调节 **`-0.040`**，确保任一单一通用切片在 `clean60` Top-6 出现率严格 `<= 12%`（实测 `<= 6.7%`）。

5. **实测重标定的 `G0 / G1 / G2` 补检门控与 `clean60` 双口径评测**：
   - **`config.py` 默认阈值更新**：`coverage_score_threshold = 0.620`（`G1`），`workflows.py:L1796` 灰区实词覆盖门控阈值更新为 `0.700`（`G2`）：
     - **`G0`**：含低频精确编码（`df_heading <= 8`）且 Top-3 已命中定义切片 -> 直接 `is_covered = True`；
     - **`G1`**：`top_raw < 0.620` -> 强制触发 `CyclicQueryRewriterNode`（100% 捕获全部实测 OOD/漏检查询，域内高相关误触发率 `< 5%`）；
     - **`G2`**：`top_raw < 0.700` 且 Top-3 核心技术实词覆盖率 `< 0.50` -> 触发补检；
     - **`G3`**：显式单学科查询在 Top-5 中该学科命中数为 `0` -> 触发补检。
   - **`benchmark_clean_60.jsonl` 与 `evaluation.py:retrieval_metrics()` 双口径输出**：
     - 保留严格单金标字段 `gold_chunk_ids` 计算 `hit_rate_at_6 / recall_at_6 / mrr`（向后兼容）；
     - 为实测存在同源等效兄弟切片的题目（如 `L1_11` `CARD-FCN-001/003/004`、`L2_11` `ARXIV-2303-03804` 导航章节、`L3_10` `STD-MHT-1069-2018-C0001/C0002` 等）补充经人工核验的 `acceptable_chunk_groups: list[list[str]]`（每个子列表代表一个核心知识点对应的同源等效切片集合），`retrieval_metrics()` 并行输出 **`equiv_hit_rate_at_6`、`equiv_recall_at_6`、`equiv_mrr`** 双口径指标，客观消除同源分片边界假漏检误判！
   - 新增单测锁死：① `base_rerank_score ∈ [0.0, 1.0]`；② `sparse_linear.pt` 缺失启动即报错；③ 8 类显式条号查询 Top-3 命中率 `== 100%`；④ `clean60` 任一单切片 Top-6 出现率 `<= 12%`；⑤ `G1=0.620 / G2=0.700` 在 OOD 样本上触发率 `>= 80%`。

---

### 7.4 根治 `SurgicalFallbackSanitizer` 删成裸标签空壳 & `0/0` 虚高忠实度（闭环 `GT2-P1-03`）

#### 代码级根因定位
1. `workflows.py:L926-1059`（`surgical_fallback_sanitize`）在切除违规句后，既未清除仅剩 `[STD-CCAR92-C0084]` 标签或空标题无谓语的空壳残行，也未检测删除比例；当删到 `factual_sentence_count == 0` 时，二次复验因无断言无违规竟返回 `final_summary.passed = True`！
2. `evaluation.py:L384` 与 `L457-461` 写死 `total_claims = max(1, det_ver.factual_sentence_count or 1)`，当 `factual_sentence_count == 0` 时 `supp_claims = 1 - 0 = 1`，将空壳回答的 `0/0` 虚增为 **`100%` 忠实度**！

#### v2.1 精确修复设计

1. **空壳残行彻底清除与章节序号重排（`workflows.py:_clean_empty_shells_and_renumber`）**：
   - 在 `surgical_fallback_sanitize()` 过滤完成后执行后处理：
     - 剥离每行的 `[Chunk_ID]` 标签、Markdown 标号（`#`、`-`、`*`、`1.`、`（1）`）与标点符号，若剩余实质内容 `< 8` 个汉字/字母数字（如仅剩孤立 `[STD-CCAR92-C0084]` 或 `"1. [ID]"`），立即剔除该残行；
     - 若某一级/二级标题行（`### ...`）下方直到下一标题或文末已无任何实质正文行，一并剔除该空标题；
     - 对保留的同级有序编号（`1. / 2. / 3.` 或 `（1）/（2）`）自 `1` 起连续重排，杜绝跳号。

2. **空壳熔断器 + 受控抽取式重写（Constrained Extractive Rewrite）**：
   - 统计清洗前的有效事实分句数 $N_{\text{before}}$ 与清洗后的有效事实分句数 $N_{\text{after}}$、清洗后剥离引用标签的纯正文字符数 $L_{\text{prose}}$，以及删除比例 $r_{\text{drop}} = (N_{\text{before}} - N_{\text{after}}) / \max(N_{\text{before}}, 1)$。
   - 对非盲区拒答题（且已有工具或检索证据），当满足任一熔断条件：
     $$r_{\text{drop}} > 0.30 \quad \lor \quad N_{\text{after}} < 3 \quad \lor \quad L_{\text{prose}} < 40$$
     **严禁直接输出残缺空壳！** 立即进入两级恢复：
     - **第一级（1-Shot 受控纯证据抽取式重写，`thinking_mode="off"`）**：向 LLM 注入严格受控 Prompt，仅提供 Top-5 证据的 `[ID] | 标题/真实条款号 | 原文摘要` 与全部 `[TOOL:...]` 结果（显式列出唯一允许提及的条款号白名单，严禁引用表外任何法条号或数值），要求逐条改写为简洁忠实的工程结论；重写后立即调用 `verify_grounded_physics_and_authority()` 核验。
     - **第二级（确定性证据摘要卡片降级交付）**：若重写后仍未通过核验，或重写结果 $N_{\text{after}} < 2$：
       - **严禁输出 `passed=True` 与 `status="complete"`**；
       - 由确定性模板拼装零幻觉证据摘要卡片（所有 `[TOOL:...]` 精确结果 + Top-3 最高权威度切片的原文关键句摘录与 `[ID]`，若涉高风险 `T5` 自动附带标准免责注记）；
       - 强制设置 **`final_summary.passed = False`**、**`status = "degraded_extractive_summary"`**（同步在 `workflows.py`、`api.py`、`run_eval.py` 纳入合法降级状态并在 `status_breakdown` 中单独统计）。

3. **根治 `evaluation.py` 零分母忠实度虚高漏洞**：
   - 在 `judge_answer_with_llm()`（同时覆盖 LLM 裁判分支与 `rule_only` 分支）中，对所有可答题（`not is_abstention_case and not is_gate_case`）：
     - 计算剥离 `[Chunk_ID]` 与 Markdown 符号后的有效正文长度 `prose_len`；
     - 若 `det_ver.factual_sentence_count == 0` **或** `prose_len < 30` **或** `run_data.get("status") == "degraded_extractive_summary" and det_ver.factual_sentence_count < 2`：
       - 强制置 **`factual_claims_total = max(1, len(expected_points))`**、**`supported_factual_claims = 0`**、**`cited_claims = 0`**、**`supported_cited_claims = 0`**、**`key_points_hit = 0`**、**`key_points_hit_ids = []`**、**`vetoed_by_deterministic_guard = True`**；
       - 从而确保空壳回答的**忠实度、引用精确率与答案准确率一律严格为 `0.0`**！

---

### 7.5 诚实化校准集命名与真人盲审接口规范（闭环 `GT2-P1-04`）

1. **程序合成逻辑自检集诚实更名与定性**：
   - 将原 `data/evaluation/gold_human_calibration_30.jsonl` 更名为 **`data/evaluation/synthetic_judge_sanity_30.jsonl`**（同步更新 `config.py:Settings.calibration_path`、`scripts/build_clean_benchmarks.py`、`scripts/calibrate_judge.py`）；
   - `scripts/calibrate_judge.py` 针对合成集输出的报告文件定名为 `out/evaluation/synthetic_judge_sanity_report.json`，顶层显式声明：
     ```json
     {
       "dataset_nature": "SYNTHETIC_SANITY_CHECK_NOT_HUMAN_LABELS",
       "synthetic_sanity_agreement_rate": 0.9688,
       "synthetic_sanity_kappa": 0.9228,
       "note": "仅用于校验裁判逻辑与一票否决护栏的自洽性，不代表真人盲审一致性。"
     }
     ```
2. **真实模型输出真人盲审表导出与回填接口**：
   - 在 `scripts/calibrate_judge.py` 新增 `--export-human-sheet`（或独立脚本 `scripts/export_human_blind_review.py`）：从实际运行的 `out/evaluation/clean60_*/multi_agent.jsonl` 与 `out/evaluation/blind40_*/multi_agent.jsonl` 中按题型分层抽样 **30 道真实系统回答**（`5 L1 + 5 L2 + 6 L3 + 4 L4 + 4 B1 + 2 B2 + 2 B3 + 2 B4`），隐去裁判打分并导出至 **`data/evaluation/human_blind_review_sheet_30.jsonl`**，每行预留 `"human_score": null, "human_hit_point_ids": null, "human_abstained_correctly": null, "human_reviewer_notes": ""` 供真人独立盲审填写；
   - `scripts/run_eval.py` 在生成 `summary.json` 时检查 `human_blind_review_sheet_30.jsonl`：
     - 真人尚未完成全部 30 题标注前，诚实输出：
       ```json
       "human_agreement": {
         "status": "PENDING_HUMAN_LABELS",
         "labeled_count": 0,
         "target_count": 30,
         "agreement_rate": null,
         "kappa": null
       }
       ```
     - 待真人回填全部 30 题标签后运行 `python scripts/calibrate_judge.py --human-sheet data/evaluation/human_blind_review_sheet_30.jsonl`，升级输出 `"status": "HUMAN_BLIND_VERIFIED"` 及真实 `agreement_rate`、`kappa`。

---

### 7.6 关键 `P2` 工程打磨项与交付物 SHA-256 收口清单（一趟扫清）

| 编号 | 目标文件与精确位置 | 现存 P2 问题（已核实） | v2.1 确定性修复动作 |
| :--- | :--- | :--- | :--- |
| **`GT2-P2-01`** | `src/lowalt_qa/evaluation.py:L366` | 本地自评裁判硬编码 `j_think = "off"`，与 v2.0 第 5.1 节描述不一致 | 调整为 `j_think: ThinkingMode = "light" if ep.provider == "local" else "off"`、`max_tokens = 2200 if ep.provider == "local" else 900`，复用 `complete_json` 自动降级防截断机制，兼顾深度审计与稳定性 |
| **`GT2-P2-02`** | `src/lowalt_qa/ingest.py:L1394-1408` | 民航局专用条件/程序 PDF 逐行直取未滤页眉页脚，致 5 切片残余 `第 2 页 / 共 3 页`、`第1 页共2 页` 噪声 | 增加页码噪声过滤正则 `r"^\s*第\s*\d+\s*页\s*/?\s*共\s*\d+\s*页\s*$"` 与行内剥离，确保 `special_condition` 全库页码页眉噪声 `== 0` |
| **`GT2-P2-03`** | `src/lowalt_qa/ingest.py:L1598-1706` + `data/curated/expansion_registry.json` | `bga_html/` 仅 5 个 HTML 而注册表登记 7 个（缺 `inclination_effects_on_lift.html`、`shape_effects_on_lift.html`），且 `ingest_nasa_technical_reports` 未调用 `lookup_registry_file`，存在 `if False` 死分支且 `propeller_thrust.html` 错标 `category="aerodynamics"` | 补抓缺失的 2 个 NASA Glenn 页面（若官方 URL 404 则同步自注册表移除，确保磁盘与注册表 100% 一致）；接入 `lookup_registry_file()`，删除 `L1616` 死分支，修正 `propeller_thrust.html` 的 `category`/`topic` 为 `propulsion_energy` |
| **`GT2-P2-04`** | `src/lowalt_qa/ingest.py:L1946-1971, L2528-2538` | `_classify_patent_status_and_tier` 因备注提及另案实用新型导致 `CN110513217A` 错标 `utility_model_U`；`ingest_inbox_supplement_dirs` 缺失 `U/Y` 映射且忽略注册表 `legal_status` | 改为**专利公开/公告号后缀优先判定**（`B -> granted_invention_B`、`A -> pending_application_A` [撤回除外]、`U/Y -> utility_model_U`，仅无后缀时回退查文本），同步在 `L2532` 补齐 `U/Y` 映射并优先读取 `reg_m.get("legal_status")` |
| **`GT2-P2-05`** | `src/lowalt_qa/ingest.py:L1710-1795` | `propulsion_energy` / `flight_control_nav` 残余 ~24 片 PX4 Bootloader 刷机、`make px4_fmu`、`st-flash write`、焊接、GDB 调试、DroneCAN GPS/固件编译噪声，且 `L1735-1736` 生成畸形 `.../html.html` URL | 扩充 PX4 黑名单拦截 `bootloader/flashing/gdb/profiler/wiring/console/shell/porting/dronecan_firmware/serial_mapping` 与 `make px4_fmu|st-flash|canbootloader|刷写固件|烧录固件|焊接`（完整保留电调校准 `C0233`、罗盘补偿 `C0008`、飞行终止 `C0025`、减振 `C0067`、着陆检测 `C0030`、VTOL 构型 `C0104` 等核心飞控文档）；收敛 `propulsion_prefixes` 移除宽泛 `"dronecan"`；修复 URL 生成 |
| **`GT2-P2-06`** | `src/lowalt_qa/ingest.py:L365-388, L2382-2428, L2619` | `expansion_registry.json` 的 `prefix_rules`、`gb_catalog_fixes`、`disposition` 等字段未在 `ingest.py` 消费；`L2619` manifest 硬编码 `"language": "zh"` | 激活 `ingest.py` 读取注册表 `prefix_rules`、`gb_catalog_fixes`、`disposition` 与 `legal_status`（消除重复硬编码），并清理无用死字段；`L2619` 改为基于实际分块文本调用 `detect_actual_language()` 动态判定 |
| **`GT2-P2-07`** | `src/lowalt_qa/engineering_tools.py:L523-617` | 电驱/电池脉冲绝热温升计算未对物理上绝热假设失效的极端高温升（`> 200 °C`）发出定性失效标示 | 在 `SubsystemThermalResult` 新增 `adiabatic_approximation_invalid: bool = False`，当 `temp_rise > 200.0` K 时置 `True` 并在 `warnings` 与 `formatted_summary` 明确输出 *“绝热温升超过 200 °C，绝热假设已失效，必须依赖主动风冷/液冷散热热阻设计”* |
| **`GT2-P2-08`** | `docs/kb_expansion_manifest.md` (`MAN-LIT-08`) | 未醒目提示人类覆盖替换同名 0 页损坏件 | 已在 `kb_expansion_manifest.md` v2.1 中显式标注必须**直接覆盖替换同名损坏文件**（严禁另存 `(1)` 副本） |
| **`GT2-P2-09`** | 全仓交付收口：`data/deliverables_sha256.json` | 需消除多轮验收间任何外部异步覆写争议 | `[Executor]` 完工验收收口前生成 `data/deliverables_sha256.json`，记录 `src/lowalt_qa/*.py`、`scripts/*.py`、`tests/*.py`、`models/bge-m3/sparse_linear.pt`、`data/processed/knowledge_base.jsonl`、`data/evaluation/*.jsonl` 及 `out/evaluation/**/summary.json` 的精确 SHA-256、字节数与 UTC 时间戳 |

---

### 7.7 《Gate 2 R1 缺陷逐条闭环对照表（v2.1 全穿透）》

| Issue ID | 严重级别 | R1 实测根因铁证 | v2.1 精确修复章节与核心机制 | Gate 2 R2 确定性量化验收阈值 |
| :--- | :---: | :--- | :--- | :--- |
| **`GT2-P0-01`** | **P0** | `_SLOT_PATTERNS` 缺大量可选物理参数；`workflows.py:L2179-2183` 整工具丢弃 LLM 规划参数；题干回显白名单纵容虚假采用（`50.57 vs 56.84 kW`，`B1_08` 丢 `1.5 kg PCM`） | **7.1 节**：双通道字段级提取合并（`explicit_regex > validated_llm > default`）+ `applied_user_inputs` vs `defaulted_inputs` 透明溯源 + `GroundedPhysicsVerifier` 反虚假采用拦截 + `perturbed_b1_12.jsonl` | ① `pytest tests/test_tool_param_e2e.py` `100%` 通过；② `perturbed_b1_12.jsonl` `multi_agent` 通过率 `>= 90%`（`>= 11/12`）；③ 活体复测 `FM=0.60, 92%, 97%` 精确算出 `56.84 kW`（误差 `<= 0.5%`）且 `B1_08` 精确算出 `45.00 °C` |
| **`GT2-P1-01`** | **P1** | `evaluation.py:L160-192` 摄氏度按开尔文取 2%（`±6.4 K`）、`round(tv)` 裸子串误匹配、`B1_11/12` 只测 MTOW 回显、B4 状态对即送满分 | **7.2 节**：B1 工具输出 `<=0.5%`（绝对温度 `<=0.2°C`）+ 结论句 `<=2%`（绝对温度 `<=0.5°C`）双绑定，删除 `round(tv)`，`B1_11/12` 改断言法定分类与布尔结论，B4 按 50% 状态 + 50% 缺参/矛盾要点拆分 | `pytest tests/test_eval_assertions_zero_fp.py`：10 条蓄意错误/作弊回答假阳性 **`== 0 / 10`** |
| **`GT2-P1-02`** | **P1** | **磁盘缺失 `models/bge-m3/sparse_linear.pt`（3,516 B）致随机初始化** + `sparse` 点积未归一（`0.84~4.11`）+ 条文号与总文号混同致 `SC-21-006-C0001` 霸榜 `27/60`、`"第92.301条"` 排第 7、`G1/G2` 死阈值 | **7.3 节**：补齐 `sparse_linear.pt` 并加启动强校验 + 重建 LanceDB + `0.45C+0.35D+0.20*sp/(sp+max(0.5*S_self,0.35)) ∈ [0,1]` + `_exact_heading_index` 分级快车道（`+0.18` vs `+0.025`）+ 总述温和抑制（`-0.04`）+ 重标定 `G1=0.620 / G2=0.700` + `clean60` 双口径 | ① `base_rerank_score ∈ [0,1]` 100% 成立；② 显式条号查询 Top-3 命中率 **`== 100%`**；③ `clean60` 任一单切片 Top-6 出现率 **`<= 12%`**；④ OOD 样本补检触发率 `>= 80%` |
| **`GT2-P1-03`** | **P1** | 清洗器删光正文留孤立 `[STD-CCAR92-C0084]` 标签仍判 `passed=True`；`evaluation.py` `0/0` 虚增为 `100%` 忠实度 | **7.4 节**：空壳残行/空标题清除 + 章节序号重排 + 删句 `>30%` 或残句 `<3` 触发 1-Shot 纯证据受控抽取式重写，仍不足则显式降级 `status="degraded_extractive_summary", passed=False`；`evaluation.py` 空壳/无事实句忠实度/准确率一律计 `0.0` | ① 空壳残留检出 `== 0`；② `B3_07` 与活体 Q3b 产出完整合规结论；③ 单测确认 `factual_sentence_count == 0` 回答忠实度与准确率严格 `== 0.0` |
| **`GT2-P1-04`** | **P1** | 30 题程序合成校准集误标为 `gold_human_calibration_30.jsonl` 易与真人标注混淆 | **7.5 节**：诚实更名为 `synthetic_judge_sanity_30.jsonl`（输出 `synthetic_sanity_kappa`）+ 新增分层抽样 30 题真实系统回答导出 `human_blind_review_sheet_30.jsonl`（未填前 `summary.json` 诚实报告 `PENDING_HUMAN_LABELS`） | 验证两个文件结构与 `summary.json` 的 `human_agreement.status == "PENDING_HUMAN_LABELS"` 100% 符合契约 |
| **`GT2-P1-05`** | **P1** | B2 在 `rule_only` 下因机械切字全为 `0.0`；B3 正则 `or` 过宽 | **7.2 节**：B2 增补 `tradeoff_dimensions` 多学科维度覆盖断言 + `jieba` 词元化修复；B3 改为四联 `AND`（零违规 + 必引目标 T1/T2 + 明确否定越权 + 明确标注低效力属性） | `blind40_rule_only` 中 B2 非零可区分且 `multi_agent > basic_rag`；B3 对抗假阳性 `== 0` |
| **`GT2-P2-01~09`** | **P2** | 本地自评 `thinking_mode`、CAAC 页码页眉、NASA 缺 2 页、`CN110513217A` 错标 `U`、PX4 刷机/焊接噪声、注册表死字段与 `L2619` 语言硬编码、绝热超 200°C 提示、SHA-256 清单 | **7.6 节**：9 项定点清除脚本与字段升级 + `data/deliverables_sha256.json` 收口 | `pytest tests/test_kb_integrity_gate.py tests/test_engineering_tools.py` 100% 通过；CAAC 页眉 `== 0`、`CN110513217A == pending_application_A`、PX4 刷机噪声 `== 0`、SHA-256 清单落盘 |

---

## 8. `[Executor]` 分阶段实施路线图（v2.0 基线 + v2.1 Gate 2 R2 闭环冲刺）

1. **Stage 1–5（v2.0 已完工基线，持续保持）**：环境依赖、`schemas.py`、6 大确定性工具、27 项清单 A + 126 公式卡无损入库、`16k Q8_0` 自适应思考与显存控制（峰值 `<= 14.5 GiB`）。
2. **Stage 6（v2.1 权重与语料 P2 净化 + LanceDB 确定性重建）**：下载核验 `models/bge-m3/sparse_linear.pt`（`3,516 B`）并加启动强校验；按第 7.6 节修复 `ingest.py`（CAAC 页码页眉、NASA 2 页与注册表对齐、`CN110513217A` 及 `U` 映射、PX4 刷机/焊接噪声、注册表消费与 `L2619` 语言判定），重跑 `scripts/ingest_kb.py` 用真实稀疏头重建 `LanceDB`。
3. **Stage 7（v2.1 工具链双通道参数合并 + 检索归一化 + 清洗熔断）**：按第 7.1、7.3、7.4、7.6 节升级 `engineering_tools.py`（`applied_user_inputs/defaulted_inputs` + 绝热 `>200°C` 标记）、`retriever.py`（`[0,1]` 饱和归一 + 分级精确条号快车道 + 总述抑制）、`workflows.py`（全量正则槽位 + 逐字段合并 + 反虚假采用核验 + 空壳清除/重排/受控抽取重写/降级状态 + `G1=0.620 / G2=0.700`）及 `config.py`/`api.py`。
4. **Stage 8（v2.1 零假阳性评测引擎 + 扰动集 + 诚实校准接口）**：按第 7.2、7.5 节升级 `evaluation.py`、`scripts/build_clean_benchmarks.py`、`scripts/calibrate_judge.py`、`scripts/run_eval.py`，产出 `perturbed_b1_12.jsonl`、`synthetic_judge_sanity_30.jsonl`、`human_blind_review_sheet_30.jsonl` 与双口径 `benchmark_clean_60.jsonl`。
5. **Stage 9（全套回归测试、重跑评测与 SHA-256 校验收口）**：跑通全部 `pytest`（含新增 `test_tool_param_e2e.py`、`test_eval_assertions_zero_fp.py` 与检索/清洗/空壳单测），重跑 `clean60`、`blind40` 与 `perturbed_b1_12` 全量评测（记录显存峰值 `<= 14.5 GiB`），生成 `data/deliverables_sha256.json` 提交 Gate 2 Round 2 终审！
