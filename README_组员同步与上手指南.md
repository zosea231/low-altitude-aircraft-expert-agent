# 低空飞行器设计领域专家智能体 — 组员同步与上手指南

> **GitHub 私有仓库**：`https://github.com/zosea231/low-altitude-aircraft-expert-agent`  
> **配套图文技术报告**：`docs/低空飞行器设计领域专家智能体_技术报告.md`（内置 6 张全功能实测截图 `docs/images/01_*.png`～`06_*.png`）  
> **安全说明**：本分享包与 GitHub 仓库均**不包含** `.env` 密钥、数 GB 本地模型权重及本地向量索引缓存，解压或克隆后按下方步骤几分钟即可完整复现运行。

---

## 一、项目目录结构一览

```text
低空飞行器设计领域专家智能体/
├── src/lowalt_qa/                 # 核心源码：问答主流程、6 大工程计算、混合检索、网页服务与前端界面
│   └── web/                       # 面向初学者的极简三入口网页（智能问答 / 常用计算 / 效果评测）
├── scripts/                       # 运维脚本：建库(ingest_kb.py)、下模型、启推理、启网页、评测与指纹校验
├── tests/                         # 9 个自动化测试模块（80 项功能、物理边界、网页与安全单测）
├── docs/                          # 图文版技术报告与 6 张全功能实测截图 (docs/images/)
├── data/
│   ├── processed/knowledge_base.jsonl  # 4,392 条已治理六大学科中英文知识切片（可直接一键重建索引）
│   ├── evaluation/                # 评测题库与盲评对照表
│   └── deliverables_sha256.json   # 53 项核心交付物防篡改指纹清册
├── out/evaluation/                # 12 题扰动 / 44 题盲测 / 60 题标准 / 4 题活体实测汇总结果
├── environment.yml                # Conda 依赖清单（Python 3.11）
├── .env.example                   # 环境变量配置模板（复制为 .env 后按需填写，切勿上传 .env）
├── README.md                      # 项目概览
├── README_组员同步与上手指南.md      # 本指南
└── HANDOFF.md                     # 完整验收基线与交接记录
```

---

## 二、第一步：拉取代码与一键安装 Conda 环境

### 1. 获取项目（二选一）
- **从分享包解压**：将 `低空飞行器设计领域专家智能体_组员分享包_20261207.zip` 解压至不含特殊权限限制的本地目录；
- **或从 GitHub 私有仓库克隆**（需仓库协作者权限）：
  ```powershell
  git clone https://github.com/zosea231/low-altitude-aircraft-expert-agent.git
  cd low-altitude-aircraft-expert-agent
  ```

### 2. 创建并激活 Conda 环境
```powershell
conda env create -f environment.yml
conda activate lowaltitude-agent
```

> **提示**：如本机无 NVIDIA GPU（仅用 DeepSeek 云端模型跑问答），安装完成后同样可直接运行全部工程计算、单元测试与云端问答；如需纯 CPU 环境，可将 `environment.yml` 中 `torch==2.6.0+cu124` 替换为普通 `torch`。

---

## 三、第二步：准备检索模型并一键重建本地知识索引

随包已附带治理完成的 **`4,392` 条知识切片**（`data/processed/knowledge_base.jsonl`），无需重新搜集或解析数 GB 原始 PDF：

1. **下载双语检索模型 `BAAI/bge-m3`**（约 2.3 GB，自动保存至 `models/bge-m3/`）：
   ```powershell
   python scripts/download_models.py --only embedding
   ```
2. **一键重建本地 `LanceDB` 向量索引**（自动读取 `knowledge_base.jsonl` 编码入库）：
   ```powershell
   python scripts/ingest_kb.py --index-only
   ```
   重建完成后，本地 `data/lancedb/` 即就绪，支持网页端与评测脚本并发只读。

---

## 四、第三步：配置推理引擎（云端秒跑 OR 本地离线单卡二选一）

先将根目录 `.env.example` 复制为 `.env`（`.env` 已被 `.gitignore` 忽略，**切勿提交到 Git 仓库或发给他人**）：

```powershell
Copy-Item .env.example .env
```

### 方式 A：DeepSeek 云端接口秒跑（最轻便，无需本地大显存显卡）
1. 编辑 `.env`，修改以下三项并填入自己的 DeepSeek API Key：
   ```ini
   LOWALT_LLM_PROVIDER=deepseek
   DEEPSEEK_API_KEY=sk-你的真实密钥
   LOWALT_JUDGE_PROVIDER=deepseek
   ```
2. 测试云端连通性：
   ```powershell
   python scripts/run_llm.py --check-deepseek
   ```
   （也可以先直接启动网页端，在网页右上角「⚙ 模型设置」中实时切换为云端模式并填写密钥，无需重启。）

### 方式 B：单张 16GB 显存显卡全离线本地运行（Qwen3-8B）
1. 下载量化模型（约 5 GB，默认缓存至 `~/.cache/lowalt-qa/models/qwen3-8b-gguf/`）：
   ```powershell
   python scripts/download_models.py --only generation
   ```
2. 确认本机已准备 `llama-server.exe` 或 `koboldcpp` CUDA 运行时（可通过环境变量 `LOWALT_LLAMA_SERVER_PATH` 或 `LOWALT_KOBOLDCPP_PATH` 指定路径），启动本地 `16384` 上下文推理服务：
   ```powershell
   python scripts/run_llm.py --port 8080 --context-size 16384
   ```

---

## 五、第四步：启动网页工作台与查看图文技术报告

### 1. 启动网页工作台
新开一个终端窗口，激活环境后执行：
```powershell
conda activate lowaltitude-agent
python scripts/run_app.py
```
在浏览器打开 **`http://127.0.0.1:8000`**，即可体验全部三大功能模块：
- **智能问答**：支持「深度专家（推荐）」「快速检索」「同题对比」三种模式，点击正文蓝色引用角标可从右侧滑出原文与五级效力标签；
- **常用计算**：内置法规分类、悬停功率、航程电池、复材强度 4 个日常计算工具，算完可一键「带这组参数去问助手」；
- **效果评测**：直观查看 60 题四层难度标准评测的对比汇总与分层表现。

### 2. 查看图文技术报告与运行自检
- **图文技术报告**：直接用 VS Code / Typora / GitHub 打开 `docs/低空飞行器设计领域专家智能体_技术报告.md`（相对路径自动渲染 `docs/images/` 中 6 张高清平台截图）；
- **运行全仓 80 项单元测试**（无需启动大模型，CPU 即可运行）：
  ```powershell
  $env:CUDA_VISIBLE_DEVICES = ""
  python -m pytest tests/ -v -p no:cacheprovider
  ```

---

## 六、常见问题与代理绕过提醒

1. **开启系统代理（如 Clash / `127.0.0.1:7897`）导致本机端口不通**：
   - 项目代码访问 `127.0.0.1:8080` 已内置 `httpx.Client(trust_env=False)` 免疫系统代理；
   - 若组员在 PowerShell 中手动测试本地接口，请务必加 `-NoProxy` 或临时设置环境变量：
     ```powershell
     $env:NO_PROXY = "127.0.0.1,localhost"
     Invoke-WebRequest -NoProxy http://127.0.0.1:8000/api/health
     ```
2. **Windows 终端中文输出乱码**：
   - 建议使用 Windows Terminal / PowerShell 7，或运行前执行 `[Console]::OutputEncoding = [System.Text.Encoding]::UTF8`。
3. **团队协作提交代码规范**：
   - 请务必保留根目录 `.gitignore`，提交前运行 `git status` 确认未暂存 `.env`、`models/`、`data/lancedb/` 或任何大体积原始 PDF/权重文件。
