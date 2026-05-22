# CPA Agent — AI 驱动的竞品分析 Agent 协作系统

> **Lightweight · Modular · Production-Ready Agentic RAG**

基于 **LangGraph** 多 Agent 协作框架构建的智能竞品分析系统。输入文档（PDF/Markdown/Text），自动解析 → 切分 → 向量化 → 混合检索 → Cross-Encoder 重排 → 特化 Agent 生成回答，一键输出 QA 回答、结构化报告、SWOT 分析或市场调研。

**3,024 行 Python · 8 个 LangGraph 节点 · 4 个特化 Agent · 3 级缓存 · FastAPI 服务**

---

## 架构图

```
┌─────────────────────────────────────────────────────────────────────┐
│                          🔵 API Layer (FastAPI)                     │
│  POST /api/ingest/pdf    POST /api/ingest/text    POST /api/query  │
│  GET  /api/status                                                    │
└──────────────────────────────┬──────────────────────────────────────┘
                               │
┌──────────────────────────────▼──────────────────────────────────────┐
│                     🔵 LangGraph Workflow Engine                     │
│                                                                      │
│  upload ──▶ parse ──▶ chunk ──▶ embed_and_index ──▶ plan            │
│                                                         │            │
│  answer ◀── [rerank?] ◀── search ◀─────────────────────┘            │
│    │                         │                                       │
│    ▼                         ▼                                       │
│  Agent Dispatch         Hybrid Search                               │
│  (4 specialized)        (BM25 + BGE + Rerank)                       │
└──────────────────────────────┬──────────────────────────────────────┘
                               │
┌──────────────────────────────▼──────────────────────────────────────┐
│                       🔵 Retrieval Pipeline                          │
│                                                                      │
│  ┌──────────┐   ┌──────────┐   ┌────────────┐   ┌───────────────┐  │
│  │ BM25     │   │ BGE      │   │ ChromaDB   │   │ Cross-Encoder │  │
│  │ (Sparse) │ + │ (Dense)  │ + │ (Persist)  │ + │ Reranker      │  │
│  │          │   │ 512d     │   │ Cosine     │   │ (BGE-Reranker)│  │
│  └──────────┘   └──────────┘   └────────────┘   └───────────────┘  │
│       │              │               │                  │            │
│       └──────────────┴───────────────┴──────────────────┘            │
│                          │                                           │
│                    Hybrid Fusion (α=0.5)                             │
└──────────────────────────────┬──────────────────────────────────────┘
                               │
┌──────────────────────────────▼──────────────────────────────────────┐
│                      🔵 Specialized Agents                            │
│                                                                      │
│  ┌────────────────┐  ┌────────────────┐  ┌────────────────┐         │
│  │ TechnicalAgent │  │  ReportAgent   │  │   SWOTAgent    │         │
│  │  QA · 技术文档  │  │  长报告 · 章节  │  │  SWOT · 风险评估│         │
│  │  top_k=5 · 3k  │  │  top_k=10 · 6k │  │  top_k=10 · 5k │         │
│  └───────┬────────┘  └───────┬────────┘  └───────┬────────┘         │
│          │                   │                    │                  │
│  ┌───────┴───────────────────┴────────────────────┴────────┐         │
│  │                     MarketAgent                          │         │
│  │               市场调研 · 竞品分析                          │         │
│  │               top_k=8 · 5k context                       │         │
│  └──────────────────────────────────────────────────────────┘         │
└──────────────────────────────┬──────────────────────────────────────┘
                               │
┌──────────────────────────────▼──────────────────────────────────────┐
│                       🔵 Infrastructure                              │
│                                                                      │
│  ┌──────────┐   ┌───────────┐   ┌──────────┐   ┌────────────────┐  │
│  │ Redis    │   │ Anthropic │   │ RAGAS    │   │ Models (Local) │  │
│  │ Cache    │   │ Claude    │   │ Eval     │   │ BGE-small-zh   │  │
│  │ 3-level  │   │ Sonnet4.6│   │ Metrics  │   │ BGE-reranker   │  │
│  └──────────┘   └───────────┘   └──────────┘   └────────────────┘  │
└─────────────────────────────────────────────────────────────────────┘
```

---

## Workflow 图（LangGraph 状态机）

```
                     ┌──────────┐
                     │  START   │
                     └────┬─────┘
                          │
                    ┌─────▼─────┐
                    │  upload   │  验证文件存在, 识别文档类型 (.pdf/.md/.html)
                    └─────┬─────┘
                          │
                    ┌─────▼─────┐
                    │  parse    │  提取原始文本 (PDF→PyMuPDF, MD→read_text)
                    └─────┬─────┘
                          │
                    ┌─────▼─────┐
                    │  chunk    │  5步切分: structural→paragraph→length→merge→window
                    └─────┬─────┘  512 tokens/chunk, 80 min, merge_short=True
                          │
                    ┌─────▼─────┐
                    │ embed_and │  BGE 向量化 (512d) + 写入 ChromaDB
                    │  _index   │  Redis 缓存 embedding
                    └─────┬─────┘
                          │
                    ┌─────▼─────┐
                    │   plan    │  PlannerAgent: 意图分类 + 设置检索参数
                    └─────┬─────┘  qa/summary/report/swot/market
                          │
                    ┌─────▼─────┐
                    │  search   │  BM25 + BGE 混合检索 (α=0.5)
                    └─────┬─────┘  need_rerank? → fetch top 20 else top_k
                          │
                    ╔═════╧═════╗
                    ║ should    ║  need_rerank=True 且有结果?
                    ║ rerank?   ║
                    ╚════╤══╤═══╝
                     ┌───┘  └───┐
                     │          │
              ┌──────▼─────┐    │
              │   rerank   │    │  Cross-Encoder (BGE-Reranker)
              │            │    │  语义重排 top 20 → top_k
              └──────┬─────┘    │
                     │          │
                     └──┬───────┘
                        │
                  ┌─────▼─────┐
                  │  answer   │  根据 agent_name 分发到特化 Agent
                  │ (dispatch)│  Technical / Report / SWOT / Market
                  └─────┬─────┘
                        │
                  ┌─────▼─────┐
                  │    END    │
                  └───────────┘
```

### 缓存策略

```
embed_and_index:  hash(text)  → embedding    TTL=24h
search:            (query,k)   → results      TTL=5min
answer:            (query,ctx) → answer       TTL=10min
```

---

## Agent Routing 图

```
                      用户查询
                         │
                  ┌──────▼──────┐
                  │ PlannerAgent │  关键词分类
                  │  _classify() │
                  └──────┬──────┘
                         │
        ┌────────────────┼────────────────┐
        │                │                │
   keywords:        keywords:        keywords:
   swot/优势/       报告/竞品分析/    市场/竞品/
   劣势/机会/       总结/对比         竞争对手/
   威胁                               市场份额/行业
        │                │                │
   ┌────▼────┐    ┌─────▼──────┐   ┌─────▼──────┐
   │  swot   │    │   report   │   │   market   │
   └────┬────┘    └─────┬──────┘   └─────┬──────┘
        │                │                │
        │         ┌──────┘                │
        │         │                       │
   ┌────▼────┐   ┌▼──────────┐   ┌───────▼────┐   ┌──────────────┐
   │  qa /   │   │  default   │   │            │   │              │
   │ summary │   │  (qa)      │   │            │   │              │
   └────┬────┘   └─────┬──────┘   └──────┬─────┘   └──────┬───────┘
        │              │                  │                 │
        └──────┬───────┘                  │                 │
               │                          │                 │
        ┌──────▼──────┐          ┌───────▼──────┐   ┌──────▼──────┐
        │ Technical   │          │   Report     │   │   Market    │
        │   Agent     │          │   Agent      │   │   Agent     │
        ├─────────────┤          ├──────────────┤   ├──────────────┤
        │ top_k: 5    │          │ top_k: 10    │   │ top_k: 8     │
        │ rerank: No  │          │ rerank: Yes  │   │ rerank: Yes  │
        │ threshold:  │          │ threshold:   │   │ threshold:   │
        │   0.3       │          │   0.5        │   │   0.4        │
        │ context: 3k │          │ context: 6k  │   │ context: 5k  │
        │ output: Q&A │          │ output:      │   │ output:      │
        │             │          │   Markdown   │   │   Market Rpt │
        └─────────────┘          └──────────────┘   └──────────────┘
               │
        ┌──────▼──────┐
        │   SWOT      │
        │   Agent     │
        ├──────────────┤
        │ top_k: 10    │
        │ rerank: Yes  │
        │ threshold:   │
        │   0.5        │
        │ context: 5k  │
        │ output:      │
        │   SWOT Table │
        └──────────────┘
```

### Agent 配置矩阵

| Agent | 任务类型 | top_k | Rerank | 分数阈值 | 上下文窗口 | 输出格式 |
|-------|---------|-------|--------|---------|-----------|---------|
| `TechnicalAgent` | `qa` / `summary` | 5 | No | 0.3 | 3,000 chars | 直接 Q&A |
| `ReportAgent` | `report` | 10 | **Yes** | 0.5 | 6,000 chars | 5 章节 Markdown |
| `SWOTAgent` | `swot` | 10 | **Yes** | 0.5 | 5,000 chars | SWOT 表格 + 策略 |
| `MarketAgent` | `market` | 8 | **Yes** | 0.4 | 5,000 chars | 5 章节市场报告 |

---

## 项目结构

```
AI-CPA-agnets/
├── agents/                     # 🔵 特化 Agent
│   ├── planner_agent.py        │   PlannerAgent — 意图分类 + 路由
│   ├── research_agent.py       │   ResearchAgent — BM25 + 向量混合搜索
│   ├── technical_agent.py      │   TechnicalAgent — 技术 QA
│   ├── report_agent.py         │   ReportAgent — 长报告生成
│   ├── swot_agent.py           │   SWOTAgent — SWOT 分析
│   └── market_agent.py         │   MarketAgent — 市场调研
│
├── graph/                      # 🔵 LangGraph 编排
│   ├── state.py                │   AgentState — 全局状态 TypedDict
│   └── workflow.py             │   节点 (upload→parse→...→answer) + 构建 + 运行入口
│
├── retrieval/                  # 🔵 检索模块
│   ├── embedding.py            │   Embedder — BGE/DashScope/OpenAI/Fallback
│   ├── bm25.py                 │   BM25Retriever — 稀疏关键词检索
│   ├── vector_store.py         │   VectorStore — 内存向量存储 (numpy)
│   ├── hybrid_search.py        │   HybridSearcher — BM25 + 向量加权融合
│   └── rerank.py               │   CrossEncoderReranker — BGE-Reranker 语义重排
│
├── ingestion/                  # 🔵 文档摄取
│   ├── pdf_parser.py           │   PDFParser — PyMuPDF + pdfplumber
│   ├── chunking.py             │   ChunkingPipeline — 5 步混合切分
│   └── indexing.py             │   Indexer — ChromaDB 持久化向量存储
│
├── llm/                        # 🔵 LLM 客户端
│   └── client.py               │   LLMClient — Anthropic Claude
│
├── cache/                      # 🔵 缓存层
│   └── redis_cache.py          │   RedisCache — embedding/检索/回答 3 级缓存
│
├── evaluation/                 # 🔵 评估
│   └── ragas_eval.py           │   RAGAS 指标 + 启发式评估 + JSON 报告
│
├── api/                        # 🔵 REST API
│   ├── main.py                 │   FastAPI 入口 (port 8000)
│   └── routes/
│       └── rag.py              │   /api/ingest/pdf | /api/ingest/text | /api/query | /api/status
│
├── data/                       # 🔵 数据
│   ├── models/                 │   BGE-small-zh-v1.5 + BGE-Reranker-Base
│   ├── chroma/                 │   ChromaDB 持久化目录
│   └── docs/                   │   文档存储
│
├── config.py                   # 全局配置 dataclasses
├── data.md                     # 示例数据集 (10 职业元数据)
├── requirements.txt            # 依赖列表
├── .env.example                # 环境变量模板
└── README.md                   # 本文件
```

---

## 快速开始

### 1. 环境准备

```bash
# 克隆项目
cd AI-CPA-agnets

# 安装依赖
pip install -r requirements.txt

# 配置环境变量
cp .env.example .env
# 编辑 .env，填入 ANTHROPIC_API_KEY
```

### 2. 下载模型（国内镜像加速）

```python
from modelscope import snapshot_download

# BGE Embedding (91 MB)
snapshot_download("BAAI/bge-small-zh-v1.5", cache_dir="./data/models")

# BGE Reranker (1.04 GB)
snapshot_download("BAAI/bge-reranker-base", cache_dir="./data/models")
```

### 3. 启动 API 服务

```bash
python -m api.main
# 服务启动在 http://localhost:8000
```

### 4. 命令行一键运行

```python
from graph.workflow import run_workflow

# QA 问答
result = run_workflow("data.md", "软件工程师需要掌握哪些技能？")
print(result["answer"])

# SWOT 分析
result = run_workflow("data.md", "帮我做一份软件工程师的SWOT分析")
print(result["answer"])

# 市场调研
result = run_workflow("data.md", "做一份竞品分析，对比这些职业的市场需求和薪资")
print(result["answer"])
```

---

## API 示例

### 上传 PDF 文档

```bash
curl -X POST http://localhost:8000/api/ingest/pdf \
  -F "file=@report.pdf"
```

**Response:**
```json
{
  "status": "ok",
  "filename": "report.pdf",
  "pages": 12,
  "chunks": 34,
  "total_docs": 34
}
```

### 上传文本内容

```bash
curl -X POST http://localhost:8000/api/ingest/text \
  -H "Content-Type: application/json" \
  -d '{
    "text": "软件工程师：月薪 12,000-40,000 元，需要掌握 Java/Python/Go...",
    "source": "job-market-2024"
  }'
```

**Response:**
```json
{
  "status": "ok",
  "chunks": 3,
  "total_docs": 37
}
```

### 问答检索

```bash
curl -X POST http://localhost:8000/api/query \
  -H "Content-Type: application/json" \
  -d '{
    "question": "哪些职业支持远程办公且月薪超过10k？",
    "top_k": 5
  }'
```

**Response:**
```json
{
  "answer": "根据现有数据，符合远程办公且月薪10k以上的职业包括：\n\n1. **软件工程师** — 月薪12,000-40,000元，远程友好度高...",
  "sources": [
    {"text": "##\t软件工程师\n代码：2-02-10-03\t...", "score": 0.892},
    {"text": "##\tUI/UX设计师\n...", "score": 0.756}
  ],
  "method": "hybrid (BM25 + BGE)"
}
```

### 服务状态

```bash
curl http://localhost:8000/api/status
```

**Response:**
```json
{
  "docs_count": 37,
  "embedding": "Embedder(local | ./data/models/BAAI/bge-small-zh-v1___5 | dim=512)"
}
```

---

## 评估

```python
from evaluation.ragas_eval import evaluate_rag

# 使用内置示例数据集
report = evaluate_rag(output_path="./output/eval_report.json")

print(report["metrics"])
# {
#   "context_precision": 1.0,
#   "faithfulness": 1.0,
#   "answer_relevancy": 0.3926
# }
print(f"Average: {report['avg_score']:.3f}")  # Average: 0.798

# 使用自定义数据集
custom_data = [
    {
        "question": "...",
        "ground_truth": "...",
        "contexts": ["...", "..."]
    }
]
report = evaluate_rag(custom_data, output_path="./output/custom_report.json")
```

---

## 技术栈

| 层级 | 技术 | 版本 |
|------|------|------|
| **Agent Framework** | LangGraph | ≥0.2.0 |
| **LLM** | Anthropic Claude Sonnet 4.6 | ≥0.40.0 |
| **Embedding** | BAAI/bge-small-zh-v1.5 (512d) | local |
| **Reranker** | BAAI/bge-reranker-base (Cross-Encoder) | local |
| **Vector Store** | ChromaDB | ≥0.5.0 |
| **Sparse Retrieval** | BM25 (rank-bm25) | ≥0.2.2 |
| **API** | FastAPI + Uvicorn | ≥0.115.0 |
| **Cache** | Redis (可选) | ≥5.1.0 |
| **Evaluation** | RAGAS (可选, 自带启发式指标) | ≥0.2.0 |
| **PDF Parsing** | PyMuPDF + pdfplumber | ≥1.24.0 |
| **Token Counting** | tiktoken + CJK fallback | ≥0.7.0 |
| **Model Download** | modelscope (国内镜像) | latest |

### Embedding Provider 支持

| Provider | 模型 | 维度 | 网络 | 费用 |
|----------|------|------|------|------|
| `local` | BAAI/bge-small-zh-v1.5 | 512d | 离线 | 免费 |
| `dashscope` | text-embedding-v3 | 1024d | 需联网 | 免费额度 |
| `openai` | text-embedding-3-small | 1536d | 需联网 | 付费 |
| `fallback` | SHA256 伪向量 | 512d | 离线 | 免费 (测试用) |

---

## 配置

所有配置通过 `.env` 环境变量管理：

```bash
# LLM（必填）
ANTHROPIC_API_KEY=sk-ant-xxx

# Embedding Provider（可选，默认 local）
# 可选: local | dashscope | openai | fallback

# Redis 缓存（可选，默认禁用）
REDIS_ENABLED=true
REDIS_HOST=localhost
REDIS_PORT=6379

# 输出目录
OUTPUT_DIR=./output
```

---

## License

MIT
