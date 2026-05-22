from __future__ import annotations

from pathlib import Path

from langgraph.graph import END, START, StateGraph
from loguru import logger

from graph.state import AgentState
from retrieval.embedding import Embedder

# ── 模块级单例，避免每次调用重复加载模型 ──────────────────────────

_embedder: Embedder | None = None
_research_agent = None
_agents: dict[str, object] = {}


def _get_embedder() -> Embedder:
    global _embedder
    if _embedder is None:
        _embedder = Embedder(provider="local")
    return _embedder


def _get_research_agent():
    global _research_agent
    if _research_agent is None:
        from agents.research_agent import ResearchAgent

        _research_agent = ResearchAgent(embedder=_get_embedder())
    return _research_agent


def _get_agent(name: str):
    """按名称获取特化 Agent 单例。"""
    global _agents
    if name not in _agents:
        if name == "technical":
            from agents.technical_agent import TechnicalAgent

            _agents[name] = TechnicalAgent()
        elif name == "report":
            from agents.report_agent import ReportAgent

            _agents[name] = ReportAgent()
        elif name == "swot":
            from agents.swot_agent import SWOTAgent

            _agents[name] = SWOTAgent()
        elif name == "market":
            from agents.market_agent import MarketAgent

            _agents[name] = MarketAgent()
        else:
            from agents.technical_agent import TechnicalAgent

            _agents[name] = TechnicalAgent()
        logger.info(f"[agent] {name} agent initialized")
    return _agents[name]


# ── Node 1: upload ────────────────────────────────────────────────

def upload_node(state: AgentState) -> dict:
    """验证文件存在，识别文档类型。"""
    file_path = state.get("file_path", "")
    if not file_path:
        return {"status": "error", "error": "缺少 file_path"}

    path = Path(file_path)
    if not path.exists():
        return {"status": "error", "error": f"文件不存在: {file_path}"}

    ext = path.suffix.lower()
    doc_type = {
        ".pdf": "pdf",
        ".md": "markdown",
        ".markdown": "markdown",
        ".html": "html",
        ".htm": "html",
    }.get(ext, "plain")

    logger.info(f"[upload]  {file_path}  type={doc_type}")
    return {"doc_type": doc_type, "status": "uploaded"}


# ── Node 2: parse ─────────────────────────────────────────────────

def parse_node(state: AgentState) -> dict:
    """从文件中提取原始文本。"""
    file_path = state.get("file_path", "")
    doc_type = state.get("doc_type", "plain")

    try:
        if doc_type == "pdf":
            from ingestion.pdf_parser import PDFParser

            doc = PDFParser(extract_tables=False).parse(file_path)
            raw_text = doc.full_text
        else:
            raw_text = Path(file_path).read_text(encoding="utf-8")

        logger.info(f"[parse]  {len(raw_text)} chars")
        return {"raw_text": raw_text, "status": "parsed"}
    except Exception as e:
        logger.exception("[parse] failed")
        return {"status": "error", "error": str(e)}


# ── Node 3: chunk ─────────────────────────────────────────────────

def chunk_node(state: AgentState) -> dict:
    """将 raw_text 切分为语义块。"""
    raw_text = state.get("raw_text", "")
    doc_type = state.get("doc_type", "plain")

    if not raw_text:
        return {"status": "error", "error": "raw_text 为空"}

    try:
        from ingestion.chunking import ChunkingConfig, ChunkingPipeline, DocType

        dt = {
            "markdown": DocType.MARKDOWN,
            "pdf": DocType.PDF,
            "html": DocType.HTML,
        }.get(doc_type, DocType.PLAIN)

        pipe = ChunkingPipeline(
            ChunkingConfig(
                doc_type=dt, max_tokens=512, min_tokens=80, merge_short=True
            )
        )
        chunks = pipe.chunk(raw_text)
        chunk_dicts = [
            {"text": c.text, "metadata": c.metadata} for c in chunks
        ]

        logger.info(f"[chunk]  {len(chunk_dicts)} chunks")
        return {
            "chunks": chunk_dicts,
            "chunk_count": len(chunk_dicts),
            "status": "chunked",
        }
    except Exception as e:
        logger.exception("[chunk] failed")
        return {"status": "error", "error": str(e)}


# ── Node 4: embed_and_index ───────────────────────────────────────

def embed_and_index_node(state: AgentState) -> dict:
    """向量化所有 chunk，附加到 chunk dicts，并写入 ChromaDB。

    使用 Redis 缓存向量，避免重复计算相同文本的 embedding。
    """
    chunks = state.get("chunks", [])
    file_path = state.get("file_path", "")

    if not chunks:
        return {"status": "error", "error": "chunks 为空"}

    try:
        from cache.redis_cache import get_cache

        cache = get_cache()
        embedder = _get_embedder()
        texts = [c["text"] for c in chunks]
        embeddings: list[list[float]] = []
        cached_count = 0

        for text in texts:
            cached = cache.get_embedding(text)
            if cached is not None:
                embeddings.append(cached)
                cached_count += 1
            else:
                emb = embedder.embed(text)
                embeddings.append(emb)
                cache.set_embedding(text, emb)

        if cached_count:
            logger.info(
                f"[embed]  cached={cached_count}  computed={len(texts)-cached_count}"
            )

        # 附加到 chunk dicts（供 ResearchAgent 向量检索用）
        for i, emb in enumerate(embeddings):
            chunks[i]["embedding"] = emb

        # 写入 ChromaDB
        from ingestion.indexing import Indexer

        indexer = Indexer()
        indexer.delete_all()
        ids = [f"chunk_{i}" for i in range(len(texts))]
        indexer.collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=[
                {"source": file_path, "chunk_index": i}
                for i in range(len(texts))
            ],
        )

        logger.info(
            f"[embed_and_index]  {len(chunks)} chunks  "
            f"dim={embedder.dim}  chroma_total={indexer.collection.count()}"
        )
        return {"chunks": chunks, "status": "indexed"}
    except Exception as e:
        logger.exception("[embed_and_index] failed")
        return {"status": "error", "error": str(e)}


# ── Node 5: plan ──────────────────────────────────────────────────

def plan_node(state: AgentState) -> dict:
    """分类用户意图，设置检索参数和任务提示词。"""
    try:
        from agents.planner_agent import PlannerAgent

        planner = PlannerAgent()
        result = planner(state)
        logger.info(f"[plan]  task={result.get('task_type')}  top_k={result.get('top_k')}")
        return result
    except Exception as e:
        logger.exception("[plan] failed")
        return {"status": "error", "error": str(e)}


# ── Node 6: search ────────────────────────────────────────────────

def search_node(state: AgentState) -> dict:
    """BM25 + 向量混合搜索，结果写入 Redis 缓存。

    当 need_rerank=True 时检索 top 20，供 rerank 节点二次筛选到 top_k。
    """
    query = state.get("search_query", "")
    chunks = state.get("chunks", [])

    if not query or not chunks:
        return {"status": "error", "error": "缺少 search_query 或 chunks"}

    try:
        fetch_k = 20 if state.get("need_rerank") else state.get("top_k", 5)

        # 检查检索缓存
        from cache.redis_cache import get_cache

        cache = get_cache()
        cached = cache.get_retrieval(query, fetch_k)
        if cached is not None:
            logger.info(f"[search]  cache hit  {len(cached)} results")
            return {
                "search_results": cached,
                "method": "hybrid (cached)",
                "status": "searched",
            }

        # 临时修改 top_k 以获取更多候选
        search_state = dict(state)
        search_state["top_k"] = fetch_k

        agent = _get_research_agent()
        result = agent(search_state)

        # 写入缓存
        search_results = result.get("search_results", [])
        if search_results:
            cache.set_retrieval(query, fetch_k, search_results)

        logger.info(
            f"[search]  {len(search_results)} results  "
            f"fetch_k={fetch_k}  method={result.get('method')}"
        )
        return result
    except Exception as e:
        logger.exception("[search] failed")
        return {"status": "error", "error": str(e)}


# ── Node 7: rerank ────────────────────────────────────────────────

def rerank_node(state: AgentState) -> dict:
    """Cross-encoder 语义重排序。

    从 search_results（top 20）中筛选出最相关的 top_k 条，
    结果同时写入 search_results 和 reranked_results。
    """
    results = state.get("search_results", [])
    query = state.get("search_query", "")
    top_k = state.get("top_k", 5)

    if not results:
        return {
            "status": "reranked",
            "search_results": results,
            "reranked_results": results,
        }

    try:
        from retrieval.rerank import get_reranker

        reranker = get_reranker()
        reranked = reranker.rerank(query, results, top_k=top_k)

        logger.info(
            f"[rerank]  {len(results)} -> {len(reranked)} results  "
            f"reranker={reranker}"
        )
        return {
            "search_results": reranked,
            "reranked_results": reranked,
            "method": "hybrid + cross-encoder rerank",
            "status": "reranked",
        }
    except Exception as e:
        logger.exception("[rerank] failed")
        # 降级：保留原始结果
        return {
            "search_results": results[:top_k],
            "reranked_results": results[:top_k],
            "status": "reranked",
        }


def should_rerank(state: AgentState) -> str:
    """条件判断：PlannerAgent 标记 need_rerank 且有搜索结果时走 rerank 分支。"""
    if state.get("need_rerank") and state.get("search_results"):
        return "rerank"
    return "answer"


# ── Node 8: answer ────────────────────────────────────────────────

def answer_node(state: AgentState) -> dict:
    """根据 task_type 分发到特化 Agent 生成最终回答。

    agent_name 由 PlannerAgent 在 metadata 中设置：
      - technical → TechnicalAgent (QA / 摘要)
      - report    → ReportAgent  (长报告 / Markdown)
      - swot      → SWOTAgent    (SWOT 分析)
      - market    → MarketAgent  (市场调研 / 竞品分析)
    """
    agent_name = state.get("metadata", {}).get("agent_name", "technical")
    agent = _get_agent(agent_name)

    # 检查回答缓存
    query = state.get("search_query", "")
    results = state.get("reranked_results") or state.get("search_results", [])
    if results:
        import hashlib

        from cache.redis_cache import get_cache

        sources = [r["text"] for r in results[: state.get("top_k", 5)]]
        context_hash = hashlib.sha256(
            "".join(sources).encode("utf-8")
        ).hexdigest()[:16]
        cache = get_cache()
        cached_answer = cache.get_answer(query, context_hash)
        if cached_answer is not None:
            logger.info(f"[answer]  cache hit  {len(cached_answer)} chars  agent={agent_name}")
            return {
                "answer": cached_answer,
                "sources": sources,
                "method": state.get("method", ""),
                "status": "done",
            }

    result = agent(dict(state))

    # 写入回答缓存
    if result.get("answer") and result.get("sources"):
        import hashlib

        from cache.redis_cache import get_cache

        context_hash = hashlib.sha256(
            "".join(result["sources"]).encode("utf-8")
        ).hexdigest()[:16]
        get_cache().set_answer(query, context_hash, result["answer"])

    logger.info(
        f"[answer]  agent={agent_name}  "
        f"{len(result.get('answer', ''))} chars  "
        f"sources={len(result.get('sources', []))}"
    )
    return result


# ── Graph 构建 ────────────────────────────────────────────────────

def build_workflow() -> StateGraph:
    """构建 LangGraph 状态机。

    START -> upload -> parse -> chunk -> embed_and_index -> plan -> search
    [conditional: should_rerank? -> rerank -> answer, or -> answer] -> END
    """
    builder = StateGraph(AgentState)

    builder.add_node("upload", upload_node)
    builder.add_node("parse", parse_node)
    builder.add_node("chunk", chunk_node)
    builder.add_node("embed_and_index", embed_and_index_node)
    builder.add_node("plan", plan_node)
    builder.add_node("search", search_node)
    builder.add_node("rerank", rerank_node)
    builder.add_node("answer", answer_node)

    builder.add_edge(START, "upload")
    builder.add_edge("upload", "parse")
    builder.add_edge("parse", "chunk")
    builder.add_edge("chunk", "embed_and_index")
    builder.add_edge("embed_and_index", "plan")
    builder.add_edge("plan", "search")

    builder.add_conditional_edges(
        "search",
        should_rerank,
        {"rerank": "rerank", "answer": "answer"},
    )
    builder.add_edge("rerank", "answer")
    builder.add_edge("answer", END)

    return builder.compile()


# ── 便捷入口 ──────────────────────────────────────────────────────

def run_workflow(file_path: str, query: str) -> dict:
    """一键运行完整 CPA 流程。

    Args:
        file_path: 待分析的文档路径（.md / .pdf / .txt）。
        query: 用户自然语言问题。

    Returns:
        {"answer": str, "sources": list[str], "method": str, "task_type": str, "status": str}
    """
    wf = build_workflow()

    initial: AgentState = {
        "messages": [],
        "file_path": file_path,
        "raw_text": "",
        "doc_type": "",
        "chunks": [],
        "chunk_count": 0,
        "search_query": query,
        "search_results": [],
        "reranked_results": [],
        "top_k": 5,
        "task_type": "",
        "need_rerank": False,
        "score_threshold": 0.5,
        "answer": "",
        "sources": [],
        "method": "",
        "status": "start",
        "error": "",
        "metadata": {},
    }

    result = wf.invoke(initial, config={"recursion_limit": 20})

    if result.get("status") == "error":
        logger.error(f"Workflow error: {result.get('error')}")

    return {
        "answer": result.get("answer", ""),
        "sources": result.get("sources", []),
        "method": result.get("method", ""),
        "task_type": result.get("task_type", ""),
        "status": result.get("status", ""),
        "chunk_count": result.get("chunk_count", 0),
    }
