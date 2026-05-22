from __future__ import annotations

from fastapi import APIRouter, File, UploadFile

from ingestion.indexing import Indexer
from ingestion.pdf_parser import PDFParser
from retrieval.bm25 import BM25Retriever
from retrieval.hybrid_search import HybridSearcher

router = APIRouter(prefix="/api", tags=["RAG"])

# ── 全局单例 ───────────────────────────────────────────────────

_indexer: Indexer | None = None
_hybrid: HybridSearcher | None = None


def _get_hybrid() -> HybridSearcher:
    global _indexer, _hybrid
    if _indexer is None:
        _indexer = Indexer()
    if _hybrid is None or _indexer.count() > 0:
        bm25 = BM25Retriever()
        texts = _indexer.get_texts()
        if texts:
            bm25.fit(texts)
        _hybrid = HybridSearcher(_indexer, bm25, alpha=0.5)
    return _hybrid


# ── 上传文档 ────────────────────────────────────────────────────

@router.post("/ingest/pdf")
async def ingest_pdf(file: UploadFile = File(...)):
    """上传 PDF，自动解析 → 切分 → 索引。"""
    content = await file.read()

    parser = PDFParser(extract_tables=False)
    doc = parser.parse(content)
    if not doc.pages:
        return {"status": "error", "message": "PDF 解析失败"}

    ids = _get_indexer().add_text(
        doc.full_text,
        doc_type="pdf",
        metadata={"source": file.filename, "pages": doc.page_count},
    )
    return {
        "status": "ok",
        "filename": file.filename,
        "pages": doc.page_count,
        "chunks": len(ids),
        "total_docs": _get_indexer().count(),
    }


@router.post("/ingest/text")
async def ingest_text(payload: dict):
    """上传文本，自动切分 → 索引。"""
    text = payload.get("text", "")
    source = payload.get("source", "api")
    if not text.strip():
        return {"status": "error", "message": "text 不能为空"}

    # 按空行拆分为独立 chunk，避免短文本被合并
    lines = [t.strip() for t in text.split("\n") if t.strip()]
    if len(lines) > 1:
        ids = _get_indexer().add_chunks(lines, source=source)
    else:
        ids = _get_indexer().add_text(text, doc_type="plain", metadata={"source": source})
    return {
        "status": "ok",
        "chunks": len(ids),
        "total_docs": _get_indexer().count(),
    }


# ── 问答检索 ────────────────────────────────────────────────────

@router.post("/query")
async def query(payload: dict):
    """混合检索 + LLM 回答。"""
    question = payload.get("question", "").strip()
    top_k = payload.get("top_k", 5)

    if not question:
        return {"status": "error", "message": "question 不能为空"}

    hybrid = _get_hybrid()
    hits = hybrid.search(question, top_k=top_k)

    sources = [h["text"] for h in hits]

    # LLM 生成答案 (无 key 则跳过)
    import os
    if os.getenv("ANTHROPIC_API_KEY"):
        try:
            from llm.client import LLMClient
            llm = LLMClient()
            answer = llm.generate_rag_answer(question, sources)
        except Exception:
            answer = "[检索结果] " + "; ".join(sources[:3])
    else:
        answer = "[检索结果] " + "; ".join(sources[:3])

    return {
        "answer": answer,
        "sources": [
            {"text": h["text"], "score": h["score"]}
            for h in hits
        ],
        "method": "hybrid (BM25 + BGE)",
    }


# ── 状态 ────────────────────────────────────────────────────────

@router.get("/status")
async def status():
    idx = _get_indexer()
    return {
        "docs_count": idx.count(),
        "embedding": str(idx.embedder),
    }


def _get_indexer() -> Indexer:
    global _indexer
    if _indexer is None:
        _indexer = Indexer()
    return _indexer
