from __future__ import annotations

from retrieval.embedding import Embedder
from retrieval.bm25 import BM25Retriever


class ResearchAgent:
    """执行检索：BM25 + 向量混合搜索，可选 rerank。"""

    def __init__(self, embedder: Embedder | None = None):
        self.embedder = embedder or Embedder(provider="local")

    def __call__(self, state: dict) -> dict:
        query = state.get("search_query", "")
        chunks = state.get("chunks", [])
        top_k = state.get("top_k", 5)

        if not query or not chunks:
            return {"status": "error", "error": "缺少 query 或 chunks"}

        texts = [c["text"] for c in chunks]

        # BM25
        bm25 = BM25Retriever()
        bm25.fit(texts)
        bm25_hits = bm25.search(query, top_k)

        # Vector
        qv = self.embedder.embed(query)
        chunk_vecs = [c.get("embedding", []) for c in chunks]
        vec_hits = self._vec_search(texts, chunk_vecs, qv, top_k) if any(chunk_vecs) else []

        # 加权融合
        results = self._fuse(bm25_hits, vec_hits, alpha=0.5)

        return {
            "search_results": results,
            "method": "hybrid (BM25 + BGE)",
            "status": "done",
        }

    def _vec_search(self, texts, embeddings, query_vec, top_k):
        import numpy as np
        mat = np.array(embeddings, dtype=np.float32)
        qv = np.array(query_vec, dtype=np.float32)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1, norms)
        sims = (mat / norms) @ (qv / np.linalg.norm(qv))
        idx = np.argsort(sims)[::-1][:top_k]
        return [{"text": texts[i], "score": float(sims[i])} for i in idx]

    def _fuse(self, bm25_hits, vec_hits, alpha):
        fused = {}
        for h in bm25_hits:
            fused[h["text"]] = {"text": h["text"], "bm25": h["score"], "vec": 0.0}
        for h in vec_hits:
            t = h["text"]
            if t in fused:
                fused[t]["vec"] = h["score"]
            else:
                fused[t] = {"text": t, "bm25": 0.0, "vec": h["score"]}
        results = []
        for t, s in fused.items():
            results.append({
                "text": t,
                "score": round(alpha * s["bm25"] + (1 - alpha) * s["vec"], 4),
                "bm25_score": s["bm25"],
                "vec_score": s["vec"],
            })
        results.sort(key=lambda x: x["score"], reverse=True)
        return results
