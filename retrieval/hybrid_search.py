from __future__ import annotations

import numpy as np

from retrieval.bm25 import BM25Retriever


class HybridSearcher:
    """BM25 + 向量检索加权融合。

    用法:
        searcher = HybridSearcher(indexer, bm25)
        hits = searcher.search("AI 编程工具", top_k=5)
    """

    def __init__(self, indexer, bm25: BM25Retriever, alpha: float = 0.5):
        """
        alpha: BM25 权重 (0-1), 向量权重 = 1-alpha
               默认 0.5 即等权融合
        """
        self.indexer = indexer
        self.bm25 = bm25
        self.alpha = alpha

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        bm25_hits = self.bm25.search(query, top_k)        # [{text, score}, ...]
        vec_hits = self.indexer.search(query, top_k)       # [{id, text, score}, ...]

        # 按 text 合并两个来源的分数
        fused: dict[str, dict] = {}
        for h in bm25_hits:
            fused[h["text"]] = {"text": h["text"], "bm25": h["score"], "vec": 0.0}

        for h in vec_hits:
            t = h["text"]
            if t in fused:
                fused[t]["vec"] = h["score"]
            else:
                fused[t] = {"text": t, "bm25": 0.0, "vec": h["score"]}

        # 加权融合
        results = []
        for t, s in fused.items():
            final = self.alpha * s["bm25"] + (1 - self.alpha) * s["vec"]
            results.append({"text": t, "score": round(final, 4), "bm25_score": s["bm25"], "vec_score": s["vec"]})

        results.sort(key=lambda x: x["score"], reverse=True)
        return results[:top_k]

    # ── 批量检索 ────────────────────────────────────────────────

    def batch_search(self, queries: list[str], top_k: int = 5) -> list[list[dict]]:
        return [self.search(q, top_k) for q in queries]
