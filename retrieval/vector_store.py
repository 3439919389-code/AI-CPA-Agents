from __future__ import annotations

import numpy as np


class VectorStore:
    """轻量内存向量库 — 零外部依赖，numpy 搞定。

    用法:
        store = VectorStore()
        store.add(texts, embeddings)          # 批量写入
        hits = store.search(query_vec, top_k=5)  # 检索
    """

    def __init__(self):
        self.texts: list[str] = []
        self.vectors: list[list[float]] = []
        self._matrix: np.ndarray | None = None

    # ── 写入 ────────────────────────────────────────────────────

    def add(self, texts: list[str], embeddings: list[list[float]]) -> None:
        self.texts.extend(texts)
        self.vectors.extend(embeddings)
        self._matrix = None  # 缓存失效，下次 search 重建

    # ── 检索 ────────────────────────────────────────────────────

    def search(self, query_vector: list[float], top_k: int = 5) -> list[dict]:
        if not self.vectors:
            return []

        mat = self._get_matrix()
        qv = np.array(query_vector, dtype=np.float32).reshape(1, -1)
        sims = (mat @ qv.T).flatten()

        ranked = np.argsort(sims)[::-1][:top_k]
        return [
            {"text": self.texts[i], "score": float(sims[i])} for i in ranked
        ]

    # ── 管理 ────────────────────────────────────────────────────

    def _get_matrix(self) -> np.ndarray:
        if self._matrix is None:
            arr = np.array(self.vectors, dtype=np.float32)
            # L2 归一化，点积即余弦相似度
            norms = np.linalg.norm(arr, axis=1, keepdims=True)
            norms = np.where(norms == 0, 1, norms)
            self._matrix = arr / norms
        return self._matrix

    def __len__(self) -> int:
        return len(self.texts)

    def clear(self) -> None:
        self.texts.clear()
        self.vectors.clear()
        self._matrix = None
