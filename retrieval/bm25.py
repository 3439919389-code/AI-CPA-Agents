from __future__ import annotations

import re

import numpy as np
from rank_bm25 import BM25Okapi


def _tokenize(text: str) -> list[str]:
    """简单中文分词：字+词混合，BM25 对中文足够。"""
    # 按字切 + 保留连续字母/数字
    tokens = re.findall(r"[一-鿿]|[a-zA-Z0-9]+", text.lower())
    return tokens


class BM25Retriever:
    """BM25 关键词检索，内部分数归一化到 [0, 1]"""

    def __init__(self):
        self._model: BM25Okapi | None = None
        self._docs: list[str] = []

    def fit(self, corpus: list[str]) -> None:
        self._docs = corpus
        self._model = BM25Okapi([_tokenize(d) for d in corpus])

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        if self._model is None:
            raise RuntimeError("BM25 not fitted, call fit() first")

        tokens = _tokenize(query)
        scores = self._model.get_scores(tokens)

        top_idx = np.argsort(scores)[::-1][:top_k]
        max_score = scores.max() or 1.0

        return [
            {"text": self._docs[i], "score": float(scores[i] / max_score)}
            for i in top_idx
        ]

    @property
    def doc_count(self) -> int:
        return len(self._docs)
