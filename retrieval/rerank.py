from __future__ import annotations

import os

import numpy as np
from loguru import logger

RERANKER_MODEL = "BAAI/bge-reranker-base"
LOCAL_RERANKER_PATH = "./data/models/BAAI/bge-reranker-base"


class CrossEncoderReranker:
    """BGE Cross-Encoder 重排序器。

    使用 BAAI/bge-reranker-base 对检索结果进行精细语义重排序。
    支持批量推理、分数归一化，模型加载失败时自动降级为分数排序。
    """

    def __init__(self, model_name: str = RERANKER_MODEL):
        self.model_name = model_name
        self._model = None
        self._init_model()

    def _init_model(self) -> None:
        try:
            from sentence_transformers import CrossEncoder

            path = (
                LOCAL_RERANKER_PATH
                if os.path.isdir(LOCAL_RERANKER_PATH)
                else self.model_name
            )
            self._model = CrossEncoder(path)
            logger.info(f"CrossEncoderReranker loaded: {path}")
        except Exception as e:
            logger.warning(f"CrossEncoder load failed: {e}, using score-based fallback")
            self._model = None

    def rerank(
        self,
        query: str,
        documents: list[dict],
        top_k: int = 5,
        batch_size: int = 16,
    ) -> list[dict]:
        """对检索结果进行 cross-encoder 重排序。

        Args:
            query: 用户查询文本。
            documents: 待重排文档列表，每项含 ``text`` 和 ``score`` 字段。
            top_k: 返回前 k 个结果。
            batch_size: 推理批量大小。

        Returns:
            重排序后的 top_k 文档列表，每项含 ``text``, ``score``, ``rerank_score``。
        """
        if not query or not documents:
            return documents[:top_k]

        if self._model is None:
            return self._fallback_rerank(documents, top_k)

        try:
            texts = [d["text"] for d in documents]
            pairs = [(query, t) for t in texts]

            all_scores: list[float] = []
            for i in range(0, len(pairs), batch_size):
                batch = pairs[i : i + batch_size]
                batch_scores = self._model.predict(
                    batch, show_progress_bar=False
                )
                if isinstance(batch_scores, np.ndarray):
                    batch_scores = batch_scores.tolist()
                all_scores.extend(batch_scores)

            scores = np.array(all_scores, dtype=np.float32)
            scores = (scores - scores.min()) / (scores.max() - scores.min() + 1e-8)

            for i, d in enumerate(documents):
                d["rerank_score"] = round(float(scores[i]), 4)
                d["score"] = d["rerank_score"]

            ranked = sorted(
                documents, key=lambda x: x["rerank_score"], reverse=True
            )
            result = ranked[:top_k]

            logger.info(
                f"Reranked {len(documents)} -> {len(result)} docs  "
                f"top_score={result[0]['score']:.3f}" if result else ""
            )
            return result

        except Exception as e:
            logger.exception(f"Rerank failed: {e}")
            return self._fallback_rerank(documents, top_k)

    def _fallback_rerank(
        self, documents: list[dict], top_k: int
    ) -> list[dict]:
        """降级策略：按原始分数排序并归一化。"""
        if not documents:
            return []

        scores = np.array(
            [d.get("score", 0) for d in documents], dtype=np.float32
        )
        if scores.max() > scores.min():
            scores = (scores - scores.min()) / (scores.max() - scores.min())

        for i, d in enumerate(documents):
            d["rerank_score"] = round(float(scores[i]), 4)

        ranked = sorted(
            documents, key=lambda x: x["rerank_score"], reverse=True
        )
        return ranked[:top_k]

    def __repr__(self) -> str:
        status = "loaded" if self._model else "fallback"
        return f"CrossEncoderReranker({self.model_name} | {status})"


# ── 模块级单例 ────────────────────────────────────────────────────

_reranker: CrossEncoderReranker | None = None


def get_reranker() -> CrossEncoderReranker:
    global _reranker
    if _reranker is None:
        _reranker = CrossEncoderReranker()
    return _reranker
