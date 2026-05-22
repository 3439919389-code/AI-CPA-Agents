from __future__ import annotations

import hashlib
import os
from typing import Sequence

import numpy as np
from loguru import logger


LOCAL_MODEL_PATH = "./data/models/BAAI/bge-small-zh-v1___5"


DASHSCOPE_MODELS = {
    "text-embedding-v3": 1024,
    "text-embedding-v2": 1536,
    "text-embedding-v1": 1536,
}


class Embedder:
    """中文文本 embedding — 多 provider 切换，接口统一。

    provider:
      - "local"      BAAI/bge-small-zh-v1.5 (默认，本地 512d)
      - "dashscope"  阿里 DashScope text-embedding-v3 (API，1024d，有免费额度)
      - "openai"     text-embedding-3-small (API，1536d)
      - "fallback"   确定性伪向量 (测试用，无需网络)
    """

    def __init__(
        self,
        provider: str = "local",
        local_model: str = LOCAL_MODEL_PATH,
        dashscope_model: str = "text-embedding-v3",
    ):
        self.provider = provider

        if provider == "local":
            self._init_local(local_model)

        elif provider == "dashscope":
            self.model_name = dashscope_model
            self.dim = DASHSCOPE_MODELS.get(dashscope_model, 1024)
            self._api_key = os.getenv("DASHSCOPE_API_KEY", "")
            logger.info(f"Embedder: dashscope  {dashscope_model}  dim={self.dim}")

        elif provider == "openai":
            from openai import OpenAI

            self._client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
            self.model_name = "text-embedding-3-small"
            self.dim = 1536

        elif provider == "fallback":
            self.model_name = "fallback"
            self.dim = 512
            logger.info("Embedder: fallback mode  dim=512")

        else:
            raise ValueError(f"Unknown provider: {provider}")

    def _init_local(self, model_name: str) -> None:
        try:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(model_name)
            self.model_name = model_name
            self.dim = self._model.get_embedding_dimension()
            logger.info(f"Embedder: local  {model_name}  dim={self.dim}")
        except Exception:
            logger.warning(f"本地模型加载失败: {model_name}，降级到 fallback")
            self.provider = "fallback"
            self.model_name = "fallback"
            self.dim = 512
            self._model = None

    # ── 单条 ────────────────────────────────────────────────────

    def embed(self, text: str) -> list[float]:
        return self.embed_batch([text])[0]

    # ── 批量 (核心) ────────────────────────────────────────────

    def embed_batch(
        self, texts: Sequence[str], batch_size: int = 32
    ) -> list[list[float]]:
        if not texts:
            return []

        if self.provider == "openai":
            return self._embed_openai(list(texts), batch_size)

        if self.provider == "dashscope":
            return self._embed_dashscope(list(texts), batch_size)

        if self.provider == "local":
            return self._model.encode(
                list(texts), batch_size=batch_size, normalize_embeddings=True
            ).tolist()

        if self.provider == "fallback":
            return [self._fallback_embed(t) for t in texts]

        raise RuntimeError("No embedding provider available")

    def _embed_openai(self, texts: list[str], batch_size: int) -> list[list[float]]:
        results: list[list[float]] = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            resp = self._client.embeddings.create(model=self.model_name, input=batch)
            for item in resp.data:
                results.append(item.embedding)
        return results

    def _embed_dashscope(self, texts: list[str], batch_size: int) -> list[list[float]]:
        import httpx

        url = "https://dashscope.aliyuncs.com/api/v1/services/embeddings/text-embedding/text-embedding"
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        results: list[list[float]] = []

        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            body = {"model": self.model_name, "input": {"texts": batch}}
            resp = httpx.post(url, json=body, headers=headers, timeout=30)
            resp.raise_for_status()
            data = resp.json()
            for emb in data["output"]["embeddings"]:
                results.append(emb["embedding"])

        return results

    # ── fallback ────────────────────────────────────────────────

    def _fallback_embed(self, text: str) -> list[float]:
        """SHA256 哈希 → 确定性向量，同一文本永远输出同一向量。"""
        h = hashlib.sha256(text.encode("utf-8")).digest()
        seed = int.from_bytes(h[:4], "big")
        rng = np.random.RandomState(seed)
        vec = rng.randn(self.dim).astype(np.float32)
        vec /= np.linalg.norm(vec)
        return vec.tolist()

    # ── numpy ───────────────────────────────────────────────────

    def embed_batch_np(self, texts: Sequence[str], batch_size: int = 32) -> np.ndarray:
        return np.array(self.embed_batch(texts, batch_size))

    def __repr__(self) -> str:
        return f"Embedder({self.provider} | {self.model_name} | dim={self.dim})"
