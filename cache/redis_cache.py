from __future__ import annotations

import hashlib
import json
import os
from typing import Any

from loguru import logger


def _hash_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


class RedisCache:
    """Redis 缓存层，支持 embedding / retrieval / answer 三级缓存。

    连接失败自动降级为空操作，不阻断主流程。

    用法:
        cache = RedisCache()
        cache.set("key", {"data": ...}, ttl=3600)
        val = cache.get("key")
    """

    def __init__(
        self,
        host: str | None = None,
        port: int | None = None,
        db: int | None = None,
        ttl: int = 3600,
        enabled: bool | None = None,
        prefix: str = "cpa",
    ):
        self.host = host or os.getenv("REDIS_HOST", "localhost")
        self.port = port or int(os.getenv("REDIS_PORT", "6379"))
        self.db = db or int(os.getenv("REDIS_DB", "0"))
        self.ttl = ttl
        self.prefix = prefix

        if enabled is None:
            enabled = os.getenv("REDIS_ENABLED", "false").lower() == "true"

        self.enabled = enabled
        self._client = None
        self._hits = 0
        self._misses = 0

        if self.enabled:
            self._connect()

    def _connect(self) -> None:
        try:
            import redis

            self._client = redis.Redis(
                host=self.host,
                port=self.port,
                db=self.db,
                socket_connect_timeout=2,
                decode_responses=True,
            )
            self._client.ping()
            logger.info(f"RedisCache connected  {self.host}:{self.port}  db={self.db}")
        except Exception as e:
            logger.warning(f"Redis unavailable: {e}, cache disabled")
            self._client = None
            self.enabled = False

    def _key(self, namespace: str, raw: str) -> str:
        return f"{self.prefix}:{namespace}:{raw}"

    # ── 基础操作 ──────────────────────────────────────────────────

    def get(self, key: str) -> Any | None:
        """获取缓存值，未命中返回 None。"""
        if not self._client:
            self._misses += 1
            return None

        try:
            raw = self._client.get(key)
            if raw is None:
                self._misses += 1
                return None
            self._hits += 1
            return json.loads(raw)
        except Exception:
            self._misses += 1
            return None

    def set(self, key: str, value: Any, ttl: int | None = None) -> None:
        """写入缓存。"""
        if not self._client:
            return

        try:
            self._client.setex(
                key, ttl if ttl is not None else self.ttl, json.dumps(value, ensure_ascii=False)
            )
        except Exception as e:
            logger.warning(f"Redis set failed: {e}")

    def delete(self, key: str) -> None:
        """删除指定 key。"""
        if not self._client:
            return
        try:
            self._client.delete(key)
        except Exception as e:
            logger.warning(f"Redis delete failed: {e}")

    def clear(self) -> None:
        """清除当前 prefix 下的所有缓存。"""
        if not self._client:
            return
        try:
            pattern = f"{self.prefix}:*"
            keys = list(self._client.scan_iter(match=pattern, count=100))
            if keys:
                self._client.delete(*keys)
            logger.info(f"Cache cleared: {len(keys)} keys removed")
        except Exception as e:
            logger.warning(f"Redis clear failed: {e}")

    # ── Embedding 缓存 ────────────────────────────────────────────

    def get_embedding(self, text: str) -> list[float] | None:
        """获取文本的缓存向量。"""
        key = self._key("emb", _hash_text(text))
        return self.get(key)

    def set_embedding(self, text: str, embedding: list[float]) -> None:
        """缓存文本向量。"""
        key = self._key("emb", _hash_text(text))
        self.set(key, embedding, ttl=self.ttl * 24)  # 向量缓存更久

    def get_embeddings_batch(
        self, texts: list[str]
    ) -> tuple[list[list[float]], list[int]]:
        """批量获取缓存向量。

        Returns:
            (cached_embeddings, missing_indices): 已缓存的向量和缺失的索引列表。
        """
        found: dict[int, list[float]] = {}
        for i, t in enumerate(texts):
            emb = self.get_embedding(t)
            if emb is not None:
                found[i] = emb

        missing = [i for i in range(len(texts)) if i not in found]
        cached = [found[i] for i in sorted(found)]
        return cached, missing

    # ── Retrieval 缓存 ────────────────────────────────────────────

    def get_retrieval(self, query: str, top_k: int) -> list[dict] | None:
        """获取检索结果缓存。"""
        raw = f"{_hash_text(query)}:{top_k}"
        key = self._key("ret", raw)
        return self.get(key)

    def set_retrieval(
        self, query: str, top_k: int, results: list[dict]
    ) -> None:
        """缓存检索结果。"""
        raw = f"{_hash_text(query)}:{top_k}"
        key = self._key("ret", raw)
        self.set(key, results, ttl=300)  # 检索结果缓存 5 分钟

    # ── Answer 缓存 ───────────────────────────────────────────────

    def get_answer(self, query: str, context_hash: str) -> str | None:
        """获取回答缓存。"""
        raw = f"{_hash_text(query)}:{context_hash}"
        key = self._key("ans", raw)
        return self.get(key)

    def set_answer(
        self, query: str, context_hash: str, answer: str
    ) -> None:
        """缓存回答。"""
        raw = f"{_hash_text(query)}:{context_hash}"
        key = self._key("ans", raw)
        self.set(key, answer, ttl=600)  # 回答缓存 10 分钟

    # ── 统计 ──────────────────────────────────────────────────────

    @property
    def hit_rate(self) -> float:
        total = self._hits + self._misses
        return round(self._hits / total, 4) if total else 0.0

    def stats(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "hits": self._hits,
            "misses": self._misses,
            "hit_rate": self.hit_rate,
        }

    def __repr__(self) -> str:
        status = f"{self.host}:{self.port}" if self.enabled else "disabled"
        return f"RedisCache({status} | hits={self._hits} miss={self._misses})"


# ── 模块级单例 ────────────────────────────────────────────────────

_cache: RedisCache | None = None


def get_cache() -> RedisCache:
    global _cache
    if _cache is None:
        _cache = RedisCache()
    return _cache
