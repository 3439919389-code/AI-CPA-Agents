from __future__ import annotations

from pathlib import Path
from typing import Sequence

import chromadb
from loguru import logger

from ingestion.chunking import Chunk, ChunkingConfig, ChunkingPipeline, DocType
from retrieval.embedding import Embedder


class Indexer:
    """中文文档索引：BGE 向量化 + ChromaDB 存储。

    用法:
        idx = Indexer()
        idx.add_text(markdown_text, doc_type="markdown", metadata={"source": "竞品分析"})
        idx.add_pdf("report.pdf")
        results = idx.search("Notion 的优势是什么", top_k=5)
    """

    def __init__(
        self,
        collection_name: str = "cpa_docs",
        persist_dir: str = "./data/chroma",
        embedding_provider: str = "local",
    ):
        self.client = chromadb.PersistentClient(path=persist_dir)
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        self.embedder = Embedder(provider=embedding_provider)
        self._pipe_cache: dict[DocType, ChunkingPipeline] = {}
        logger.info(
            f"Indexer ready  collection={collection_name}  "
            f"embed={embedding_provider}({self.embedder.dim}d)  "
            f"docs={self.collection.count()}"
        )

    # ── 添加文档 ────────────────────────────────────────────────

    def add_text(
        self,
        text: str,
        doc_type: str = "plain",
        metadata: dict | None = None,
        batch_size: int = 32,
    ) -> list[str]:
        """添加文本，自动切分 + 向量化 + 入库。返回 chunk ids。"""
        pipe = self._get_pipe(doc_type)
        chunks = pipe.chunk(text, metadata or {})
        return self._index_chunks(chunks, batch_size)

    def add_chunks(
        self,
        chunks: list[str],
        metadata: dict | None = None,
        source: str = "",
        batch_size: int = 32,
    ) -> list[str]:
        """添加已切分好的文本列表，直接向量化入库，不走自动切分。"""
        meta = {**(metadata or {}), "source": source} if source else (metadata or {})
        wrapped = [
            Chunk(text=t, metadata={**meta, "chunk_index": i})
            for i, t in enumerate(chunks)
        ]
        return self._index_chunks(wrapped, batch_size)

    def add_pdf(
        self,
        path: str | Path,
        metadata: dict | None = None,
        batch_size: int = 32,
    ) -> list[str]:
        """添加 PDF，自动解析 + 切分 + 向量化 + 入库。"""
        from ingestion.pdf_parser import PDFParser

        doc = PDFParser(extract_tables=False).parse(path)
        meta = {**(metadata or {}), "source": str(path)}

        pipe = self._get_pipe("pdf")
        chunks = pipe.chunk(doc.full_text, meta)
        return self._index_chunks(chunks, batch_size)

    def _get_pipe(self, doc_type: str) -> ChunkingPipeline:
        dt = {
            "markdown": DocType.MARKDOWN,
            "pdf": DocType.PDF,
            "html": DocType.HTML,
        }.get(doc_type, DocType.PLAIN)

        if dt not in self._pipe_cache:
            self._pipe_cache[dt] = ChunkingPipeline(ChunkingConfig(
                doc_type=dt, max_tokens=256, min_tokens=50, merge_short=True,
            ))
        return self._pipe_cache[dt]

    def _index_chunks(self, chunks: list[Chunk], batch_size: int) -> list[str]:
        if not chunks:
            return []

        texts = [c.text for c in chunks]
        embeddings = self.embedder.embed_batch(texts, batch_size)
        ids = [f"chunk_{self.collection.count() + i}" for i in range(len(chunks))]
        metadatas = [{**c.metadata, "text": c.text[:500]} for c in chunks]

        self.collection.add(
            ids=ids, embeddings=embeddings, documents=texts, metadatas=metadatas,
        )
        logger.info(f"Indexed {len(chunks)} chunks  total={self.collection.count()}")
        return ids

    # ── 检索 ────────────────────────────────────────────────────

    def search(
        self, query: str, top_k: int = 5
    ) -> list[dict]:
        """语义搜索，返回最相关的 chunks。"""
        qvec = self.embedder.embed(query)
        results = self.collection.query(
            query_embeddings=[qvec], n_results=top_k,
        )
        hits = []
        for i in range(len(results["ids"][0])):
            hits.append({
                "id": results["ids"][0][i],
                "text": results["documents"][0][i],
                "metadata": results["metadatas"][0][i],
                "score": 1 - results["distances"][0][i],  # cosine → similarity
            })
        return hits

    # ── 管理 ────────────────────────────────────────────────────

    def count(self) -> int:
        return self.collection.count()

    def delete_all(self) -> None:
        self.client.delete_collection(self.collection.name)
        self.collection = self.client.get_or_create_collection(
            name=self.collection.name, metadata={"hnsw:space": "cosine"},
        )
        logger.info("All documents deleted")

    def get_texts(self) -> list[str]:
        """返回所有已索引的文本，供 BM25 等稀疏检索建库用。"""
        data = self.collection.get()
        return data["documents"] or []

    def list_docs(self) -> list[dict]:
        """列出所有文档的 metadata。"""
        data = self.collection.get()
        return [
            {"id": i, "metadata": m}
            for i, m in zip(data["ids"], data["metadatas"])
        ]
