from ingestion.indexing import Indexer
from retrieval.bm25 import BM25Retriever
from retrieval.hybrid_search import HybridSearcher

indexer = Indexer()

chunks = [
    "Cursor 是一个 AI 编程工具",
    "VSCode 是微软开发的编辑器",
    "ChatGPT 可以生成代码",
]

indexer.delete_all()
indexer.add_chunks(chunks, source="test.pdf")

# BM25 从 Indexer 取语料建库
bm25 = BM25Retriever()
bm25.fit(indexer.get_texts())

# 混合检索: BM25 + 向量 0.5+0.5
hybrid = HybridSearcher(indexer, bm25, alpha=0.5)

for q in ["AI 编程工具", "代码生成", "编辑器"]:
    print(f"查询: {q}")
    for h in hybrid.search(q, top_k=3):
        print(f"  [{h['score']:.2f}] bm25={h['bm25_score']:.2f} vec={h['vec_score']:.2f}  {h['text']}")
    print()

indexer.delete_all()
