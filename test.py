import re
from ingestion.chunking import ChunkingPipeline, ChunkingConfig, DocType
from retrieval.embedding import Embedder
from retrieval.bm25 import BM25Retriever
from retrieval.hybrid_search import HybridSearcher

# ===== 1. 切分 =====
with open('data.md', 'r', encoding='utf-8') as f:
    text = f.read()

parts = re.split(r'\n(?=##\d*\t)', text)
raw = [p.strip() for p in parts[1:]]

pipe = ChunkingPipeline(ChunkingConfig(
    doc_type=DocType.PLAIN, max_tokens=300, min_tokens=50, merge_short=False,
))
chunks = []
for r in raw:
    chunks.extend(pipe.chunk(r))

print(f'[切分] {len(chunks)} 条\n')
for i, c in enumerate(chunks):
    print(f'  chunk{i} [{c.metadata["token_count"]}t] {c.text.split(chr(10))[0][:50]}')

# ===== 2. 向量化 + 建库 =====
texts = [c.text for c in chunks]
embedder = Embedder(provider='local')
vecs = embedder.embed_batch(texts)

from retrieval.vector_store import VectorStore
store = VectorStore()
store.add(texts, vecs)

# ===== 3. BM25 + 混合检索 =====
bm25 = BM25Retriever()
bm25.fit(texts)

hybrid = HybridSearcher.__new__(HybridSearcher)
hybrid.alpha = 0.5
hybrid.bm25 = bm25
hybrid.indexer = None  # 用 store 替代

# 简版：手动融合
print(f'\n{"="*60}')
query = '我想找一个轻松的工作，最好是远程的，薪水在10k-15k之间的。'
qv = embedder.embed(query)

bm25_hits = bm25.search(query, top_k=10)
vec_hits = store.search(qv, top_k=10)

# 按索引合并
scores = {}
for h in bm25_hits:
    scores[h['text']] = {'text': h['text'], 'bm25': h['score'], 'vec': 0}
for h in vec_hits:
    t = h['text']
    if t in scores:
        scores[t]['vec'] = h['score']
    else:
        scores[t] = {'text': t, 'bm25': 0, 'vec': h['score']}

for s in scores.values():
    s['score'] = 0.5 * s['bm25'] + 0.5 * s['vec']

ranked = sorted(scores.values(), key=lambda x: x['score'], reverse=True)

print(f'\n查询: "{query}"')
print(f'{"":-^60}')
for rank, h in enumerate(ranked):
    salary = re.findall(r'[\d,]+.\s*[-—]\s*[\d,]+', h['text'])
    sal = salary[-1] if salary else '?'
    name = h['text'].split('\n')[0][:40]
    print(f'#{rank+1} [{h["score"]:.3f}] bm25={h["bm25"]:.2f} vec={h["vec"]:.2f}  {sal:>16s} {name}')