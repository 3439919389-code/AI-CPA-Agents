from __future__ import annotations

from graph.state import AgentState


class TechnicalAgent:
    """技术文档 QA / API 分析 / 架构解释。

    检索策略: 高精度、小范围 — top_k=5, 不重排, 低阈值。
    """

    name = "technical"
    system_prompt = (
        "你是资深技术专家，擅长代码分析、系统架构和 API 文档。"
        "仅基于提供的上下文回答问题。若上下文信息不足，明确指出缺少哪些信息。"
        "回答格式：先给出直接结论，再展开技术细节，必要时附代码示例或架构要点。"
        "用中文回答，专业术语保留英文原名。"
    )
    top_k = 5
    context_chars = 3000
    need_rerank = False
    score_threshold = 0.3

    def __call__(self, state: AgentState) -> dict:
        query = state.get("search_query", "")
        results = state.get("reranked_results") or state.get("search_results", [])

        if not results:
            return {
                "answer": "未找到相关技术文档，请检查数据源。",
                "sources": [],
                "status": "done",
            }

        filtered = [r for r in results if r.get("score", 0) >= self.score_threshold]
        if not filtered:
            filtered = results[: self.top_k]

        context = self._build_context(filtered, self.top_k)
        prompt = f"技术文档:\n{context}\n\n问题: {query}"

        try:
            from llm.client import LLMClient

            llm = LLMClient()
            raw = llm.generate(system=self.system_prompt, prompt=prompt)
            answer = self._format_output(raw)
        except Exception:
            from loguru import logger

            logger.exception("[TechnicalAgent] LLM failed")
            answer = "（LLM 不可用）\n\n" + "\n".join(
                f"• {r['text'][:200]}" for r in filtered[:3]
            )

        return {
            "answer": answer,
            "sources": [r["text"] for r in filtered[: self.top_k]],
            "status": "done",
        }

    def _build_context(self, results: list[dict], top_k: int) -> str:
        chunks = []
        total = 0
        for r in results[:top_k]:
            text = r["text"]
            if total + len(text) > self.context_chars:
                remaining = self.context_chars - total
                if remaining > 100:
                    chunks.append(text[:remaining] + "...")
                break
            chunks.append(text)
            total += len(text)
        return "\n\n---\n\n".join(chunks)

    def _format_output(self, raw: str) -> str:
        return raw.strip()
