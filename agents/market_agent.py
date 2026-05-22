from __future__ import annotations

from graph.state import AgentState


class MarketAgent:
    """市场调研 / 竞品分析。

    检索策略: 中等覆盖、中等阈值 — top_k=8, 开启重排, 结构化市场报告输出。
    """

    name = "market"
    system_prompt = (
        "你是资深市场研究分析师，擅长竞品分析和市场调研。"
        "分析必须严格基于提供的上下文，不编造市场数据。"
        "输出格式要求：\n"
        "1. ## 市场概览 — 目标市场/领域简述\n"
        "2. ## 竞品格局 — 列出主要竞品及其定位（表格）\n"
        "3. ## 对比分析 — 从价格、功能、目标用户维度对比\n"
        "4. ## 机会与挑战 — 市场空白、进入壁垒\n"
        "5. ## 建议 — 差异化策略建议\n"
        "用中文撰写，数据和关键信息加粗，专业术语保留英文原名。"
    )
    top_k = 8
    context_chars = 5000
    need_rerank = True
    score_threshold = 0.4

    def __call__(self, state: AgentState) -> dict:
        query = state.get("search_query", "")
        results = state.get("reranked_results") or state.get("search_results", [])

        if not results:
            return {
                "answer": (
                    "## 市场概览\n\n"
                    "无法执行市场分析：未检索到相关竞品数据。请确保数据源包含市场和竞品信息。"
                ),
                "sources": [],
                "status": "done",
            }

        filtered = [r for r in results if r.get("score", 0) >= self.score_threshold]
        if len(filtered) < 3:
            filtered = results[: max(self.top_k, 3)]

        context = self._build_context(filtered, self.top_k)
        prompt = (
            f"请基于以下资料进行市场调研与竞品分析。\n\n"
            f"资料:\n{context}\n\n"
            f"调研主题: {query}\n\n"
            f"要求: 市场概览 → 竞品格局（表格）→ 对比分析 → 机会与挑战 → 策略建议。"
        )

        try:
            from llm.client import LLMClient

            llm = LLMClient()
            raw = llm.generate(
                system=self.system_prompt, prompt=prompt, max_tokens=4096
            )
            answer = self._format_output(raw)
        except Exception:
            from loguru import logger

            logger.exception("[MarketAgent] LLM failed")
            answer = self._fallback_market(filtered, query)

        return {
            "answer": answer,
            "sources": [r["text"] for r in filtered[: self.top_k]],
            "status": "done",
        }

    def _build_context(self, results: list[dict], top_k: int) -> str:
        chunks = []
        total = 0
        for i, r in enumerate(results[:top_k]):
            text = r["text"]
            if total + len(text) > self.context_chars:
                remaining = self.context_chars - total
                if remaining > 100:
                    chunks.append(text[:remaining] + "...")
                break
            chunks.append(f"[资料{i+1}]\n{text}")
            total += len(text)
        return "\n\n" + "\n\n".join(chunks)

    def _format_output(self, raw: str) -> str:
        text = raw.strip()
        required_sections = [
            "## 市场概览",
            "## 竞品格局",
            "## 对比分析",
            "## 机会与挑战",
            "## 建议",
        ]
        missing = [s for s in required_sections if s not in text]
        if missing:
            text += (
                "\n\n---\n"
                "*注意：以下章节未在生成内容中找到："
                + "、".join(missing)
                + "*"
            )
        return text

    def _fallback_market(self, results: list[dict], query: str) -> str:
        items = "\n".join(f"• {r['text'][:150]}" for r in results[:5])
        return (
            f"## 市场概览\n\n**调研主题**: {query}\n\n"
            f"### 检索到的相关资料\n{items}\n\n"
            f"*LLM 不可用，无法生成完整的市场分析报告。"
            f"请检查 ANTHROPIC_API_KEY 配置。*"
        )
