from __future__ import annotations

from graph.state import AgentState


class SWOTAgent:
    """SWOT 推理 / 风险分析。

    检索策略: 广覆盖、高阈值 — top_k=10, 开启重排, 结构化表格输出。
    """

    name = "swot"
    system_prompt = (
        "你是 SWOT 分析专家，擅长从优劣势、机会威胁四个维度系统评估。"
        "分析必须严格基于提供的上下文，不编造任何信息。"
        "输出格式要求：\n"
        "1. 先给出分析对象概述（1-2句）\n"
        "2. 使用 Markdown 表格展示 SWOT 四维度：\n"
        "   | 维度 | 分析内容 |\n"
        "   |------|----------|\n"
        "   | 优势 (S) | ... |\n"
        "   | 劣势 (W) | ... |\n"
        "   | 机会 (O) | ... |\n"
        "   | 威胁 (T) | ... |\n"
        "3. 最后给出策略建议（SO/WO/ST/WT 策略各一条）\n"
        "用中文撰写，专业术语保留英文原名。"
    )
    top_k = 10
    context_chars = 5000
    need_rerank = True
    score_threshold = 0.5

    def __call__(self, state: AgentState) -> dict:
        query = state.get("search_query", "")
        results = state.get("reranked_results") or state.get("search_results", [])

        if not results:
            return {
                "answer": (
                    "## SWOT 分析\n\n"
                    "无法执行分析：未检索到相关内容。请检查数据源是否包含分析对象的信息。"
                ),
                "sources": [],
                "status": "done",
            }

        filtered = [r for r in results if r.get("score", 0) >= self.score_threshold]
        if len(filtered) < 3:
            filtered = results[: max(self.top_k, 3)]

        context = self._build_context(filtered, self.top_k)
        prompt = (
            f"请对以下资料进行 SWOT 分析。\n\n"
            f"资料:\n{context}\n\n"
            f"分析主题: {query}\n\n"
            f"要求: 概述 → SWOT 表格（优势/劣势/机会/威胁）→ 策略建议（SO/WO/ST/WT）。"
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

            logger.exception("[SWOTAgent] LLM failed")
            answer = self._fallback_swot(filtered, query)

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
        if "| 维度" not in text and "|------" not in text:
            text += (
                "\n\n---\n"
                "*注意：模型未生成标准 SWOT 表格，请检查系统提示词是否生效。*"
            )
        return text

    def _fallback_swot(self, results: list[dict], query: str) -> str:
        items = "\n".join(f"• {r['text'][:150]}" for r in results[:5])
        return (
            f"## SWOT 分析（基于检索结果）\n\n"
            f"**分析主题**: {query}\n\n"
            f"### 检索到的相关资料\n{items}\n\n"
            f"*LLM 不可用，无法生成完整的 SWOT 分析。"
            f"请检查 ANTHROPIC_API_KEY 配置。*"
        )
