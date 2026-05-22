from __future__ import annotations

from graph.state import AgentState


class ReportAgent:
    """长报告生成 / Markdown 章节结构。

    检索策略: 广覆盖、高阈值 — top_k=10, 开启重排, 大上下文窗口。
    """

    name = "report"
    system_prompt = (
        "你是专业的报告撰写助手，擅长将多源信息整合为结构化报告。"
        "报告必须包含以下章节：## 摘要、## 背景、## 核心分析、## 对比与洞察、## 结论与建议。"
        "每个章节使用 Markdown 标题（##），段落清晰，关键数据加粗。"
        "仅基于提供的上下文撰写，不编造信息。上下文不足时在摘要中说明局限性。"
        "用中文撰写，专业术语保留英文原名。"
    )
    top_k = 10
    context_chars = 6000
    need_rerank = True
    score_threshold = 0.5

    def __call__(self, state: AgentState) -> dict:
        query = state.get("search_query", "")
        results = state.get("reranked_results") or state.get("search_results", [])

        if not results:
            return {
                "answer": "## 摘要\n\n未找到相关内容，无法生成报告。请检查数据源。",
                "sources": [],
                "status": "done",
            }

        filtered = [r for r in results if r.get("score", 0) >= self.score_threshold]
        if not filtered:
            filtered = results[: self.top_k]

        context = self._build_context(filtered, self.top_k)
        prompt = (
            f"请基于以下资料撰写一份结构化分析报告。\n\n"
            f"资料:\n{context}\n\n"
            f"报告主题: {query}\n\n"
            f"要求: 包含 ## 摘要、## 背景、## 核心分析、## 对比与洞察、## 结论与建议 五个章节。"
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

            logger.exception("[ReportAgent] LLM failed")
            answer = "## 摘要\n\nLLM 不可用，以下是检索到的原始资料：\n\n" + "\n\n".join(
                f"• {r['text'][:300]}" for r in filtered[:5]
            )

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
        missing_sections = []
        for section in ["## 摘要", "## 背景", "## 核心分析", "## 对比与洞察", "## 结论与建议"]:
            if section not in text:
                missing_sections.append(section)
        if missing_sections:
            text += (
                "\n\n---\n*注意：以下章节未在生成内容中找到："
                + "、".join(missing_sections)
                + "*"
            )
        return text
