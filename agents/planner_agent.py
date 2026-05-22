from __future__ import annotations

from graph.state import AgentState

AGENT_CONFIG = {
    "qa": {
        "agent": "technical",
        "prompt": "你是问答助手，基于检索结果准确回答问题。",
        "top_k": 5,
        "need_rerank": False,
        "score_threshold": 0.3,
    },
    "summary": {
        "agent": "technical",
        "prompt": "你是摘要助手，对多份文档进行结构化总结。",
        "top_k": 5,
        "need_rerank": False,
        "score_threshold": 0.3,
    },
    "report": {
        "agent": "report",
        "prompt": "你是报告助手，生成竞品分析报告（含 SWOT）。",
        "top_k": 10,
        "need_rerank": True,
        "score_threshold": 0.5,
    },
    "swot": {
        "agent": "swot",
        "prompt": "你是 SWOT 分析专家，从优劣势机会威胁四维度评估。",
        "top_k": 10,
        "need_rerank": True,
        "score_threshold": 0.5,
    },
    "market": {
        "agent": "market",
        "prompt": "你是市场研究分析师，擅长竞品分析和市场调研。",
        "top_k": 8,
        "need_rerank": True,
        "score_threshold": 0.4,
    },
}


class PlannerAgent:
    """分析用户意图，拆解任务步骤，路由到对应特化 Agent。"""

    def __init__(self, default_task: str = "qa"):
        self.default_task = default_task

    def __call__(self, state: AgentState) -> dict:
        query = state.get("search_query", "")
        file_path = state.get("file_path", "")

        task_type = self._classify(query)
        cfg = AGENT_CONFIG.get(task_type, AGENT_CONFIG["qa"])

        return {
            "task_type": task_type,
            "status": "parsing",
            "need_rerank": cfg["need_rerank"],
            "score_threshold": cfg["score_threshold"],
            "top_k": cfg["top_k"],
            "metadata": {
                "task_prompt": cfg["prompt"],
                "agent_name": cfg["agent"],
                "source_file": file_path,
            },
        }

    def _classify(self, query: str) -> str:
        q = query.lower()
        if any(kw in q for kw in ["swot", "优势", "劣势", "机会", "威胁"]):
            return "swot"
        if any(kw in q for kw in [
            "市场", "竞品", "竞争对手", "市场份额", "市场调研", "竞争分析",
            "对标", "benchmark", "市场格局", "行业分析",
        ]):
            return "market"
        if any(kw in q for kw in ["报告", "总结", "竞品分析报告", "对比", "综合分析"]):
            return "report"
        if any(kw in q for kw in ["摘要", "概括", "简述", "总结一下"]):
            return "summary"
        return "qa"
