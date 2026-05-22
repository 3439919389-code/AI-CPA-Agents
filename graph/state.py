from __future__ import annotations

from typing import Annotated, Any, TypedDict

from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    """全局状态，流经所有 Agent 节点。"""

    messages: Annotated[list, add_messages]
    file_path: str
    raw_text: str
    doc_type: str
    chunks: list[dict]
    chunk_count: int
    search_query: str
    search_results: list[dict]
    reranked_results: list[dict]
    top_k: int
    task_type: str
    need_rerank: bool
    score_threshold: float
    answer: str
    sources: list[str]
    method: str
    status: str
    error: str
    metadata: dict[str, Any]
