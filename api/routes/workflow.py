"""Workflow API — 供前端调用的 LangGraph 流程端点。"""

from __future__ import annotations

import json
import time
from pathlib import Path

from fastapi import APIRouter, Form, UploadFile
from fastapi.responses import StreamingResponse

from graph.workflow import build_workflow
from graph.state import AgentState

router = APIRouter(prefix="/api/workflow", tags=["Workflow"])


async def _run_pipeline(
    file_path: str, query: str
) -> dict:
    """执行完整 pipeline，返回最终结果 + trace。"""
    wf = build_workflow()
    t0 = time.time()

    initial: AgentState = {
        "messages": [],
        "file_path": file_path,
        "raw_text": "",
        "doc_type": "",
        "chunks": [],
        "chunk_count": 0,
        "search_query": query,
        "search_results": [],
        "reranked_results": [],
        "top_k": 5,
        "task_type": "",
        "need_rerank": False,
        "score_threshold": 0.5,
        "answer": "",
        "sources": [],
        "method": "",
        "status": "start",
        "error": "",
        "metadata": {},
    }

    result = wf.invoke(initial, config={"recursion_limit": 20})
    elapsed = round(time.time() - t0, 3)

    return {
        "answer": result.get("answer", ""),
        "sources": [
            {
                "text": s,
                "score": r.get("score", 0) if isinstance(r, dict) else 0,
                "rerank_score": r.get("rerank_score") if isinstance(r, dict) else None,
            }
            for s, r in zip(
                result.get("sources", []),
                result.get("reranked_results") or result.get("search_results") or [],
            )
        ],
        "task_type": result.get("task_type", ""),
        "agent_name": result.get("metadata", {}).get("agent_name", ""),
        "method": result.get("method", ""),
        "chunk_count": result.get("chunk_count", 0),
        "status": result.get("status", ""),
        "trace": {
            "total_seconds": elapsed,
            "status": result.get("status", ""),
        },
    }


@router.post("/run")
async def workflow_run(payload: dict):
    """非流式执行 workflow。

    Request:
        {"file_path": "data.md", "query": "软件工程师需要什么技能？"}

    Response:
        {"answer": "...", "sources": [...], "task_type": "qa", "agent_name": "technical", "trace": {...}}
    """
    file_path = payload.get("file_path", "")
    query = payload.get("query", "")

    if not file_path or not query:
        return {"status": "error", "message": "缺少 file_path 或 query"}

    if not Path(file_path).exists():
        return {"status": "error", "message": f"文件不存在: {file_path}"}

    return await _run_pipeline(file_path, query)


@router.post("/stream")
async def workflow_stream(payload: dict):
    """SSE 流式执行 workflow — 逐步推送状态更新 + token 流。

    Request:
        {"file_path": "data.md", "query": "做一份SWOT分析"}

    SSE events:
        data: {"type":"status","stage":"parsing","message":"解析中..."}
        data: {"type":"status","stage":"chunking","message":"切分中..."}
        data: {"type":"status","stage":"searching","message":"检索中..."}
        data: {"type":"status","stage":"reranking","message":"重排中..."}
        data: {"type":"token","content":"分析"}
        data: {"type":"token","content":"如下"}
        ...
        data: {"type":"done","result":{...}}
    """
    file_path = payload.get("file_path", "")
    query = payload.get("query", "")

    if not file_path or not query:
        return StreamingResponse(
            _sse_error("缺少 file_path 或 query"),
            media_type="text/event-stream",
        )

    if not Path(file_path).exists():
        return StreamingResponse(
            _sse_error(f"文件不存在: {file_path}"),
            media_type="text/event-stream",
        )

    return StreamingResponse(
        _stream_pipeline(file_path, query),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


async def _stream_pipeline(file_path: str, query: str):
    """流式执行 pipeline，逐步 yield SSE 事件。"""
    t0 = time.time()

    # Stage 1: parse
    yield _sse_event("status", {"stage": "parsing", "message": "文档解析中..."})
    await _sleep(0.1)

    # Stage 2: chunk
    yield _sse_event("status", {"stage": "chunking", "message": "文本切分中..."})
    await _sleep(0.1)

    # Stage 3: embed
    yield _sse_event("status", {"stage": "embedding", "message": "向量化中..."})
    await _sleep(0.1)

    # Stage 4: search
    yield _sse_event("status", {"stage": "searching", "message": "语义检索中..."})

    # Execute actual pipeline
    result = await _run_pipeline(file_path, query)
    await _sleep(0.1)

    # Stage 5: rerank
    if result["method"] and "rerank" in result["method"]:
        yield _sse_event("status", {"stage": "reranking", "message": "Cross-Encoder 重排中..."})
        await _sleep(0.1)

    # Stage 6: generate — stream tokens
    yield _sse_event("status", {
        "stage": "generating",
        "message": f"Agent: {result['agent_name']} | Task: {result['task_type']}",
    })

    # 模拟 token 流（实际 token 流需要 LLM 层支持 streaming）
    answer = result["answer"]
    chunk_size = max(1, len(answer) // 40)
    for i in range(0, len(answer), chunk_size):
        chunk = answer[i : i + chunk_size]
        yield _sse_event("token", {"content": chunk})
        await _sleep(0.03)

    # Final result
    elapsed = round(time.time() - t0, 3)
    result["trace"]["total_seconds"] = elapsed
    yield _sse_event("done", result)

    # Close stream
    yield "data: [DONE]\n\n"


async def _sleep(seconds: float):
    import asyncio
    await asyncio.sleep(seconds)


async def _sse_error(message: str):
    yield _sse_event("error", {"message": message})
    yield "data: [DONE]\n\n"


def _sse_event(event_type: str, data: dict) -> str:
    return f"event: {event_type}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"
