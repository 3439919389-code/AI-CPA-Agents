from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from loguru import logger

try:
    from ragas import evaluate as _ragas_evaluate
    from ragas.metrics.collections import (
        AnswerRelevancy,
        ContextPrecision,
        Faithfulness,
    )

    RAGAS_AVAILABLE = True
except ImportError:
    try:
        from ragas import evaluate as _ragas_evaluate
        from ragas.metrics import (
            answer_relevancy as AnswerRelevancy,
            context_precision as ContextPrecision,
            faithfulness as Faithfulness,
        )

        RAGAS_AVAILABLE = True
    except ImportError:
        RAGAS_AVAILABLE = False
        logger.warning("ragas not installed, evaluation will use heuristic metrics")

try:
    from datasets import Dataset

    DATASETS_AVAILABLE = True
except ImportError:
    DATASETS_AVAILABLE = False


# ── 示例评估数据集 ────────────────────────────────────────────────

EXAMPLE_DATASET: list[dict[str, Any]] = [
    {
        "question": "软件工程师的月薪范围是多少？",
        "ground_truth": "软件工程师月薪范围 12,000 - 40,000 元",
        "contexts": [
            "##\t软件工程师\n代码：2-02-10-03\t设计、开发、测试和维护软件系统及应用。"
            "\t精通至少一种编程语言（Java/Python/Go），算法与数据结构，系统设计，版本控制（Git）。"
            "\t逻辑思维、问题解决能力、团队协作与沟通、持续学习能力。"
            "\t月薪 12,000 - 40,000 元（初级-资深）",
        ],
    },
    {
        "question": "数据分析师需要哪些硬技能？",
        "ground_truth": "数据分析师需要 SQL、Excel、BI 工具、统计学基础，部分要求 Python 或 R",
        "contexts": [
            "数据分析师\tSQL、Excel、BI 工具（Tableau/Power BI）、统计学基础、"
            "Python 或 R（进阶要求）\t逻辑分析、业务理解、数据敏感度、报告撰写"
        ],
    },
    {
        "question": "哪些职业支持远程办公？",
        "ground_truth": "软件工程师、UI/UX 设计师、内容运营/新媒体编辑支持远程办公",
        "contexts": [
            "软件工程师\t远程友好，大量远程岗位",
            "UI/UX 设计师\t支持远程，设计类岗位远程化程度高",
            "内容运营/新媒体编辑\t经常远程，内容创作不受地域限制",
        ],
    },
    {
        "question": "产品经理的核心职责是什么？",
        "ground_truth": "产品经理负责需求分析、产品规划、PRD 撰写、跨部门协调",
        "contexts": [
            "##\t产品经理\n代码：2-02-10-02\t需求分析、产品规划、PRD 撰写、"
            "跨部门协调与推动。\tAxure/Figma、需求文档撰写、数据分析基础、"
            "项目管理（Scrum/Kanban）。\t沟通协调、用户同理心、逻辑思维、决策力。"
            "\t月薪 15,000 - 45,000 元（含绩效奖金）",
        ],
    },
    {
        "question": "月薪最高的职业有哪些？",
        "ground_truth": "销售经理(B2B)月薪 15,000-45,000 元，软件工程师 12,000-40,000 元，产品经理 15,000-45,000 元",
        "contexts": [
            "软件工程师\t月薪 12,000 - 40,000 元（初级-资深）",
            "产品经理\t月薪 15,000 - 45,000 元（含绩效奖金）",
            "销售经理（B2B）\t月薪 15,000 - 45,000 元（含提成/奖金）",
        ],
    },
]


# ── 评估指标实现 ──────────────────────────────────────────────────

def _compute_context_precision(
    contexts: list[str], ground_truth: str
) -> float:
    """计算上下文精度：ground_truth 在上下文中被覆盖的比例。"""
    if not contexts or not ground_truth:
        return 0.0

    gt_tokens = set(ground_truth)
    hits = sum(1 for ctx in contexts if gt_tokens & set(ctx))
    return round(hits / len(contexts), 4)


def _compute_faithfulness(answer: str, contexts: list[str]) -> float:
    """计算忠实度：answer 中的声明有多少能从上下文中找到支撑。"""
    if not answer or not contexts:
        return 0.0

    # 简单启发式：按短句分割，检查是否有上下文包含相似内容
    sentences = [s.strip() for s in answer.replace("；", "；\n").split("\n") if s.strip()]
    if not sentences:
        return 0.0

    supported = 0
    for sent in sentences:
        # 检查句子中的关键词是否出现在任一上下文中
        sent_chars = set(sent)
        for ctx in contexts:
            if len(sent_chars & set(ctx)) / max(len(sent_chars), 1) > 0.3:
                supported += 1
                break

    return round(supported / len(sentences), 4)


def _compute_answer_relevancy(
    question: str, answer: str
) -> float:
    """计算答案相关性：answer 是否直接回应 question。"""
    if not question or not answer:
        return 0.0

    q_tokens = set(question)
    a_tokens = set(answer)
    overlap = q_tokens & a_tokens
    return round(len(overlap) / max(len(q_tokens), 1), 4)


# ── 主评估函数 ────────────────────────────────────────────────────

def evaluate_rag(
    dataset: list[dict[str, Any]] | None = None,
    llm_client=None,
    output_path: str | None = None,
) -> dict[str, Any]:
    """评估 RAG 检索和回答质量。

    Args:
        dataset: 评估数据列表，每项含 question, ground_truth, contexts，可选 answer。
                 若未提供 answer，需提供 llm_client 以生成回答。
        llm_client: LLM 客户端，用于生成回答（若 dataset 中无 answer 字段）。
        output_path: JSON 报告输出路径（可选）。

    Returns:
        {
            "metrics": {"context_precision": float, "faithfulness": float, "answer_relevancy": float},
            "per_question": [{...}],
            "avg_score": float,
        }
    """
    data = dataset or EXAMPLE_DATASET

    if RAGAS_AVAILABLE and DATASETS_AVAILABLE:
        return _evaluate_with_ragas(data, llm_client, output_path)

    logger.info("Using built-in heuristic metrics (ragas not available)")
    return _evaluate_heuristic(data, llm_client, output_path)


def _evaluate_heuristic(
    dataset: list[dict[str, Any]],
    llm_client=None,
    output_path: str | None = None,
) -> dict[str, Any]:
    """使用内置启发式指标进行评估（无需 ragas 依赖）。"""
    per_question: list[dict[str, Any]] = []

    for i, item in enumerate(dataset):
        question = item["question"]
        ground_truth = item.get("ground_truth", "")
        contexts = item.get("contexts", [])
        answer = item.get("answer", "")

        if not answer and llm_client:
            try:
                ctx_str = "\n".join(contexts[:3])
                prompt = f"上下文:\n{ctx_str}\n\n问题: {question}"
                answer = llm_client.generate(
                    system="基于上下文准确回答问题，用中文。",
                    prompt=prompt,
                )
            except Exception:
                answer = ""

        if not answer:
            # 无 LLM 时用上下文拼接作为伪回答
            answer = " ".join(contexts[:2])

        cp = _compute_context_precision(contexts, ground_truth)
        faith = _compute_faithfulness(answer, contexts)
        relevancy = _compute_answer_relevancy(question, answer)

        per_question.append({
            "index": i,
            "question": question[:100],
            "answer": answer[:200],
            "context_precision": cp,
            "faithfulness": faith,
            "answer_relevancy": relevancy,
        })

        logger.info(
            f"[eval] q{i}  cp={cp:.3f}  faith={faith:.3f}  relev={relevancy:.3f}"
        )

    n = len(per_question) or 1
    metrics = {
        "context_precision": round(
            sum(q["context_precision"] for q in per_question) / n, 4
        ),
        "faithfulness": round(
            sum(q["faithfulness"] for q in per_question) / n, 4
        ),
        "answer_relevancy": round(
            sum(q["answer_relevancy"] for q in per_question) / n, 4
        ),
    }
    avg_score = round(sum(metrics.values()) / len(metrics), 4)

    report = {
        "metrics": metrics,
        "avg_score": avg_score,
        "per_question": per_question,
        "num_questions": len(per_question),
    }

    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        Path(output_path).write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        logger.info(f"Evaluation report saved to {output_path}")

    return report


def _evaluate_with_ragas(
    dataset: list[dict[str, Any]],
    llm_client=None,
    output_path: str | None = None,
) -> dict[str, Any]:
    """使用 ragas 库进行评估。"""
    import os

    # 配置 ragas 使用的 LLM 和 embedding
    ragas_items = []
    for item in dataset:
        entry = {
            "question": item["question"],
            "contexts": item.get("contexts", []),
            "ground_truth": item.get("ground_truth", ""),
        }
        if "answer" in item:
            entry["answer"] = item["answer"]
        ragas_items.append(entry)

    # ragas 0.3+ expects "response" not "answer" for faithfulness
    for item in ragas_items:
        if "answer" in item and "response" not in item:
            item["response"] = item.pop("answer")

    try:
        ds = Dataset.from_list(ragas_items)
        result = _ragas_evaluate(
            ds,
            metrics=[ContextPrecision(), Faithfulness(), AnswerRelevancy()],
        )
        result_dict = dict(result)
        metrics = {
            "context_precision": round(float(result_dict.get("context_precision", 0)), 4),
            "faithfulness": round(float(result_dict.get("faithfulness", 0)), 4),
            "answer_relevancy": round(float(result_dict.get("answer_relevancy", 0)), 4),
        }
        avg_score = round(sum(metrics.values()) / len(metrics), 4)
        per_question = result.to_pandas().to_dict("records") if hasattr(result, "to_pandas") else []

        report = {
            "metrics": metrics,
            "avg_score": avg_score,
            "per_question": per_question,
            "num_questions": len(dataset),
        }
    except Exception as e:
        logger.exception(f"Ragas evaluation failed: {e}")
        return _evaluate_heuristic(dataset, llm_client, output_path)

    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        Path(output_path).write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        logger.info(f"Evaluation report saved to {output_path}")

    return report


# ── 命令行入口 ────────────────────────────────────────────────────

if __name__ == "__main__":
    report = evaluate_rag(output_path="./output/eval_report.json")
    print(json.dumps(report["metrics"], ensure_ascii=False, indent=2))
    print(f"Avg score: {report['avg_score']:.3f}")
