"""
Evaluate the multi-agent orchestrator.

Usage:
    python -m evaluation.evaluate_agents --questions evaluation/test_dataset_template.json
    python -m evaluation.evaluate_agents --question "Điều 1 quy định gì?" --document-ids 1,2
"""
import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.agents.orchestrator import initialize_agent_system
from src.rag.rag_engine import RAGEngine

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def run_agent_evaluation(
    questions: List[str],
    document_ids: Optional[List[int]] = None,
) -> Dict[str, Any]:
    rag_engine = RAGEngine(enable_reranking=True)
    orchestrator = initialize_agent_system(rag_engine)

    rows = []
    for question in questions:
        logger.info("Evaluating: %s", question[:80])
        response = orchestrator.invoke({
            "question": question,
            "document_ids": document_ids,
            "top_k": 5,
            "session_id": "agent_eval",
        })
        verification = response.get("verification", {})
        evidence_grade = response.get("evidence_grade", {})
        sources = response.get("sources", [])
        source_count = len(sources)
        cited_source_count = sum(1 for source in sources if source.get("content_preview") or source.get("content"))
        rows.append({
            "question": question,
            "answer": response.get("answer", ""),
            "route": response.get("route"),
            "source_count": source_count,
            "image_artifact_count": len(response.get("image_artifacts", [])),
            "grounded": verification.get("grounded"),
            "verification_issues": verification.get("issues", []),
            "requires_clarification": response.get("requires_clarification", False),
            "sub_query_count": len(response.get("sub_queries", [])),
            "retry_count": response.get("retry_count", 0),
            "evidence_sufficient": evidence_grade.get("sufficient"),
            "evidence_confidence": evidence_grade.get("confidence"),
            "citation_source_coverage": cited_source_count / max(source_count, 1),
            "response_time_ms": response.get("response_time_ms", 0),
        })

    total = len(rows) or 1
    grounded_count = sum(1 for row in rows if row.get("grounded") is True)
    clarification_count = sum(1 for row in rows if row.get("requires_clarification") is True)
    retry_success_count = sum(
        1
        for row in rows
        if row.get("retry_count", 0) > 0 and row.get("grounded") is True
    )
    retry_count = sum(1 for row in rows if row.get("retry_count", 0) > 0)
    avg_latency = sum(row["response_time_ms"] for row in rows) / total
    with_sources = sum(1 for row in rows if row["source_count"] > 0)
    avg_citation_coverage = sum(row["citation_source_coverage"] for row in rows) / total

    return {
        "summary": {
            "total_questions": len(rows),
            "grounded_rate": grounded_count / total,
            "clarification_rate": clarification_count / total,
            "retry_success_rate": retry_success_count / max(retry_count, 1),
            "citation_accuracy_proxy": avg_citation_coverage,
            "source_coverage_rate": with_sources / total,
            "avg_latency_ms": avg_latency,
        },
        "rows": rows,
    }


def load_questions(path: Optional[str], single_question: Optional[str]) -> List[str]:
    if single_question:
        return [single_question]
    if not path:
        return [
            "Luật Đường sắt quy định phạm vi điều chỉnh như thế nào?",
            "Tóm tắt các điểm chính trong tài liệu đã chọn.",
        ]

    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, list):
        return [item["question"] if isinstance(item, dict) else str(item) for item in data]
    if isinstance(data, dict) and "test_cases" in data:
        return [item["question"] for item in data["test_cases"]]
    raise ValueError(f"Unsupported question dataset format: {path}")


def parse_document_ids(value: Optional[str]) -> Optional[List[int]]:
    if not value:
        return None
    return [int(part.strip()) for part in value.split(",") if part.strip()]


def main():
    parser = argparse.ArgumentParser(description="Evaluate multi-agent NotebookLM workflow")
    parser.add_argument("--questions", help="JSON file with questions or test_cases")
    parser.add_argument("--question", help="Single question to run")
    parser.add_argument("--document-ids", help="Comma-separated document IDs")
    parser.add_argument("--output", help="Optional JSON output file")
    args = parser.parse_args()

    questions = load_questions(args.questions, args.question)
    result = run_agent_evaluation(questions, parse_document_ids(args.document_ids))

    print(json.dumps(result["summary"], ensure_ascii=False, indent=2))
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
