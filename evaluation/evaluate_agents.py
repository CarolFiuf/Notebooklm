"""
Evaluate the multi-agent orchestrator (and its retrieval layer) with DETERMINISTIC
ground-truth checks, so scores reflect real correctness — not the system's self-report.

Two modes:
  retrieval : fast gate. Runs only hybrid_retriever.search (no LLM generation), scores
              retrieval_hit against expected_keywords. Runnable as a routine regression gate.
  full      : runs the whole agent graph (planner -> retrieve -> answer -> verify). Adds
              route/gating/grounded/cost-per-task. Slow when the answer LLM is on CPU.

Usage:
    # fast retrieval gate on the bundled dataset
    python -m evaluation.evaluate_agents --dataset evaluation/datasets/rag_survey_eval.json --mode retrieval
    # full agentic eval
    python -m evaluation.evaluate_agents --dataset evaluation/datasets/rag_survey_eval.json --mode full
    # single ad-hoc question (full mode)
    python -m evaluation.evaluate_agents --question "What is Naive RAG?" --mode full
"""
import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.rag.rag_engine import RAGEngine

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def _kw_hit(text: str, keywords: List[str]) -> Optional[bool]:
    """True if ANY expected keyword appears in text (case-insensitive).

    Returns None when a case declares no keywords, so it is excluded from the rate
    rather than counted as a pass/fail.
    """
    if not keywords:
        return None
    low = (text or "").lower()
    return any(kw.lower() in low for kw in keywords)


def _rate(values: List[Optional[bool]]) -> Optional[float]:
    scored = [v for v in values if v is not None]
    if not scored:
        return None
    return sum(1 for v in scored if v) / len(scored)


def _build_retriever(enable_reranking: bool = True):
    """Lightweight retriever (embedding + vector store + reranker) WITHOUT loading the
    answer LLM, so the retrieval gate stays fast and low-memory."""
    from src.rag.embedding_service import EmbeddingService
    from src.rag.vector_store import QdrantVectorStore
    from src.rag.retrievers.hybrid_retriever import HybridRetriever

    return HybridRetriever(EmbeddingService(), QdrantVectorStore(), enable_reranking=enable_reranking)


def run_retrieval_eval(cases: List[Dict[str, Any]], top_k: int) -> Dict[str, Any]:
    """Fast gate: retrieval quality only, no answer generation."""
    retriever = _build_retriever(enable_reranking=True)
    rows = []
    for case in cases:
        q = case["question"]
        # Chit-chat cases have nothing to retrieve; skip them in retrieval mode.
        if case.get("should_retrieve") is False:
            continue
        t0 = time.time()
        results = retriever.search(
            query=q, top_k=top_k, use_hybrid=True, use_reranking=True
        )
        latency_ms = (time.time() - t0) * 1000
        joined = "\n".join((r.get("content") or r.get("parent_content") or "") for r in results)
        rows.append({
            "id": case.get("id"),
            "question": q,
            "category": case.get("category"),
            "source_count": len(results),
            "retrieval_hit": _kw_hit(joined, case.get("expected_keywords") or []),
            "top_score": round(float(results[0].get("score", 0.0)), 4) if results else 0.0,
            "latency_ms": round(latency_ms, 1),
        })

    total = len(rows) or 1
    return {
        "mode": "retrieval",
        "summary": {
            "total_cases": len(rows),
            "retrieval_hit_rate": _rate([r["retrieval_hit"] for r in rows]),
            "source_coverage_rate": sum(1 for r in rows if r["source_count"] > 0) / total,
            "avg_latency_ms": sum(r["latency_ms"] for r in rows) / total,
        },
        "rows": rows,
    }


def _eval_one_case(
    orchestrator: Any,
    case: Dict[str, Any],
    document_ids: Optional[List[int]],
    top_k: int,
) -> Dict[str, Any]:
    """Run one case through the agent and score it deterministically. Also carries the raw
    answer + joined sources so the (optional) RAGAS judge can consume them downstream."""
    q = case["question"]
    logger.info("Evaluating: %s", q[:80])
    resp = orchestrator.invoke({
        "question": q,
        "document_ids": document_ids,
        "top_k": top_k,
        "session_id": "agent_eval",
    })
    sources = resp.get("sources", [])
    verification = resp.get("verification", {})
    retrieved = len(sources) > 0
    contexts = [
        (s.get("parent_content") or s.get("content") or s.get("content_preview") or "") for s in sources
    ]
    joined_sources = "\n".join(contexts)

    expected_route = case.get("expected_route")
    should_retrieve = case.get("should_retrieve")
    return {
        "id": case.get("id"),
        "question": q,
        "category": case.get("category"),
        "route": resp.get("route"),
        "route_match": (resp.get("route") == expected_route) if expected_route else None,
        "should_retrieve": should_retrieve,
        "gating_correct": (retrieved == should_retrieve) if should_retrieve is not None else None,
        "source_count": len(sources),
        "grounded": verification.get("grounded"),
        "retrieval_hit": _kw_hit(joined_sources, case.get("expected_keywords") or []),
        "answer_keyword_hit": _kw_hit(resp.get("answer", ""), case.get("expected_keywords") or []),
        "retry_count": resp.get("retry_count", 0),
        "verify_count": resp.get("verify_count", 0),
        "sub_query_count": len(resp.get("sub_queries", [])),
        "response_time_ms": resp.get("response_time_ms", 0),
        # Carried for the RAGAS judge (not part of deterministic scoring):
        "answer": resp.get("answer", ""),
        "contexts": contexts,
        "ground_truth": case.get("ground_truth") or case.get("expected_answer"),
    }


def _summarize_rows(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    total = len(rows) or 1
    return {
        "mode": "full",
        "summary": {
            "total_cases": len(rows),
            "gating_accuracy": _rate([r["gating_correct"] for r in rows]),
            "route_match_rate": _rate([r["route_match"] for r in rows]),
            "grounded_rate": _rate([r["grounded"] for r in rows]),
            "retrieval_hit_rate": _rate([r["retrieval_hit"] for r in rows]),
            "answer_keyword_hit_rate": _rate([r["answer_keyword_hit"] for r in rows]),
            "revision_rate": sum(1 for r in rows if (r["verify_count"] or 0) > 0) / total,
            "avg_cost_per_task_ms": sum(r["response_time_ms"] for r in rows) / total,
        },
        "rows": rows,
    }


def run_agent_eval(
    cases: List[Dict[str, Any]],
    document_ids: Optional[List[int]],
    top_k: int,
) -> Dict[str, Any]:
    """Full agentic eval: route, gating, grounding, cost-per-task."""
    from src.agents.orchestrator import initialize_agent_system

    rag_engine = RAGEngine(enable_reranking=True)
    orchestrator = initialize_agent_system(rag_engine)

    rows = [_eval_one_case(orchestrator, case, document_ids, top_k) for case in cases]
    return _summarize_rows(rows)


def _push_dataset(client: Any, dataset_name: str, cases: List[Dict[str, Any]]) -> None:
    """Create the Langfuse dataset + items (idempotent — safe to re-run)."""
    try:
        client.create_dataset(name=dataset_name)
    except Exception:
        pass  # already exists
    for case in cases:
        try:
            client.create_dataset_item(
                dataset_name=dataset_name,
                input={"question": case.get("question")},
                expected_output=case.get("ground_truth") or case.get("expected_answer"),
                metadata={
                    "id": case.get("id"),
                    "expected_route": case.get("expected_route"),
                    "should_retrieve": case.get("should_retrieve"),
                    "expected_keywords": case.get("expected_keywords"),
                },
            )
        except Exception as exc:
            logger.debug("dataset item upsert skipped: %s", exc)


def _deterministic_scores(row: Dict[str, Any]) -> Dict[str, float]:
    """Numeric scores from a row that cost NO LLM calls."""
    scores: Dict[str, float] = {}
    for key in ("route_match", "gating_correct", "retrieval_hit", "answer_keyword_hit", "grounded"):
        val = row.get(key)
        if val is not None:
            scores[key] = 1.0 if val else 0.0
    scores["response_time_ms"] = float(row.get("response_time_ms", 0) or 0)
    return scores


def run_langfuse_experiment(
    cases: List[Dict[str, Any]],
    document_ids: Optional[List[int]],
    top_k: int,
    dataset_name: str,
    run_name: str,
    judge: bool,
) -> Dict[str, Any]:
    """Run the agent over a Langfuse dataset: each case is linked to a dataset-run so traces,
    per-node spans, token/cost, and scores land in Langfuse. `--judge` adds RAGAS metrics
    (faithfulness/relevancy/precision via the Gemini judge) as scores. No FPT dependency."""
    from src.agents.orchestrator import initialize_agent_system
    from src.observability import get_langfuse, flush

    client = get_langfuse()
    if client is None:
        raise RuntimeError(
            "Langfuse is not enabled/configured. Set LANGFUSE_ENABLED=true + LANGFUSE_PUBLIC_KEY/SECRET_KEY."
        )

    rag_engine = RAGEngine(enable_reranking=True)
    orchestrator = initialize_agent_system(rag_engine)

    _push_dataset(client, dataset_name, cases)
    dataset = client.get_dataset(dataset_name)

    rows: List[Dict[str, Any]] = []
    # Map dataset items back to our cases by question text (items were just upserted).
    by_question = {c.get("question"): c for c in cases}
    for item in dataset.items:
        question = (item.input or {}).get("question") if isinstance(item.input, dict) else None
        case = by_question.get(question)
        if case is None:
            continue
        # Running invoke INSIDE item.run() links the resulting trace to this dataset run.
        with item.run(run_name=run_name) as root:
            row = _eval_one_case(orchestrator, case, document_ids, top_k)
            rows.append(row)
            trace_id = getattr(root, "trace_id", None)
            for name, value in _deterministic_scores(row).items():
                try:
                    client.create_score(name=name, value=value, trace_id=trace_id)
                except Exception as exc:
                    logger.debug("score push skipped (%s): %s", name, exc)
            row["_trace_id"] = trace_id

    if judge:
        _judge_and_score(client, rows)

    flush()
    result = _summarize_rows([{k: v for k, v in r.items() if not k.startswith("_")} for r in rows])
    result["langfuse"] = {"dataset": dataset_name, "run_name": run_name, "judged": judge}
    return result


def _judge_and_score(client: Any, rows: List[Dict[str, Any]]) -> None:
    """RAGAS judge over collected rows (reuses evaluation.evaluate_rag), pushing per-run
    metric scores into Langfuse. Judge LLM = settings.EVAL_LLM_PROVIDER (default 'gemini')."""
    from config.settings import settings
    from evaluation.evaluate_rag import evaluate_with_ragas

    eval_data = [
        {
            "question": r["question"],
            "answer": r.get("answer", ""),
            "contexts": r.get("contexts") or [],
            **({"ground_truth": r["ground_truth"]} if r.get("ground_truth") else {}),
        }
        for r in rows
        if (r.get("contexts") and r.get("answer"))
    ]
    if not eval_data:
        logger.warning("Judge skipped: no rows with both answer and contexts.")
        return

    logger.info("Running RAGAS judge (provider=%s) over %d rows...", settings.EVAL_LLM_PROVIDER, len(eval_data))
    scores = evaluate_with_ragas(eval_data, llm_provider=settings.EVAL_LLM_PROVIDER)
    if not scores:
        logger.warning("RAGAS returned no scores (judge LLM unavailable?).")
        return
    # RAGAS returns aggregate metrics; attach them to every trace in this run for visibility.
    for r in rows:
        trace_id = r.get("_trace_id")
        if not trace_id:
            continue
        for metric, value in scores.items():
            try:
                client.create_score(name=f"ragas_{metric}", value=float(value), trace_id=trace_id)
            except Exception as exc:
                logger.debug("ragas score push skipped (%s): %s", metric, exc)
    logger.info("RAGAS scores: %s", scores)


def load_cases(dataset: Optional[str], single_question: Optional[str]) -> List[Dict[str, Any]]:
    if single_question:
        return [{"id": 0, "question": single_question, "should_retrieve": True}]
    if not dataset:
        raise ValueError("Provide --dataset or --question")
    data = json.loads(Path(dataset).read_text(encoding="utf-8"))
    if isinstance(data, dict) and "test_cases" in data:
        return data["test_cases"]
    if isinstance(data, list):
        return [item if isinstance(item, dict) else {"question": str(item)} for item in data]
    raise ValueError(f"Unsupported dataset format: {dataset}")


def parse_document_ids(value: Optional[str]) -> Optional[List[int]]:
    if not value:
        return None
    return [int(part.strip()) for part in value.split(",") if part.strip()]


def main():
    parser = argparse.ArgumentParser(description="Deterministic eval for the NotebookLM agent + retrieval")
    parser.add_argument("--dataset", help="JSON dataset with test_cases")
    parser.add_argument("--question", help="Single ad-hoc question")
    parser.add_argument("--mode", choices=["retrieval", "full"], default="retrieval")
    parser.add_argument("--document-ids", help="Comma-separated document IDs")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--output", help="Optional JSON output file")
    parser.add_argument("--langfuse", action="store_true",
                        help="Full mode: run as a Langfuse dataset experiment (traces + deterministic scores)")
    parser.add_argument("--judge", action="store_true",
                        help="With --langfuse: also compute RAGAS metrics (faithfulness/relevancy) via the Gemini judge")
    parser.add_argument("--dataset-name", default="rag_survey_eval",
                        help="Langfuse dataset name to upsert/run against")
    parser.add_argument("--run-name", help="Langfuse dataset run name (default: timestamp)")
    args = parser.parse_args()

    cases = load_cases(args.dataset, args.question)

    if args.langfuse:
        run_name = args.run_name or f"agent-eval-{int(time.time())}"
        result = run_langfuse_experiment(
            cases, parse_document_ids(args.document_ids), args.top_k,
            dataset_name=args.dataset_name, run_name=run_name, judge=args.judge,
        )
    elif args.mode == "retrieval":
        result = run_retrieval_eval(cases, args.top_k)
    else:
        result = run_agent_eval(cases, parse_document_ids(args.document_ids), args.top_k)

    print(json.dumps(result["summary"], ensure_ascii=False, indent=2))
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
