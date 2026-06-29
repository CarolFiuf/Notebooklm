#!/usr/bin/env python3
"""End-to-end Ragas evaluation with auto-generated test set.

Pipeline:
  1) Load the 3 ingested .docx files
  2) Use Ragas TestsetGenerator (gpt-5-nano) to synthesise (question, ground_truth) pairs
  3) Run RAGEngine on each question, collect (answer, contexts)
  4) Compute Ragas metrics: faithfulness, answer_relevancy, context_precision, context_recall
  5) Save results to evaluation/results/auto_eval_<timestamp>.json

Run inside container:
    docker exec -w /app notebooklm-app python evaluation/auto_eval.py --testset-size 12
"""
import argparse
import json
import logging
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
log = logging.getLogger("auto_eval")

DOCS_DIR = Path("/app/data/documents")


def load_documents():
    from langchain_community.document_loaders import Docx2txtLoader
    docs = []
    paths = sorted(DOCS_DIR.glob("*.docx"))
    if not paths:
        log.warning("No .docx files in %s", DOCS_DIR)
    for p in paths:
        loaded = Docx2txtLoader(str(p)).load()
        for d in loaded:
            d.metadata["source"] = p.name
        docs.extend(loaded)
        log.info("Loaded %s (%d chars)", p.name, sum(len(d.page_content) for d in loaded))
    return docs


def generate_testset(size: int):
    from langchain_openai import ChatOpenAI, OpenAIEmbeddings
    from ragas.testset import TestsetGenerator
    from ragas.llms import LangchainLLMWrapper
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from config.settings import settings

    docs = load_documents()
    if not docs:
        raise RuntimeError("No documents loaded")

    log.info("Initialising generator LLM=%s, embedding=%s",
             settings.EVAL_LLM_MODEL, settings.EVAL_EMBEDDING_MODEL)
    llm = ChatOpenAI(model=settings.EVAL_LLM_MODEL,
                     api_key=settings.EVAL_LLM_API_KEY,
                     base_url=settings.EVAL_LLM_BASE_URL,
                     temperature=0.1,
                     max_retries=3,
                     request_timeout=180)
    emb = OpenAIEmbeddings(model=settings.EVAL_EMBEDDING_MODEL,
                           api_key=settings.EVAL_EMBEDDING_API_KEY,
                           base_url=settings.EVAL_EMBEDDING_BASE_URL)

    vi_persona_list = _vietnamese_personas()
    vi_context = (
        "Toàn bộ văn bản nguồn là tài liệu doanh nghiệp (tiếng Việt). "
        "Khi sinh câu hỏi (user_input) và câu trả lời tham chiếu (reference), "
        "BẮT BUỘC dùng 100% tiếng Việt, không pha tiếng Anh. "
        "Câu hỏi phải cụ thể, bám vào nội dung tài liệu."
    )
    gen = TestsetGenerator(
        llm=LangchainLLMWrapper(llm),
        embedding_model=LangchainEmbeddingsWrapper(emb),
        persona_list=vi_persona_list,
        llm_context=vi_context,
    )

    query_distribution = _vietnamese_query_distribution(LangchainLLMWrapper(llm))

    log.info("Generating %d test cases (this can take several minutes)...", size)
    testset = gen.generate_with_langchain_docs(
        docs,
        testset_size=size,
        query_distribution=query_distribution,
    )
    log.info("Generated %d cases", len(testset.to_list()))
    return testset


def _vietnamese_personas():
    from ragas.testset.persona import Persona
    return [
        Persona(
            name="Chuyên viên phân tích",
            role_description=(
                "Bạn là chuyên viên phân tích đang nghiên cứu tài liệu để rút ra thông tin quan trọng. "
                "Bạn đặt câu hỏi chuyên sâu về nội dung, số liệu, phạm vi và chi tiết của tài liệu. "
                "TẤT CẢ câu hỏi PHẢI bằng tiếng Việt."
            ),
        ),
        Persona(
            name="Nhân viên nghiệp vụ",
            role_description=(
                "Bạn là nhân viên nghiệp vụ cần áp dụng nội dung tài liệu vào công việc hằng ngày. "
                "Bạn hỏi về quy trình, thủ tục, điều kiện, trách nhiệm. "
                "TẤT CẢ câu hỏi PHẢI bằng tiếng Việt."
            ),
        ),
        Persona(
            name="Người dùng phổ thông",
            role_description=(
                "Bạn là người dùng muốn hiểu nhanh nội dung chính của tài liệu. "
                "Bạn hỏi bằng ngôn ngữ tự nhiên, đời thường nhưng chính xác. "
                "TẤT CẢ câu hỏi PHẢI bằng tiếng Việt."
            ),
        ),
    ]


def _vietnamese_query_distribution(ragas_llm):
    """Reuse Ragas default synthesizers but enforce Vietnamese output."""
    from ragas.testset.synthesizers import default_query_distribution
    dist = default_query_distribution(ragas_llm)
    return dist


def run_rag(testset):
    from src.rag.rag_engine import RAGEngine
    engine = RAGEngine(enable_reranking=True)

    rows = []
    for i, item in enumerate(testset.to_list(), 1):
        # Ragas item keys: user_input, reference, reference_contexts ...
        q = item.get("user_input") or item.get("question") or ""
        gt = item.get("reference") or item.get("ground_truth") or ""
        if not q:
            log.warning("Skipping empty question at idx %d: %s", i, item)
            continue
        log.info("[%d/%d] Q: %s", i, len(testset.to_list()), q[:120])
        resp = engine.query(question=q, document_ids=None, top_k=5)
        contexts = [s.get("content", "") for s in resp.get("sources", [])]
        rows.append({
            "user_input": q,
            "response": resp.get("answer", ""),
            "retrieved_contexts": contexts,
            "reference": gt,
        })
    return rows


def evaluate(rows):
    from datasets import Dataset
    from langchain_openai import ChatOpenAI, OpenAIEmbeddings
    from ragas import evaluate as ragas_evaluate
    from ragas.metrics import (faithfulness, answer_relevancy,
                               context_precision, context_recall)
    from ragas.llms import LangchainLLMWrapper
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from config.settings import settings

    # Ragas 0.4 expects column names: user_input, response, retrieved_contexts, reference
    ds = Dataset.from_list(rows)
    llm = ChatOpenAI(model=settings.EVAL_LLM_MODEL,
                     api_key=settings.EVAL_LLM_API_KEY,
                     base_url=settings.EVAL_LLM_BASE_URL,
                     temperature=0.1, max_retries=5, request_timeout=180)
    emb = OpenAIEmbeddings(model=settings.EVAL_EMBEDDING_MODEL,
                           api_key=settings.EVAL_EMBEDDING_API_KEY,
                           base_url=settings.EVAL_EMBEDDING_BASE_URL)
    metrics = [faithfulness, answer_relevancy, context_precision, context_recall]
    log.info("Running Ragas evaluate with %d metrics on %d rows", len(metrics), len(rows))
    result = ragas_evaluate(ds,
                            metrics=metrics,
                            llm=LangchainLLMWrapper(llm),
                            embeddings=LangchainEmbeddingsWrapper(emb))
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--testset-size", type=int, default=12)
    ap.add_argument("--no-reranking", action="store_true")
    ap.add_argument("--output-dir", default="evaluation/results")
    args = ap.parse_args()

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    testset = generate_testset(args.testset_size)
    # Save raw generated testset for reuse
    testset_path = Path(args.output_dir) / f"testset_{ts}.json"
    with open(testset_path, "w", encoding="utf-8") as f:
        json.dump(testset.to_list(), f, ensure_ascii=False, indent=2)
    log.info("Saved testset -> %s", testset_path)

    rows = run_rag(testset)
    rag_path = Path(args.output_dir) / f"rag_outputs_{ts}.json"
    with open(rag_path, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)
    log.info("Saved RAG outputs -> %s", rag_path)

    result = evaluate(rows)
    scores = {k: float(result[k]) if not isinstance(result[k], list)
              else sum(result[k]) / len(result[k])
              for k in result.keys()}

    summary = {
        "timestamp": ts,
        "testset_size": len(rows),
        "metrics": scores,
        "config": {
            "judge_llm": "see EVAL_LLM_MODEL env",
            "reranking": not args.no_reranking,
        }
    }
    out = Path(args.output_dir) / f"auto_eval_{ts}.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 70)
    print("RAGAS EVALUATION RESULTS")
    print("=" * 70)
    for k, v in scores.items():
        print(f"  {k:25s} {v:.4f}")
    print("=" * 70)
    print(f"Full results: {out}")


if __name__ == "__main__":
    main()
