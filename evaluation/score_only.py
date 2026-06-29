#!/usr/bin/env python3
"""Re-run Ragas scoring on existing rag_outputs_*.json (skips expensive RAG step).

Usage:
    docker exec -w /app notebooklm-app python evaluation/score_only.py <rag_outputs.json>
"""
import json
import logging
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
log = logging.getLogger("score_only")


def main():
    if len(sys.argv) < 2:
        print("Usage: score_only.py <rag_outputs.json>")
        sys.exit(1)
    path = Path(sys.argv[1])
    rows = json.loads(path.read_text(encoding="utf-8"))
    log.info("Loaded %d rows from %s", len(rows), path)

    from datasets import Dataset
    from langchain_openai import ChatOpenAI, OpenAIEmbeddings
    from ragas import evaluate as ragas_evaluate
    from ragas.metrics import (faithfulness, answer_relevancy,
                               context_precision, context_recall)
    from ragas.llms import LangchainLLMWrapper
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.run_config import RunConfig
    from config.settings import settings

    ds = Dataset.from_list(rows)
    llm = ChatOpenAI(model=settings.EVAL_LLM_MODEL,
                     api_key=settings.EVAL_LLM_API_KEY,
                     base_url=settings.EVAL_LLM_BASE_URL,
                     temperature=0.1, max_retries=8, request_timeout=300)
    emb = OpenAIEmbeddings(model=settings.EVAL_EMBEDDING_MODEL,
                           api_key=settings.EVAL_EMBEDDING_API_KEY,
                           base_url=settings.EVAL_EMBEDDING_BASE_URL)
    metrics = [faithfulness, answer_relevancy, context_precision, context_recall]
    rc = RunConfig(timeout=600, max_retries=8, max_wait=120, max_workers=4)
    log.info("Running Ragas evaluate (timeout=600s) ...")
    result = ragas_evaluate(ds,
                            metrics=metrics,
                            llm=LangchainLLMWrapper(llm),
                            embeddings=LangchainEmbeddingsWrapper(emb),
                            run_config=rc)

    df = result.to_pandas()
    log.info("Per-row scores:\n%s", df.to_string())

    scores = {}
    for col in df.columns:
        if col in ("user_input", "response", "retrieved_contexts", "reference"):
            continue
        series = df[col].dropna()
        if len(series) > 0:
            scores[col] = float(series.mean())

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = path.parent
    summary = {
        "timestamp": ts,
        "source": str(path),
        "n_samples": len(rows),
        "metrics_mean": scores,
        "total_tokens": getattr(result, "total_tokens", None) and str(result.total_tokens),
        "total_cost": getattr(result, "total_cost", None),
    }
    out = out_dir / f"score_only_{ts}.json"
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    df_path = out_dir / f"score_only_{ts}.csv"
    df.to_csv(df_path, index=False)

    print("\n" + "=" * 70)
    print("RAGAS SCORES (mean across {} samples)".format(len(rows)))
    print("=" * 70)
    for k, v in scores.items():
        print(f"  {k:25s} {v:.4f}")
    print("=" * 70)
    print(f"Summary: {out}")
    print(f"Per-row CSV: {df_path}")


if __name__ == "__main__":
    main()
