"""
Hybrid retriever — thin wrapper over Qdrant native hybrid + cross-encoder rerank.

Pipeline: embed query (BGE-M3 dense+sparse) → Qdrant RRF fusion → rerank → top_k.
The old in-memory BM25 / LangChain EnsembleRetriever are gone (Qdrant does fusion).
"""
import logging
from typing import Any, Dict, List, Optional

from config.settings import settings

logger = logging.getLogger(__name__)

_reranker = None


def get_reranker():
    """Lazy-load the cross-encoder reranker singleton."""
    global _reranker
    if _reranker is None:
        try:
            from src.rag.reranker import RerankerService
            _reranker = RerankerService()
            logger.info("Reranker loaded for hybrid retriever")
        except Exception as e:
            logger.warning("Could not load reranker: %s", e)
            _reranker = False
    return _reranker or None


class HybridRetriever:
    def __init__(self, embedding_service: Any, vector_store: Any, enable_reranking: bool = True):
        self.embedding_service = embedding_service
        self.vector_store = vector_store
        self.enable_reranking = enable_reranking
        self._reranker = get_reranker() if enable_reranking else None
        self.metrics = {"total_searches": 0, "reranked_searches": 0}
        logger.info("HybridRetriever initialized (Qdrant hybrid, reranking=%s)",
                    bool(self._reranker))

    def search(
        self,
        query: str,
        top_k: int = 5,
        document_ids: Optional[List[int]] = None,
        use_hybrid: bool = True,           # kept for call-site compatibility (always hybrid)
        use_reranking: Optional[bool] = None,
    ) -> List[Dict[str, Any]]:
        try:
            self.metrics["total_searches"] += 1
            should_rerank = (use_reranking if use_reranking is not None else self.enable_reranking) and bool(self._reranker)
            # Cap the rerank candidate pool: the CPU cross-encoder is ~2s/doc, so fewer = faster.
            fetch_k = min(top_k * 3, settings.RERANK_CANDIDATES_MAX) if should_rerank else top_k

            q = self.embedding_service.encode_query(query)
            results = self.vector_store.hybrid_search(
                query_dense=q["dense"],
                query_sparse=q["sparse"],
                top_k=fetch_k,
                document_ids=document_ids,
            )
            for r in results:
                r["retrieval_method"] = "hybrid"

            if should_rerank and results:
                results = self._reranker.rerank(query=query, documents=results, top_k=top_k, return_scores=True)
                for r in results:
                    r["retrieval_method"] = "hybrid+rerank"
                self.metrics["reranked_searches"] += 1
            else:
                results = results[:top_k]
            return results
        except Exception as e:
            logger.error("Error in hybrid search: %s", e)
            return []

    def get_model_info(self) -> Dict[str, Any]:
        info = {
            "type": "qdrant_hybrid",
            "reranking_enabled": self.enable_reranking and self._reranker is not None,
            "metrics": self.metrics,
        }
        if self._reranker:
            info["reranker"] = self._reranker.get_model_info()
        return info
