import logging
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Tuple

from config.settings import settings
from src.agents.tools.rag_tools import RAGRetrievalTool
from src.utils.database import Document, DocumentChunk, get_db_session

logger = logging.getLogger(__name__)


class ParentChildRetrievalTool:
    """Search child chunks, then fetch parent chunks for answer context."""

    def __init__(self, rag_engine: Any):
        self.rag_engine = rag_engine
        self.fallback_tool = RAGRetrievalTool(rag_engine)

    def retrieve_subqueries(
        self,
        sub_queries: List[str],
        document_ids: Optional[List[int]],
        retry_count: int = 0,
    ) -> Tuple[str, List[Dict[str, Any]], List[Dict[str, Any]]]:
        if not sub_queries:
            return "", [], []

        results: List[Dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=min(len(sub_queries), settings.AGENT_MAX_SUB_QUERIES)) as executor:
            futures = [
                executor.submit(self.retrieve_one, query, document_ids, retry_count)
                for query in sub_queries[: settings.AGENT_MAX_SUB_QUERIES]
            ]
            for future in futures:
                results.append(future.result())

        sources: List[Dict[str, Any]] = []
        context_parts: List[str] = []
        seen = set()
        for result in results:
            for source in result.get("sources", []):
                key = (
                    source.get("document_id"),
                    source.get("parent_chunk_id") or source.get("chunk_index"),
                    source.get("metadata", {}).get("article"),
                    source.get("metadata", {}).get("clause"),
                )
                if key in seen:
                    continue
                seen.add(key)
                sources.append(source)
                content = source.get("parent_content") or source.get("content") or ""
                if content:
                    context_parts.append(f"[Source {len(context_parts) + 1}] {content}")

        return "\n\n".join(context_parts), sources, results

    def retrieve_full_document(
        self,
        document_ids: List[int],
        max_chars: Optional[int] = None,
    ) -> Tuple[str, List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Load whole-document context (all parent chunks, in order) for summarization.

        Top-k semantic retrieval fetches a few scattered chunks — fine for Q&A, wrong for a
        summary (it grabs whatever matches the vague query, e.g. tables/references). This
        instead concatenates the document's parent chunks so the model sees the full text.
        Also skips the reranker entirely, so summaries are fast.
        """
        if not document_ids:
            return "", [], []
        cap = int(max_chars if max_chars is not None else getattr(settings, "SUMMARY_CONTEXT_MAX_CHARS", 120000))

        db = get_db_session()
        try:
            docs = {d.id: d for d in db.query(Document).filter(Document.id.in_(document_ids)).all()}
            sources: List[Dict[str, Any]] = []
            context_parts: List[str] = []
            used = 0
            for doc_id in document_ids:
                chunks = (
                    db.query(DocumentChunk)
                    .filter(DocumentChunk.document_id == doc_id, DocumentChunk.chunk_role == "parent")
                    .order_by(DocumentChunk.chunk_index)
                    .all()
                )
                if not chunks:  # doc has no parent/child split -> use its non-child chunks
                    chunks = (
                        db.query(DocumentChunk)
                        .filter(DocumentChunk.document_id == doc_id, DocumentChunk.chunk_role != "child")
                        .order_by(DocumentChunk.chunk_index)
                        .all()
                    )
                doc = docs.get(doc_id)
                for chunk in chunks:
                    content = (chunk.content or "").strip()
                    if not content:
                        continue
                    if used + len(content) > cap:
                        break
                    used += len(content)
                    idx = len(context_parts) + 1
                    context_parts.append(f"[Source {idx}] {content}")
                    sources.append({
                        "source_type": "text",
                        "document_id": doc_id,
                        "document_filename": doc.original_filename if doc else None,
                        "chunk_index": chunk.chunk_index,
                        "parent_chunk_id": chunk.id,
                        "content": content,
                        "parent_content": content,
                        "content_preview": content[:300],
                        "score": 1.0,
                        "metadata": {
                            "chunk_role": chunk.chunk_role,
                            "structure_path": chunk.structure_path,
                            "page_number": chunk.page_number,
                            "retrieval_method": "full_document",
                        },
                    })
            context = "\n\n".join(context_parts)
            results = [{"query": "__full_document__", "sources": sources}]
            return context, sources, results
        finally:
            db.close()

    def retrieve_one(
        self,
        query: str,
        document_ids: Optional[List[int]],
        retry_count: int = 0,
    ) -> Dict[str, Any]:
        try:
            search_results = self.rag_engine.hybrid_retriever.search(
                query=query,
                top_k=settings.AGENT_CHILD_TOP_K,
                document_ids=document_ids,
                use_hybrid=True,
                use_reranking=getattr(self.rag_engine, "enable_reranking", True),
            )
            if not search_results:
                return {"query": query, "sources": [], "context": "", "retry_count": retry_count}

            sources = self._hydrate_parent_sources(search_results)
            if not sources:
                context, fallback_sources = self.fallback_tool.retrieve(query, document_ids, settings.AGENT_PARENT_TOP_K)
                return {"query": query, "sources": fallback_sources, "context": context, "retry_count": retry_count}

            context = "\n\n".join(
                f"[Source {idx + 1}] {source.get('parent_content') or source.get('content') or ''}"
                for idx, source in enumerate(sources[: settings.AGENT_PARENT_TOP_K])
            )
            return {"query": query, "sources": sources[: settings.AGENT_PARENT_TOP_K], "context": context, "retry_count": retry_count}
        except Exception as exc:
            logger.warning("Parent-child retrieval failed for %s: %s", query, exc)
            context, fallback_sources = self.fallback_tool.retrieve(query, document_ids, settings.AGENT_PARENT_TOP_K)
            return {"query": query, "sources": fallback_sources, "context": context, "retry_count": retry_count, "error": str(exc)}

    def _hydrate_parent_sources(self, search_results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        db = get_db_session()
        try:
            doc_ids = {result.get("document_id") for result in search_results if result.get("document_id") is not None}
            chunk_indices_by_doc: Dict[int, List[int]] = {}
            for result in search_results:
                doc_id = result.get("document_id")
                chunk_index = result.get("chunk_index")
                if doc_id is not None and chunk_index is not None:
                    chunk_indices_by_doc.setdefault(int(doc_id), []).append(int(chunk_index))

            chunk_lookup: Dict[tuple, DocumentChunk] = {}
            for doc_id, indices in chunk_indices_by_doc.items():
                chunks = db.query(DocumentChunk).filter(
                    DocumentChunk.document_id == doc_id,
                    DocumentChunk.chunk_index.in_(indices)
                ).all()
                for chunk in chunks:
                    chunk_lookup[(chunk.document_id, chunk.chunk_index)] = chunk

            parent_ids = {
                chunk.parent_chunk_id
                for chunk in chunk_lookup.values()
                if getattr(chunk, "parent_chunk_id", None)
            }
            parents = {}
            if parent_ids:
                for parent in db.query(DocumentChunk).filter(DocumentChunk.id.in_(parent_ids)).all():
                    parents[parent.id] = parent

            documents = {}
            if doc_ids:
                for doc in db.query(Document).filter(Document.id.in_(list(doc_ids))).all():
                    documents[doc.id] = doc

            sources: List[Dict[str, Any]] = []
            for result in search_results:
                doc_id = result.get("document_id")
                chunk_index = result.get("chunk_index")
                child = chunk_lookup.get((doc_id, chunk_index))
                if not child:
                    continue
                metadata = child.chunk_metadata or result.get("metadata", {}) or {}
                parent = parents.get(child.parent_chunk_id) if child.parent_chunk_id else None
                doc = documents.get(doc_id)
                parent_content = parent.content if parent else child.content
                source = {
                    "source_type": "text",
                    "document_id": doc_id,
                    "document_filename": doc.original_filename if doc else None,
                    "chunk_index": chunk_index,
                    "parent_chunk_id": child.parent_chunk_id,
                    "content": child.content,
                    "parent_content": parent_content,
                    "content_preview": parent_content[:300],
                    "score": float(result.get("score", 0.0)),
                    "metadata": {
                        **metadata,
                        "chunk_role": child.chunk_role,
                        "structure_path": child.structure_path,
                        "page_number": child.page_number,
                        "retrieval_method": result.get("retrieval_method"),
                    },
                }
                sources.append(source)

            return sources
        finally:
            db.close()
