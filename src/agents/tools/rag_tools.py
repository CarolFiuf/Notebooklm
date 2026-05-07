import logging
from typing import Any, Dict, List, Optional, Tuple

from src.agents.tools.concurrency import llm_semaphore

logger = logging.getLogger(__name__)


class RAGRetrievalTool:
    """Retrieval-only adapter over the existing RAG engine."""

    def __init__(self, rag_engine: Any):
        self.rag_engine = rag_engine

    def retrieve(
        self,
        question: str,
        document_ids: Optional[List[int]],
        top_k: int = 5,
    ) -> Tuple[str, List[Dict[str, Any]]]:
        if not self.rag_engine:
            return "", []

        search_results = self.rag_engine.hybrid_retriever.search(
            query=question,
            top_k=top_k,
            document_ids=document_ids,
            use_hybrid=True,
            use_reranking=getattr(self.rag_engine, "enable_reranking", True),
        )
        if not search_results:
            return "", []

        context, sources = self.rag_engine._build_context_and_sources(search_results)
        enhanced_sources = self.rag_engine._enhance_sources_with_metadata(sources)

        for source in enhanced_sources:
            source.setdefault("source_type", "text")
            source.setdefault("content_preview", (source.get("content") or "")[:200])

        return context, enhanced_sources


class RAGAnswerTool:
    """Answer-generation adapter over the current llama.cpp service."""

    def __init__(self, rag_engine: Any):
        self.rag_engine = rag_engine

    def answer_with_context(self, question: str, context: str, route: str = "legal_qa") -> str:
        if not context.strip():
            return "Tôi chưa tìm thấy đủ thông tin trong nguồn đã chọn để trả lời câu hỏi này."

        with llm_semaphore:
            use_legal = route in {"legal_qa", "citation", "procedure", "summarize", "compare", "image_qa"}
            return self.rag_engine._generate_answer(question, context, use_legal=use_legal)

    def direct_chat(self, question: str) -> str:
        system_prompt = (
            "Bạn là trợ lý AI chuyên về pháp luật Việt Nam. "
            "Trả lời ngắn gọn, rõ ràng bằng tiếng Việt."
        )
        from src.serving.prompts.rag_prompts import format_chat_prompt
        prompt = format_chat_prompt(
            system=system_prompt,
            user=question,
            family=getattr(self.rag_engine.llm_service, "model_family", "gemma"),
        )

        with llm_semaphore:
            return self.rag_engine.llm_service.generate_response(
                prompt=prompt,
                max_tokens=getattr(self.rag_engine.llm_service, "max_tokens", 1024),
                temperature=0.7,
            )

    def save_conversation(
        self,
        session_id: Optional[str],
        question: str,
        answer: str,
        document_ids: Optional[List[int]],
        sources: List[Dict[str, Any]],
        response_time_ms: int,
    ) -> None:
        if not session_id or not self.rag_engine:
            return
        try:
            self.rag_engine._save_conversation(
                session_id=session_id,
                user_message=question,
                assistant_response=answer,
                context_documents=document_ids or [],
                sources=sources,
                response_time_ms=response_time_ms,
            )
        except Exception as exc:
            logger.warning("Could not save agent conversation: %s", exc)
