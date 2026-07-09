import logging
from typing import Dict, Any, List, Optional, Tuple
import time
from cachetools import TTLCache

from config.settings import settings
from src.rag.embedding_service import EmbeddingService
from src.rag.vector_store import QdrantVectorStore
from src.rag.retrievers.hybrid_retriever import HybridRetriever
from src.serving.llm_service import LlamaCppService
from src.serving.prompts.rag_prompts import (
    rag_chat_prompt,
    summary_prompt,
    RAG_SYSTEM_PROMPT,
    RAG_USER_PROMPT,
    format_chat_prompt,
)
from src.utils.database import get_db_session, Document, Conversation

logger = logging.getLogger(__name__)

class RAGEngine:
    """Main Retrieval-Augmented Generation Engine with llama.cpp."""

    def __init__(self, enable_reranking: bool = True):
        try:
            logger.info("Initializing RAG Engine components...")

            self.embedding_service = EmbeddingService()
            self.vector_store = QdrantVectorStore()
            self.llm_service = LlamaCppService()
            # Lazily-built Gemini adapter for answer synthesis (see LLM_ANSWER_PROVIDER).
            self._gemini_answer_tool_cached = None

            # Hybrid retriever: Qdrant dense+sparse RRF → rerank
            self.hybrid_retriever = HybridRetriever(
                embedding_service=self.embedding_service,
                vector_store=self.vector_store,
                enable_reranking=enable_reranking,
            )

            # RAG parameters
            self.default_top_k = settings.TOP_K_RESULTS
            self.enable_reranking = enable_reranking

            # ✅ FIX: Add caching to prevent redundant operations
            # Query embedding cache (TTL: 1 hour, max 10000 entries)
            self._query_embedding_cache = TTLCache(maxsize=10000, ttl=3600)
            # Document metadata cache (TTL: 5 minutes, max 5000 entries)
            self._doc_metadata_cache = TTLCache(maxsize=5000, ttl=300)

            logger.info("RAG Engine with llama.cpp initialized successfully")
            logger.info(f"Reranking: {enable_reranking}")
            logger.info(f"Caches: query_embedding(10k,1h), doc_metadata(5k,5m)")

        except Exception as e:
            logger.error(f"Error initializing RAG Engine: {e}")
            raise
    
    def query(
        self,
        question: str,
        document_ids: Optional[List[int]] = None,
        top_k: int = 5,
        session_id: Optional[str] = None,
        db: Optional[Any] = None  # ✅ FIX: Accept optional DB session
    ) -> Dict[str, Any]:
        """
        Process user query using RAG pipeline with llama.cpp

        ✅ FIXED: Session reuse to prevent connection pool exhaustion
        """
        # ✅ FIX: Manage DB session properly
        should_close_db = False
        if db is None:
            db = get_db_session()
            should_close_db = True

        try:
            start_time = time.time()
            logger.info(f"Processing RAG query: {question[:100]}...")

            # Step 1 & 2: Retrieve using Hybrid Search + Reranking
            # This combines semantic search, BM25, and cross-encoder reranking
            logger.debug(f"Performing hybrid search with reranking (top_k={top_k})...")
            search_results = self.hybrid_retriever.search(
                query=question,
                top_k=top_k,
                document_ids=document_ids,
                use_hybrid=True,
                use_reranking=self.enable_reranking
            )

            if not search_results:
                return self._create_empty_response(
                    "I couldn't find any relevant information to answer your question.",
                    session_id, time.time() - start_time
                )

            # Step 3: Build context from retrieved chunks
            logger.debug("Building context from retrieved chunks...")
            context, sources = self._build_context_and_sources(search_results)

            # Context usage (for telemetry). Token-budget truncation happens in
            # _build_context_and_sources and again (defensively) in _generate_answer.
            context_usage = self.llm_service.get_context_window_usage(
                self._build_full_prompt(question, context)
            )
            if context_usage['usage_percentage'] > 90:
                logger.warning(f"Context window usage high: {context_usage['usage_percentage']:.1f}%")

            # Step 4: Generate response using llama.cpp
            logger.debug("Generating response with llama.cpp...")
            answer = self._generate_answer(question, context)

            # Step 5: Enhance sources with document metadata - REUSE db session
            enhanced_sources = self._enhance_sources_with_metadata(sources, db=db)

            response_time_ms = int((time.time() - start_time) * 1000)

            result = {
                'answer': answer,
                'sources': enhanced_sources,
                'total_sources': len(search_results),
                'response_time_ms': response_time_ms,
                'session_id': session_id or 'anonymous',
                'context_usage': context_usage
            }

            # Save conversation to database - REUSE db session
            if session_id:
                self._save_conversation(
                    session_id, question, answer,
                    document_ids or [], enhanced_sources, response_time_ms,
                    db=db
                )

            logger.info(f"RAG query completed in {response_time_ms}ms using llama.cpp")
            return result

        except Exception as e:
            logger.error(f"Error processing RAG query: {e}")
            if should_close_db and db:
                db.rollback()
            return self._create_error_response(str(e), session_id)
        finally:
            # ✅ FIX: Only close if we created the session
            if should_close_db and db:
                db.close()
    
    def _build_full_prompt(self, question: str, context: str) -> str:
        """Build full prompt for context length estimation using LangChain template"""
        return rag_chat_prompt.format(context=context, question=question)
    
    def _context_token_budget(self) -> int:
        """Tokens available for retrieved context within the model window."""
        reserve = int(getattr(self.llm_service, "max_tokens", settings.LLM_MAX_TOKENS) or 1024) + 512
        return max(512, int(self.llm_service.context_length) - reserve)

    def _build_context_and_sources(self, search_results: List[Dict[str, Any]]) -> Tuple[str, List[Dict[str, Any]]]:
        """Build context (token-budgeted) and sources from retrieval results.

        Prefers parent_content (parent-child small-to-big) when present, else content.
        """
        context_parts = []
        sources = []
        budget = self._context_token_budget()
        used = 0

        for i, result in enumerate(search_results):
            sources.append({
                'document_id': result.get('document_id'),
                'chunk_index': result.get('chunk_index'),
                'content': result.get('content', ''),
                'score': result.get('score'),
                'page_number': result.get('page_number'),
                'structure_path': result.get('structure_path'),
                'metadata': result.get('metadata', {}),
            })

            chunk_text = result.get('parent_content') or result.get('content', '')
            source_text = f"[Source {i+1}] {chunk_text}"
            tok = self.llm_service.get_exact_token_count(source_text)
            if used + tok > budget:
                break
            context_parts.append(source_text)
            used += tok

        return "\n\n".join(context_parts), sources
    
    def _answer_provider(self) -> str:
        return str(getattr(settings, "LLM_ANSWER_PROVIDER", "gemma") or "gemma").strip().lower()

    @property
    def _gemini_answer_tool(self):
        """Lazily built Gemini text adapter (shares GeminiTextTool with the agent nodes)."""
        if self._gemini_answer_tool_cached is None:
            from src.agents.tools.gemini_text import GeminiTextTool
            self._gemini_answer_tool_cached = GeminiTextTool(tier="quality")
        return self._gemini_answer_tool_cached

    def _answer_with_gemini(self, question: str, context: str) -> Optional[str]:
        """Synthesise the answer via Gemini. Returns None on any failure (missing key,
        API error, empty output) so the caller transparently falls back to local Gemma.
        No token truncation needed here — Gemini's context window dwarfs the prompt."""
        tool = self._gemini_answer_tool
        if not tool.is_configured:
            return None
        try:
            from src.serving.prompts.rag_prompts import language_directive
            user_msg = RAG_USER_PROMPT.format(context=context, question=question)
            prompt = f"{RAG_SYSTEM_PROMPT}\n\n{language_directive(question)}\n\n{user_msg}"
            answer = (tool.generate(prompt) or "").strip()
            if not answer:
                return None
            logger.info("Answer synthesised via Gemini (%s)", tool.model)
            return answer
        except Exception as exc:
            logger.warning("Gemini answer failed, falling back to local Gemma: %s", exc)
            return None

    def _generate_answer(self, question: str, context: str) -> str:
        """
        ✅ FIXED: Generate answer with optimized tokenization (tokenize once)
        """
        try:
            # Prefer Gemini when configured (fast); fall through to local Gemma otherwise.
            if self._answer_provider() == "gemini":
                gemini_answer = self._answer_with_gemini(question, context)
                if gemini_answer is not None:
                    return gemini_answer

            max_new_tokens = int(getattr(self.llm_service, "max_tokens", settings.LLM_MAX_TOKENS) or 1024)

            # ✅ FIX: Tokenize context and question ONCE
            context_tokens = self.llm_service.tokenize(context)
            question_tokens = self.llm_service.tokenize(question)

            # System prompt
            system_prompt = RAG_SYSTEM_PROMPT
            system_tokens = self.llm_service.tokenize(system_prompt)

            # Calculate prompt overhead (system prompt + formatting)
            # Approximate: system + "Context:" + "Question:" + "Answer:" + newlines
            formatting_overhead = 50  # Approximate tokens for formatting
            prompt_overhead = len(system_tokens) + len(question_tokens) + formatting_overhead

            # Calculate available space for context
            total_available = self.llm_service.context_length
            safety_margin = 100
            available_context_tokens = total_available - prompt_overhead - max_new_tokens - safety_margin

            # ✅ FIX: Truncate tokens directly if needed (no re-tokenization!)
            if len(context_tokens) > available_context_tokens:
                if available_context_tokens > 200:
                    logger.warning(f"Truncating context: {len(context_tokens)} → {available_context_tokens} tokens")

                    # Smart truncation: keep first 60% and last 40%
                    first_part_tokens = int(available_context_tokens * 0.6)
                    last_part_tokens = int(available_context_tokens * 0.4)

                    # Extract first and last parts directly from tokens
                    first_part = self.llm_service.detokenize(context_tokens[:first_part_tokens])
                    last_part = self.llm_service.detokenize(context_tokens[-last_part_tokens:])

                    # Combine with ellipsis
                    context = f"{first_part}\n\n[... content truncated for length ...]\n\n{last_part}"

                    logger.info(f"Context truncated: {len(context_tokens)} → {first_part_tokens + last_part_tokens} tokens")
                else:
                    # Use minimal context
                    logger.warning(f"Very limited context space: {available_context_tokens} tokens")
                    truncated_tokens = context_tokens[:max(available_context_tokens, 100)]
                    context = self.llm_service.detokenize(truncated_tokens)

            # Build final prompt using the model family's native chat template
            # (Gemma <start_of_turn> / Qwen ChatML). LangChain's .format() emits
            # generic "System:\nHuman:" text which the base GGUF doesn't recognise.
            from src.serving.prompts.rag_prompts import language_directive
            user_msg = RAG_USER_PROMPT.format(context=context, question=question)
            prompt = format_chat_prompt(
                system=f"{RAG_SYSTEM_PROMPT}\n\n{language_directive(question)}", user=user_msg,
                family=self.llm_service.model_family,
            )

            # Generate response
            answer = self.llm_service.generate_response(
                prompt=prompt,
                max_tokens=max_new_tokens,
                temperature=0.1
            )

            return answer or "Xin lỗi, tôi không thể tạo câu trả lời."

        except Exception as e:
            logger.error(f"Error generating answer: {e}")
            return f"Tôi gặp lỗi khi tạo câu trả lời: {str(e)}"
    
    def _enhance_sources_with_metadata(
        self,
        sources: List[Dict[str, Any]],
        db: Optional[Any] = None  # ✅ FIX: Accept DB session
    ) -> List[Dict[str, Any]]:
        """
        ✅ FIXED: Add document metadata to sources with session reuse and caching
        """
        if not sources:
            return []

        # ✅ FIX: Manage DB session properly
        should_close_db = False
        if db is None:
            db = get_db_session()
            should_close_db = True

        try:
            # Get unique document IDs
            doc_ids = list(set(source['document_id'] for source in sources))

            # ✅ FIX: Check cache first for document metadata
            doc_lookup = {}
            uncached_ids = []

            for doc_id in doc_ids:
                if doc_id in self._doc_metadata_cache:
                    doc_lookup[doc_id] = self._doc_metadata_cache[doc_id]
                else:
                    uncached_ids.append(doc_id)

            # Fetch uncached documents from DB
            if uncached_ids:
                documents = db.query(Document).filter(Document.id.in_(uncached_ids)).all()
                for doc in documents:
                    # Cache document metadata
                    doc_data = {
                        'id': doc.id,
                        'original_filename': doc.original_filename,
                        'file_type': doc.file_type,
                        'upload_date': doc.upload_date.isoformat() if doc.upload_date else None
                    }
                    self._doc_metadata_cache[doc.id] = doc_data
                    doc_lookup[doc.id] = doc_data

            # Enhance sources
            enhanced_sources = []
            for source in sources:
                doc_id = source['document_id']
                enhanced_source = source.copy()

                if doc_id in doc_lookup:
                    doc_data = doc_lookup[doc_id]
                    enhanced_source.update({
                        'document_filename': doc_data['original_filename'],
                        'document_type': doc_data['file_type'],
                        'upload_date': doc_data['upload_date']
                    })

                # Format content preview (limit to 200 chars)
                content = enhanced_source.get('content', '')
                if len(content) > 200:
                    enhanced_source['content_preview'] = content[:200] + "..."
                else:
                    enhanced_source['content_preview'] = content

                enhanced_sources.append(enhanced_source)

            return enhanced_sources

        except Exception as e:
            logger.error(f"Error enhancing sources: {e}")
            return sources
        finally:
            # ✅ FIX: Only close if we created the session
            if should_close_db and db:
                db.close()
    
    def _save_conversation(
        self,
        session_id: str,
        user_message: str,
        assistant_response: str,
        context_documents: List[int],
        sources: List[Dict[str, Any]],
        response_time_ms: int,
        db: Optional[Any] = None  # ✅ FIX: Accept DB session
    ):
        """
        ✅ FIXED: Save conversation to database with session reuse
        """
        # ✅ FIX: Manage DB session properly
        should_close_db = False
        if db is None:
            db = get_db_session()
            should_close_db = True

        try:
            conversation = Conversation(
                session_id=session_id,
                user_message=user_message,
                assistant_response=assistant_response,
                context_documents=context_documents,
                sources=sources,
                response_time_ms=response_time_ms
            )

            db.add(conversation)
            db.commit()

        except Exception as e:
            logger.error(f"Error saving conversation: {e}")
            db.rollback()
        finally:
            # ✅ FIX: Only close if we created the session
            if should_close_db and db:
                db.close()
    
    def _create_empty_response(self, message: str, session_id: Optional[str], 
                              response_time: float) -> Dict[str, Any]:
        """Create empty response when no relevant documents found"""
        return {
            'answer': message,
            'sources': [],
            'total_sources': 0,
            'response_time_ms': int(response_time * 1000),
            'session_id': session_id or 'anonymous'
        }
    
    def _create_error_response(self, error_message: str, session_id: Optional[str]) -> Dict[str, Any]:
        """Create error response"""
        return {
            'answer': f"I apologize, but I encountered an error: {error_message}",
            'sources': [],
            'total_sources': 0,
            'response_time_ms': 0,
            'session_id': session_id or 'anonymous',
            'error': error_message
        }
    
    def get_document_summary(self, document_id: int, max_chunks: int = 8) -> str:
        """Generate summary for a specific document using llama.cpp."""
        try:
            logger.info(f"Generating summary for document {document_id}")

            # Get document chunks with highest scores using a generic query
            summary_query = "main points key information overview summary"
            search_results = self.hybrid_retriever.search(
                query=summary_query,
                top_k=max_chunks,
                document_ids=[document_id],
                use_reranking=False,
            )

            if not search_results:
                return "Không có nội dung để tóm tắt."

            # Combine content from chunks
            content_parts = [result['content'] for result in search_results]
            combined_content = "\n\n".join(content_parts)

            # Limit content length for llama.cpp
            if len(combined_content) > 3000:
                combined_content = combined_content[:3000] + "..."

            summary_prompt_text = summary_prompt.format(content=combined_content)

            # Check context usage
            usage = self.llm_service.get_context_window_usage(summary_prompt_text, max_tokens=512)
            if usage['remaining_tokens'] < 0:
                # Truncate content further
                combined_content = combined_content[:2000] + "..."
                summary_prompt_text = summary_prompt.format(content=combined_content)

            summary = self.llm_service.generate_response(
                prompt=summary_prompt_text,
                max_tokens=512,
                temperature=0.1
            )

            return summary or "Không thể tạo tóm tắt."

        except Exception as e:
            logger.error(f"Error generating document summary: {e}")
            return f"Lỗi khi tạo tóm tắt: {str(e)}"
    
    def get_conversation_history(
        self,
        session_id: str,
        limit: int = 10,
        db: Optional[Any] = None  # ✅ FIX: Accept DB session
    ) -> List[Dict[str, Any]]:
        """
        ✅ FIXED: Get conversation history with session reuse
        """
        # ✅ FIX: Manage DB session properly
        should_close_db = False
        if db is None:
            db = get_db_session()
            should_close_db = True

        try:
            conversations = db.query(Conversation).filter(
                Conversation.session_id == session_id
            ).order_by(Conversation.created_at.desc()).limit(limit).all()

            history = []
            for conv in reversed(conversations):  # Reverse to get chronological order
                history.append({
                    'user_message': conv.user_message,
                    'assistant_response': conv.assistant_response,
                    'sources': conv.sources or [],
                    'created_at': conv.created_at.isoformat(),
                    'response_time_ms': conv.response_time_ms
                })

            return history

        except Exception as e:
            logger.error(f"Error getting conversation history: {e}")
            return []
        finally:
            # ✅ FIX: Only close if we created the session
            if should_close_db and db:
                db.close()
    
    def health_check(self) -> Dict[str, bool]:
        """Check health of all RAG components including llama.cpp"""
        return {
            'embedding_service': self.embedding_service.get_model_info()['is_loaded'],
            'vector_store': self.vector_store.health_check(),
            'llm_service': self.llm_service.health_check()  # llama.cpp health check
        }
    
    def get_system_stats(self, db: Optional[Any] = None) -> Dict[str, Any]:
        """
        ✅ FIXED: Get comprehensive system statistics with session reuse
        """
        # ✅ FIX: Manage DB session properly
        should_close_db = False
        if db is None:
            db = get_db_session()
            should_close_db = True

        try:
            # Get Qdrant stats
            qdrant_stats = self.vector_store.get_collection_stats()

            # Get database stats
            from src.utils.database import Document, DocumentChunk, Conversation

            total_docs = db.query(Document).count()
            total_chunks = db.query(DocumentChunk).count()
            total_conversations = db.query(Conversation).count()

            db_stats = {
                'total_documents': total_docs,
                'total_chunks': total_chunks,
                'total_conversations': total_conversations
            }

            # Cache statistics
            cache_stats = {
                'query_embedding_cache_size': len(self._query_embedding_cache),
                'doc_metadata_cache_size': len(self._doc_metadata_cache)
            }

            return {
                'qdrant': qdrant_stats,
                'database': db_stats,
                'embedding_model': self.embedding_service.get_model_info(),
                'llm_model': self.llm_service.get_model_info(),  # llama.cpp model info
                'caches': cache_stats  # ✅ NEW: Cache stats
            }

        except Exception as e:
            logger.error(f"Error getting system stats: {e}")
            return {'error': str(e)}
        finally:
            # ✅ FIX: Only close if we created the session
            if should_close_db and db:
                db.close()

# Initialize RAG engine singleton
def initialize_rag_system() -> RAGEngine:
    """Initialize RAG system components with llama.cpp"""
    try:
        rag_engine = RAGEngine()
        logger.info("RAG system with llama.cpp initialized successfully")
        return rag_engine
    except Exception as e:
        logger.error(f"Error initializing RAG system: {e}")
        raise
