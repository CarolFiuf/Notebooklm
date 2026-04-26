import logging
import re
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional
from uuid import uuid4

from config.settings import settings
from src.agents.state import AgentRequest, AgentState, VerificationResult, trace_event
from src.agents.tools import (
    CitationVerifierTool,
    ClarificationTool,
    ContextCompressionTool,
    EvidenceGraderTool,
    ImageProcessingTool,
    MetadataTool,
    ParentChildRetrievalTool,
    PlannerTool,
    RAGAnswerTool,
    RAGRetrievalTool,
)

logger = logging.getLogger(__name__)


class AgentGraph:
    """LangGraph-backed multi-agent workflow with a local parallel fallback."""

    def __init__(
        self,
        retrieval_tool: RAGRetrievalTool,
        answer_tool: RAGAnswerTool,
        metadata_tool: Optional[MetadataTool] = None,
        image_tool: Optional[ImageProcessingTool] = None,
        planner_tool: Optional[PlannerTool] = None,
        clarification_tool: Optional[ClarificationTool] = None,
        parent_child_retrieval_tool: Optional[ParentChildRetrievalTool] = None,
        evidence_grader_tool: Optional[EvidenceGraderTool] = None,
        context_compression_tool: Optional[ContextCompressionTool] = None,
        citation_verifier_tool: Optional[CitationVerifierTool] = None,
    ):
        self.retrieval_tool = retrieval_tool
        self.answer_tool = answer_tool
        self.rag_engine = getattr(answer_tool, "rag_engine", None) or getattr(retrieval_tool, "rag_engine", None)
        self.metadata_tool = metadata_tool or MetadataTool()
        self.image_tool = image_tool or ImageProcessingTool()
        self.planner_tool = planner_tool or PlannerTool()
        self.clarification_tool = clarification_tool or ClarificationTool()
        self.parent_child_retrieval_tool = parent_child_retrieval_tool
        self.evidence_grader_tool = evidence_grader_tool or EvidenceGraderTool()
        self.context_compression_tool = context_compression_tool or ContextCompressionTool()
        self.citation_verifier_tool = citation_verifier_tool or CitationVerifierTool()
        self._compiled_graph = None
        self._checkpointer_cm = None
        self._checkpointer = None
        self._build_graph()

    def invoke(self, request: AgentRequest) -> AgentState:
        run_id = str(request.metadata.get("run_id") or uuid4())
        initial_state: AgentState = {
            "request": request.model_dump(),
            "run_id": run_id,
            "session_id": request.session_id or "anonymous",
            "question": request.question.strip(),
            "document_ids": request.document_ids or [],
            "top_k": request.top_k,
            "retry_count": 0,
            "timings": {"started_at": time.time()},
            "errors": [],
            "trace": [trace_event("orchestrator", "run_started", run_id=run_id)],
        }

        if self._compiled_graph is not None:
            config = {"configurable": {"thread_id": request.session_id or run_id}}
            return self._compiled_graph.invoke(initial_state, config=config)

        return self._invoke_fallback(initial_state)

    def stream(self, request: AgentRequest):
        run_id = str(request.metadata.get("run_id") or uuid4())
        initial_state: AgentState = {
            "request": request.model_dump(),
            "run_id": run_id,
            "session_id": request.session_id or "anonymous",
            "question": request.question.strip(),
            "document_ids": request.document_ids or [],
            "top_k": request.top_k,
            "retry_count": 0,
            "timings": {"started_at": time.time()},
            "errors": [],
            "trace": [trace_event("orchestrator", "run_started", run_id=run_id)],
        }

        if self._compiled_graph is not None and hasattr(self._compiled_graph, "stream"):
            config = {"configurable": {"thread_id": request.session_id or run_id}}
            yield from self._compiled_graph.stream(initial_state, config=config)
            return

        yield self._invoke_fallback(initial_state)

    def _build_graph(self) -> None:
        try:
            from langgraph.graph import END, START, StateGraph
        except Exception as exc:
            logger.info("LangGraph not available, using fallback executor: %s", exc)
            return

        try:
            builder = StateGraph(AgentState)
            builder.add_node("conversation_memory", self.conversation_memory)
            builder.add_node("llm_planner", self.llm_planner)
            builder.add_node("clarification_gate", self.clarification_gate)
            builder.add_node("query_decomposer", self.query_decomposer)
            builder.add_node("retrieval_subagents", self.retrieval_subagents)
            builder.add_node("image_agent", self.image_agent)
            builder.add_node("metadata_agent", self.metadata_agent)
            builder.add_node("evidence_builder", self.evidence_builder)
            builder.add_node("evidence_grader", self.evidence_grader)
            builder.add_node("context_compressor", self.context_compressor)
            builder.add_node("answer_synthesizer", self.answer_synthesizer)
            builder.add_node("citation_verifier", self.citation_verifier)
            builder.add_node("finalizer", self.finalizer)

            builder.add_edge(START, "conversation_memory")
            builder.add_edge("conversation_memory", "llm_planner")
            builder.add_edge("llm_planner", "clarification_gate")
            builder.add_edge("clarification_gate", "query_decomposer")
            builder.add_edge("query_decomposer", "retrieval_subagents")
            builder.add_edge("query_decomposer", "image_agent")
            builder.add_edge("query_decomposer", "metadata_agent")
            builder.add_edge(["retrieval_subagents", "image_agent", "metadata_agent"], "evidence_builder")
            builder.add_edge("evidence_builder", "evidence_grader")
            builder.add_edge("evidence_grader", "context_compressor")
            builder.add_edge("context_compressor", "answer_synthesizer")
            builder.add_edge("answer_synthesizer", "citation_verifier")
            builder.add_edge("citation_verifier", "finalizer")
            builder.add_edge("finalizer", END)

            checkpointer = self._build_checkpointer()
            self._compiled_graph = builder.compile(checkpointer=checkpointer) if checkpointer else builder.compile()
            logger.info("Agent graph initialized with LangGraph")
        except Exception as exc:
            logger.warning("Could not initialize LangGraph workflow, using fallback executor: %s", exc)
            self._compiled_graph = None

    def _build_checkpointer(self) -> Optional[Any]:
        if not settings.AGENT_ENABLE_CHECKPOINTS:
            return None

        try:
            from langgraph.checkpoint.postgres import PostgresSaver

            self._checkpointer_cm = PostgresSaver.from_conn_string(settings.database_url)
            self._checkpointer = self._checkpointer_cm.__enter__()
            self._checkpointer.setup()
            return self._checkpointer
        except Exception as exc:
            logger.info("LangGraph Postgres checkpointer unavailable: %s", exc)
            self._checkpointer = None
            return None

    def _invoke_fallback(self, state: AgentState) -> AgentState:
        state = self._merge(state, self.conversation_memory(state))
        state = self._merge(state, self.llm_planner(state))
        state = self._merge(state, self.clarification_gate(state))
        state = self._merge(state, self.query_decomposer(state))

        with ThreadPoolExecutor(max_workers=3) as executor:
            futures = [
                executor.submit(self.retrieval_subagents, state),
                executor.submit(self.image_agent, state),
                executor.submit(self.metadata_agent, state),
            ]
            for future in futures:
                state = self._merge(state, future.result())

        for node in [
            self.evidence_builder,
            self.evidence_grader,
            self.context_compressor,
            self.answer_synthesizer,
            self.citation_verifier,
            self.finalizer,
        ]:
            state = self._merge(state, node(state))
        return state

    def _merge(self, state: AgentState, update: Dict[str, Any]) -> AgentState:
        merged = dict(state)
        for key, value in update.items():
            if key in {"trace", "errors"}:
                merged[key] = list(merged.get(key, [])) + list(value or [])
            elif key == "timings":
                current = dict(merged.get("timings", {}))
                current.update(value or {})
                merged[key] = current
            else:
                merged[key] = value
        return merged  # type: ignore[return-value]

    def conversation_memory(self, state: AgentState) -> Dict[str, Any]:
        """Load recent conversation history when the wrapped RAG engine exposes it."""
        history: List[Dict[str, Any]] = []
        session_id = state.get("session_id")
        if self.rag_engine and session_id and session_id != "anonymous":
            try:
                history = self.rag_engine.get_conversation_history(session_id=session_id, limit=4)
            except Exception as exc:
                logger.debug("Could not load conversation memory: %s", exc)
        return {
            "conversation_history": history,
            "trace": [
                trace_event(
                    "conversation_memory",
                    "memory_loaded",
                    session_id=session_id,
                    message_count=len(history),
                )
            ],
        }

    def llm_planner(self, state: AgentState) -> Dict[str, Any]:
        start = time.time()
        request = state.get("request", {})
        route_hint = request.get("route_hint")
        has_images = bool(request.get("images"))

        try:
            plan = self.planner_tool.plan(
                question=state.get("question") or "",
                document_ids=state.get("document_ids") or [],
                has_images=has_images,
                conversation_history=state.get("conversation_history") or [],
            )
            if route_hint:
                plan["intent"] = route_hint

            route = plan.get("intent") or "normal_chat"
            legal_refs = plan.get("legal_refs") or {}
            article_refs = legal_refs.get("articles") or []
            requires_image = bool(plan.get("needs_image")) or has_images or route in {"image_extract", "image_qa"}
            requires_retrieval = bool(plan.get("needs_retrieval"))
            requires_metadata = bool(plan.get("needs_metadata")) or bool(state.get("document_ids"))
            requires_vision = bool(request.get("use_vision")) or route in {"image_extract", "image_qa"}

            if plan.get("needs_clarification"):
                requires_retrieval = False
                requires_metadata = False

            return {
                "plan": plan,
                "route": route,
                "normalized_question": plan.get("normalized_question") or state.get("question") or "",
                "sub_queries": plan.get("sub_queries") or [],
                "article_refs": article_refs,
                "requires_retrieval": requires_retrieval,
                "requires_image": requires_image,
                "requires_metadata": requires_metadata,
                "requires_vision": requires_vision,
                "requires_clarification": bool(plan.get("needs_clarification")),
                "clarification_question": plan.get("clarification_question"),
                "timings": {"llm_planner_ms": (time.time() - start) * 1000},
                "trace": [
                    trace_event(
                        "llm_planner",
                        "plan_created",
                        route=route,
                        sub_query_count=len(plan.get("sub_queries") or []),
                        needs_clarification=bool(plan.get("needs_clarification")),
                    )
                ],
            }
        except Exception as exc:
            logger.warning("llm_planner failed, falling back to rule-based planner: %s", exc)
            routed = self.router(state)
            planned = self.query_planner({**state, **routed})
            return self._merge(
                self._merge(routed, planned),
                {
                    "plan": {
                        "intent": routed.get("route"),
                        "normalized_question": planned.get("normalized_question") or state.get("question") or "",
                        "sub_queries": [planned.get("normalized_question") or state.get("question") or ""],
                        "legal_refs": {"articles": planned.get("article_refs") or [], "clauses": [], "points": []},
                        "rationale": "planner_exception_fallback",
                    },
                    "errors": [str(exc)],
                    "timings": {"llm_planner_ms": (time.time() - start) * 1000},
                    "trace": [trace_event("llm_planner", "fallback_used", error=str(exc))],
                },
            )

    def clarification_gate(self, state: AgentState) -> Dict[str, Any]:
        if not state.get("requires_clarification"):
            return {"trace": [trace_event("clarification_gate", "passed")]}

        question = self.clarification_tool.build_response(state.get("plan") or {})
        return {
            "clarification_question": question,
            "requires_retrieval": False,
            "requires_metadata": False,
            "trace": [trace_event("clarification_gate", "clarification_required")],
        }

    def query_decomposer(self, state: AgentState) -> Dict[str, Any]:
        start = time.time()
        normalized = state.get("normalized_question") or state.get("question") or ""
        sub_queries = [
            str(item).strip()
            for item in (state.get("sub_queries") or [normalized])
            if str(item).strip()
        ][: settings.AGENT_MAX_SUB_QUERIES]
        if not sub_queries and normalized:
            sub_queries = [normalized]
        return {
            "sub_queries": sub_queries,
            "timings": {"query_decomposer_ms": (time.time() - start) * 1000},
            "trace": [trace_event("query_decomposer", "sub_queries_ready", sub_query_count=len(sub_queries))],
        }

    def retrieval_subagents(self, state: AgentState) -> Dict[str, Any]:
        start = time.time()
        if not state.get("requires_retrieval") or state.get("requires_clarification"):
            return {
                "retrieval_context": "",
                "retrieval_sources": [],
                "subquery_results": [],
                "timings": {"retrieval_subagents_ms": (time.time() - start) * 1000},
                "trace": [trace_event("retrieval_subagents", "skipped")],
            }

        try:
            sub_queries = state.get("sub_queries") or [state.get("normalized_question") or state.get("question") or ""]
            if self.parent_child_retrieval_tool:
                context, sources, results = self.parent_child_retrieval_tool.retrieve_subqueries(
                    sub_queries=sub_queries,
                    document_ids=state.get("document_ids") or None,
                    retry_count=int(state.get("retry_count", 0) or 0),
                )
            else:
                context, sources = self.retrieval_tool.retrieve(
                    question=state.get("normalized_question") or state.get("question") or "",
                    document_ids=state.get("document_ids") or None,
                    top_k=int(state.get("top_k", 5)),
                )
                results = [{"query": state.get("normalized_question") or state.get("question") or "", "sources": sources}]

            return {
                "retrieval_context": context,
                "retrieval_sources": sources,
                "subquery_results": results,
                "timings": {"retrieval_subagents_ms": (time.time() - start) * 1000},
                "trace": [
                    trace_event(
                        "retrieval_subagents",
                        "retrieved",
                        sub_query_count=len(sub_queries),
                        source_count=len(sources),
                    )
                ],
            }
        except Exception as exc:
            logger.error("retrieval_subagents failed: %s", exc)
            return {
                "retrieval_context": "",
                "retrieval_sources": [],
                "subquery_results": [],
                "errors": [str(exc)],
                "timings": {"retrieval_subagents_ms": (time.time() - start) * 1000},
                "trace": [trace_event("retrieval_subagents", "failed", error=str(exc))],
            }

    def router(self, state: AgentState) -> Dict[str, Any]:
        start = time.time()
        request = state.get("request", {})
        question = (state.get("question") or "").lower()
        route_hint = request.get("route_hint")
        has_images = bool(request.get("images"))
        has_docs = bool(state.get("document_ids"))

        if route_hint:
            route = route_hint
        elif has_images and (not question.strip() or self._looks_like_image_extraction_request(question)):
            route = "image_extract"
        elif has_images:
            route = "image_qa"
        elif self._contains_any(question, ["tóm tắt", "tom tat", "summary", "summarize"]):
            route = "summarize"
        elif self._contains_any(question, ["so sánh", "compare", "khác nhau", "giống nhau"]):
            route = "compare"
        elif self._contains_any(question, ["trích dẫn", "citation", "dẫn chiếu"]):
            route = "citation"
        elif self._contains_any(question, ["thủ tục", "procedure", "quy trình"]):
            route = "procedure"
        elif has_docs or self._contains_any(question, ["điều", "khoản", "luật", "nghị định", "thông tư"]):
            route = "legal_qa"
        else:
            route = "normal_chat"

        requires_image = route in {"image_extract", "image_qa"} or has_images
        requires_retrieval = route not in {"normal_chat", "image_extract"} and (has_docs or route != "image_qa")
        if route == "image_qa" and has_docs:
            requires_retrieval = True
        requires_vision = bool(request.get("use_vision")) or route == "image_qa"
        requires_metadata = bool(has_docs)

        return {
            "route": route,
            "requires_image": requires_image,
            "requires_retrieval": requires_retrieval,
            "requires_metadata": requires_metadata,
            "requires_vision": requires_vision,
            "timings": {"router_ms": (time.time() - start) * 1000},
            "trace": [trace_event("router", "route_selected", route=route)],
        }

    def query_planner(self, state: AgentState) -> Dict[str, Any]:
        start = time.time()
        question = state.get("question") or ""
        article_refs = [int(match) for match in re.findall(r"\bđiều\s+(\d+)", question, flags=re.IGNORECASE)]
        normalized = re.sub(r"\s+", " ", question).strip()
        return {
            "normalized_question": normalized,
            "article_refs": article_refs,
            "timings": {"query_planner_ms": (time.time() - start) * 1000},
            "trace": [
                trace_event(
                    "query_planner",
                    "query_planned",
                    article_refs=article_refs,
                    top_k=state.get("top_k", 5),
                )
            ],
        }

    def retrieval_agent(self, state: AgentState) -> Dict[str, Any]:
        start = time.time()
        if not state.get("requires_retrieval"):
            return {
                "retrieval_context": "",
                "retrieval_sources": [],
                "timings": {"retrieval_agent_ms": (time.time() - start) * 1000},
                "trace": [trace_event("retrieval_agent", "skipped")],
            }

        try:
            context, sources = self.retrieval_tool.retrieve(
                question=state.get("normalized_question") or state.get("question") or "",
                document_ids=state.get("document_ids") or None,
                top_k=int(state.get("top_k", 5)),
            )
            return {
                "retrieval_context": context,
                "retrieval_sources": sources,
                "timings": {"retrieval_agent_ms": (time.time() - start) * 1000},
                "trace": [trace_event("retrieval_agent", "retrieved", source_count=len(sources))],
            }
        except Exception as exc:
            logger.error("retrieval_agent failed: %s", exc)
            return {
                "retrieval_context": "",
                "retrieval_sources": [],
                "errors": [str(exc)],
                "timings": {"retrieval_agent_ms": (time.time() - start) * 1000},
                "trace": [trace_event("retrieval_agent", "failed", error=str(exc))],
            }

    def image_agent(self, state: AgentState) -> Dict[str, Any]:
        start = time.time()
        request = state.get("request", {})
        if not state.get("requires_image") or not request.get("images"):
            return {
                "image_artifacts": [],
                "timings": {"image_agent_ms": (time.time() - start) * 1000},
                "trace": [trace_event("image_agent", "skipped")],
            }

        artifacts = self.image_tool.process_assets(
            request.get("images", []),
            question=state.get("question") or "",
            force_vision=bool(state.get("requires_vision")),
        )
        return {
            "image_artifacts": artifacts,
            "timings": {"image_agent_ms": (time.time() - start) * 1000},
            "trace": [trace_event("image_agent", "processed", artifact_count=len(artifacts))],
        }

    def metadata_agent(self, state: AgentState) -> Dict[str, Any]:
        start = time.time()
        if not state.get("requires_metadata"):
            return {
                "metadata_context": {"documents": [], "assets": []},
                "timings": {"metadata_agent_ms": (time.time() - start) * 1000},
                "trace": [trace_event("metadata_agent", "skipped")],
            }

        context = self.metadata_tool.get_document_context(state.get("document_ids") or [])
        return {
            "metadata_context": context,
            "timings": {"metadata_agent_ms": (time.time() - start) * 1000},
            "trace": [
                trace_event(
                    "metadata_agent",
                    "metadata_loaded",
                    document_count=len(context.get("documents", [])),
                    asset_count=len(context.get("assets", [])),
                )
            ],
        }

    def evidence_builder(self, state: AgentState) -> Dict[str, Any]:
        start = time.time()
        context_parts: List[str] = []
        sources: List[Dict[str, Any]] = []
        seen = set()

        retrieval_context = state.get("retrieval_context") or ""
        if retrieval_context:
            context_parts.append(retrieval_context)

        for source in state.get("retrieval_sources") or []:
            key = (
                "text",
                source.get("document_id"),
                source.get("parent_chunk_id") or source.get("chunk_index"),
                source.get("content_preview"),
            )
            if key not in seen:
                seen.add(key)
                sources.append(source)

        for artifact in state.get("image_artifacts") or []:
            extracted_text = artifact.get("extracted_text") or artifact.get("ocr_text") or ""
            caption = artifact.get("caption") or ""
            if extracted_text or caption:
                label = artifact.get("filename") or artifact.get("file_path") or "image"
                content = "\n".join(part for part in [extracted_text, caption] if part)
                context_parts.append(f"[Image Source: {label}]\n{content}")
                sources.append(
                    {
                        "source_type": "image",
                        "asset_id": artifact.get("asset_id"),
                        "document_id": artifact.get("document_id"),
                        "page_number": artifact.get("page_number"),
                        "document_filename": label,
                        "content": content,
                        "content_preview": content[:300],
                        "score": artifact.get("confidence") or 0.0,
                        "metadata": {
                            "layout_json": artifact.get("layout_json") or {},
                            "used_vision": artifact.get("used_vision"),
                            "error": artifact.get("error"),
                        },
                    }
                )

        evidence_context = "\n\n".join(part for part in context_parts if part)
        return {
            "evidence_context": evidence_context,
            "evidence_sources": sources,
            "timings": {"evidence_builder_ms": (time.time() - start) * 1000},
            "trace": [trace_event("evidence_builder", "evidence_built", source_count=len(sources))],
        }

    def evidence_grader(self, state: AgentState) -> Dict[str, Any]:
        start = time.time()
        question = state.get("normalized_question") or state.get("question") or ""
        sources = state.get("evidence_sources") or []
        retry_count = int(state.get("retry_count", 0) or 0)

        if state.get("requires_clarification") or state.get("route") == "normal_chat":
            grade = {"sufficient": True, "confidence": 1.0, "missing_aspects": [], "suggested_rewrites": []}
            return {
                "evidence_grade": grade,
                "timings": {"evidence_grader_ms": (time.time() - start) * 1000},
                "trace": [trace_event("evidence_grader", "skipped")],
            }

        current_sources = list(sources)
        current_retrieval_sources = list(state.get("retrieval_sources") or [])
        current_results = list(state.get("subquery_results") or [])
        current_context = state.get("evidence_context") or ""
        current_retry = retry_count
        trace = []
        errors: List[str] = []

        grade = self.evidence_grader_tool.grade(question, current_sources, retry_count=current_retry)
        trace.append(
            trace_event(
                "evidence_grader",
                "graded",
                sufficient=grade.get("sufficient"),
                confidence=grade.get("confidence"),
                retry_count=current_retry,
            )
        )

        while (
            state.get("requires_retrieval")
            and not grade.get("sufficient")
            and current_retry < int(settings.AGENT_MAX_RETRIEVAL_LOOPS)
            and bool(grade.get("suggested_rewrites"))
        ):
            rewrites = grade.get("suggested_rewrites") or []
            current_retry += 1
            try:
                if self.parent_child_retrieval_tool:
                    retry_context, retry_sources, retry_results = self.parent_child_retrieval_tool.retrieve_subqueries(
                        sub_queries=rewrites,
                        document_ids=state.get("document_ids") or None,
                        retry_count=current_retry,
                    )
                else:
                    retry_context, retry_sources = self.retrieval_tool.retrieve(
                        question=rewrites[0],
                        document_ids=state.get("document_ids") or None,
                        top_k=int(state.get("top_k", 5)),
                    )
                    retry_results = [{"query": rewrites[0], "sources": retry_sources, "retry_count": current_retry}]

                current_sources = self._dedupe_sources(current_sources + retry_sources)
                current_retrieval_sources = self._dedupe_sources(current_retrieval_sources + retry_sources)
                current_results.extend(retry_results)
                current_context = "\n\n".join(part for part in [current_context, retry_context] if part)
                trace.append(
                    trace_event(
                        "evidence_grader",
                        "retrieval_retry_completed",
                        retry_count=current_retry,
                        source_count=len(retry_sources),
                    )
                )
                grade = self.evidence_grader_tool.grade(question, current_sources, retry_count=current_retry)
                trace.append(
                    trace_event(
                        "evidence_grader",
                        "regraded",
                        sufficient=grade.get("sufficient"),
                        confidence=grade.get("confidence"),
                        retry_count=current_retry,
                    )
                )
            except Exception as exc:
                errors.append(str(exc))
                trace.append(trace_event("evidence_grader", "retrieval_retry_failed", error=str(exc)))
                break

        updates: Dict[str, Any] = {
            "evidence_grade": grade,
            "retry_count": current_retry,
            "retrieval_context": current_context,
            "retrieval_sources": current_retrieval_sources,
            "subquery_results": current_results,
            "evidence_context": current_context,
            "evidence_sources": current_sources,
            "timings": {"evidence_grader_ms": (time.time() - start) * 1000},
            "trace": trace,
        }
        if errors:
            updates["errors"] = errors
        return updates

    def context_compressor(self, state: AgentState) -> Dict[str, Any]:
        start = time.time()
        context = state.get("evidence_context") or ""
        question = state.get("normalized_question") or state.get("question") or ""
        compressed = self.context_compression_tool.compress(
            question=question,
            context=context,
            sources=state.get("evidence_sources") or [],
        )
        return {
            "compressed_context": compressed,
            "timings": {"context_compressor_ms": (time.time() - start) * 1000},
            "trace": [
                trace_event(
                    "context_compressor",
                    "compressed",
                    original_chars=len(context),
                    compressed_chars=len(compressed or ""),
                )
            ],
        }

    def answer_synthesizer(self, state: AgentState) -> Dict[str, Any]:
        start = time.time()
        question = state.get("normalized_question") or state.get("question") or ""
        route = state.get("route") or "normal_chat"
        context = state.get("compressed_context") or state.get("evidence_context") or ""

        try:
            if state.get("requires_clarification"):
                answer = state.get("clarification_question") or self.clarification_tool.build_response(state.get("plan") or {})
            elif route == "image_extract":
                answer = self._format_image_extraction_answer(state.get("image_artifacts") or [])
            elif route == "normal_chat" and not context:
                answer = self.answer_tool.direct_chat(question)
            else:
                answer = self.answer_tool.answer_with_context(question, context, route=route)

            return {
                "answer": answer,
                "timings": {"answer_synthesizer_ms": (time.time() - start) * 1000},
                "trace": [trace_event("answer_synthesizer", "answer_generated")],
            }
        except Exception as exc:
            logger.error("answer_synthesizer failed: %s", exc)
            return {
                "answer": f"Tôi gặp lỗi khi tạo câu trả lời: {exc}",
                "errors": [str(exc)],
                "timings": {"answer_synthesizer_ms": (time.time() - start) * 1000},
                "trace": [trace_event("answer_synthesizer", "failed", error=str(exc))],
            }

    def citation_verifier(self, state: AgentState) -> Dict[str, Any]:
        start = time.time()
        route = state.get("route") or "normal_chat"

        if state.get("requires_clarification") or route == "normal_chat":
            result = VerificationResult(grounded=True, needs_revision=False, confidence=1.0, issues=[])
            return {
                "verification": result.model_dump(),
                "timings": {"citation_verifier_ms": (time.time() - start) * 1000},
                "trace": [trace_event("citation_verifier", "skipped")],
            }

        verification = self.citation_verifier_tool.verify(
            question=state.get("normalized_question") or state.get("question") or "",
            answer=state.get("answer") or "",
            sources=state.get("evidence_sources") or [],
        )
        update = {
            "verification": verification,
            "timings": {"citation_verifier_ms": (time.time() - start) * 1000},
            "trace": [trace_event("citation_verifier", "verified", issues=verification.get("issues") or [])],
        }
        if "no_evidence_sources" in (verification.get("issues") or []) and int(settings.AGENT_MAX_VERIFY_LOOPS) > 0:
            update["answer"] = (
                "Tôi chưa tìm thấy đủ nguồn trong tài liệu hoặc ảnh đã cung cấp để trả lời chắc chắn. "
                "Vui lòng chọn thêm tài liệu, tải ảnh rõ hơn, hoặc hỏi hẹp hơn theo Điều/Khoản cụ thể."
            )
            update["trace"].append(trace_event("citation_verifier", "answer_revised_due_to_missing_evidence"))
        return update

    def answer_agent(self, state: AgentState) -> Dict[str, Any]:
        start = time.time()
        question = state.get("normalized_question") or state.get("question") or ""
        route = state.get("route") or "normal_chat"
        context = state.get("evidence_context") or ""

        try:
            if route == "image_extract":
                answer = self._format_image_extraction_answer(state.get("image_artifacts") or [])
            elif route == "normal_chat" and not context:
                answer = self.answer_tool.direct_chat(question)
            else:
                answer = self.answer_tool.answer_with_context(question, context, route=route)

            return {
                "answer": answer,
                "timings": {"answer_agent_ms": (time.time() - start) * 1000},
                "trace": [trace_event("answer_agent", "answer_generated")],
            }
        except Exception as exc:
            logger.error("answer_agent failed: %s", exc)
            return {
                "answer": f"Tôi gặp lỗi khi tạo câu trả lời: {exc}",
                "errors": [str(exc)],
                "timings": {"answer_agent_ms": (time.time() - start) * 1000},
                "trace": [trace_event("answer_agent", "failed", error=str(exc))],
            }

    def verifier_agent(self, state: AgentState) -> Dict[str, Any]:
        start = time.time()
        route = state.get("route") or "normal_chat"
        answer = state.get("answer") or ""
        sources = state.get("evidence_sources") or []
        issues: List[str] = []

        if not answer.strip():
            issues.append("empty_answer")
        if route not in {"normal_chat"} and not sources:
            issues.append("no_evidence_sources")
        if route in {"legal_qa", "citation", "procedure", "compare", "summarize"} and sources:
            if not self._contains_any(answer.lower(), ["điều", "luật", "theo", "văn bản", "nguồn", "quy định"]):
                issues.append("weak_legal_grounding_markers")

        result = VerificationResult(
            grounded=not issues,
            needs_revision=bool(issues),
            confidence=0.55 if issues else 0.9,
            issues=issues,
        )

        update = {
            "verification": result.model_dump(),
            "timings": {"verifier_agent_ms": (time.time() - start) * 1000},
            "trace": [trace_event("verifier_agent", "verified", issues=issues)],
        }
        if "no_evidence_sources" in issues and int(settings.AGENT_MAX_VERIFY_LOOPS) > 0:
            update["answer"] = (
                "Tôi chưa tìm thấy đủ nguồn trong tài liệu hoặc ảnh đã cung cấp để trả lời chắc chắn. "
                "Vui lòng chọn thêm tài liệu, tải ảnh rõ hơn, hoặc hỏi hẹp hơn theo Điều/Khoản cụ thể."
            )
            update["trace"].append(trace_event("verifier_agent", "answer_revised_due_to_missing_evidence"))

        return update

    def finalizer(self, state: AgentState) -> Dict[str, Any]:
        start = time.time()
        timings = dict(state.get("timings", {}))
        started_at = float(timings.get("started_at", time.time()))
        response_time_ms = int((time.time() - started_at) * 1000)
        timings["finalizer_ms"] = (time.time() - start) * 1000
        timings["total_ms"] = response_time_ms

        trace = list(state.get("trace") or [])
        trace = trace[-int(settings.AGENT_TRACE_MAX_ITEMS):]

        response = {
            "answer": state.get("answer") or "",
            "sources": state.get("evidence_sources") or [],
            "image_artifacts": state.get("image_artifacts") or [],
            "verification": state.get("verification") or {},
            "agent_trace": trace + [trace_event("finalizer", "response_finalized")],
            "route": state.get("route") or "normal_chat",
            "total_sources": len(state.get("evidence_sources") or []),
            "response_time_ms": response_time_ms,
            "session_id": state.get("session_id") or "anonymous",
            "run_id": state.get("run_id"),
            "requires_clarification": bool(state.get("requires_clarification")),
            "clarification_question": state.get("clarification_question"),
            "plan": state.get("plan") or {},
            "sub_queries": state.get("sub_queries") or [],
            "evidence_grade": state.get("evidence_grade") or {},
            "retry_count": int(state.get("retry_count", 0) or 0),
        }
        if state.get("errors"):
            response["error"] = "; ".join(state.get("errors") or [])

        return {
            "response": response,
            "timings": timings,
            "trace": [trace_event("finalizer", "response_finalized")],
        }

    def _format_image_extraction_answer(self, artifacts: List[Dict[str, Any]]) -> str:
        if not artifacts:
            return "Tôi chưa nhận được ảnh hoặc tài liệu để Gemini VLM xử lý."

        parts = []
        for idx, artifact in enumerate(artifacts, start=1):
            label = artifact.get("filename") or artifact.get("file_path") or f"Ảnh {idx}"
            text = (artifact.get("extracted_text") or artifact.get("ocr_text") or "").strip()
            caption = (artifact.get("caption") or "").strip()
            if text:
                parts.append(f"**{label}**\n{text}")
            elif caption:
                parts.append(f"**{label}**\n{caption}")
            else:
                error = artifact.get("error")
                parts.append(f"**{label}**\nKhông trích xuất được văn bản rõ ràng." + (f" Lỗi: {error}" if error else ""))

        return "Kết quả Gemini VLM:\n\n" + "\n\n".join(parts)

    def _looks_like_image_extraction_request(self, question: str) -> bool:
        return self._contains_any(
            question,
            ["ocr", "trích xuất chữ", "trich xuat chu", "đọc chữ", "doc chu", "đọc văn bản", "read text"],
        )

    def _contains_any(self, text: str, needles: List[str]) -> bool:
        return any(needle in text for needle in needles)

    def _dedupe_sources(self, sources: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        deduped: List[Dict[str, Any]] = []
        seen = set()
        for source in sources:
            key = (
                source.get("source_type", "text"),
                source.get("document_id"),
                source.get("parent_chunk_id") or source.get("chunk_index"),
                source.get("asset_id"),
                source.get("page_number"),
                source.get("content_preview"),
            )
            if key in seen:
                continue
            seen.add(key)
            deduped.append(source)
        return deduped
