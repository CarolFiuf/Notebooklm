import logging
import time
from typing import Any, Dict, Iterable, Union
from uuid import uuid4

from src.agents.graph import AgentGraph
from src.agents.state import AgentRequest, AgentResponse
from src.agents.tools import (
    AgentRunStore,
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


class AgentOrchestrator:
    """Public API for the multi-agent system."""

    def __init__(self, rag_engine: Any):
        self.rag_engine = rag_engine
        self.run_store = AgentRunStore()
        self.answer_tool = RAGAnswerTool(rag_engine)
        self.graph = AgentGraph(
            retrieval_tool=RAGRetrievalTool(rag_engine),
            answer_tool=self.answer_tool,
            metadata_tool=MetadataTool(),
            image_tool=ImageProcessingTool(),
            planner_tool=PlannerTool(),
            clarification_tool=ClarificationTool(),
            parent_child_retrieval_tool=ParentChildRetrievalTool(rag_engine),
            evidence_grader_tool=EvidenceGraderTool(),
            context_compression_tool=ContextCompressionTool(),
            citation_verifier_tool=CitationVerifierTool(),
        )

    def invoke(self, request: Union[AgentRequest, Dict[str, Any]]) -> Dict[str, Any]:
        agent_request = self._coerce_request(request)
        run_id = str(uuid4())
        agent_request.metadata["run_id"] = run_id

        self.run_store.start(
            run_id=run_id,
            session_id=agent_request.session_id,
            request=agent_request.model_dump(),
            route=agent_request.route_hint,
        )

        started = time.time()
        try:
            state = self.graph.invoke(agent_request)
            response = dict(state.get("response") or {})
            response.setdefault("run_id", run_id)
            response.setdefault("response_time_ms", int((time.time() - started) * 1000))

            if not response.get("requires_clarification"):
                self.answer_tool.save_conversation(
                    session_id=agent_request.session_id,
                    question=agent_request.question,
                    answer=response.get("answer", ""),
                    document_ids=agent_request.document_ids,
                    sources=response.get("sources", []),
                    response_time_ms=response.get("response_time_ms", 0),
                )
            self.run_store.finish(
                run_id=run_id,
                route=response.get("route", "normal_chat"),
                status="completed",
                timings=state.get("timings", {}),
                trace_summary=response.get("agent_trace", []),
                response=response,
                planner_output=state.get("plan", {}),
                evidence_grades=state.get("evidence_grade", {}),
                retry_count=int(state.get("retry_count", 0) or 0),
            )
            return AgentResponse(**response).model_dump()
        except Exception as exc:
            logger.exception("Agent orchestrator failed")
            response = AgentResponse(
                answer=f"Tôi gặp lỗi khi chạy hệ thống multi-agent: {exc}",
                route=agent_request.route_hint or "error",
                response_time_ms=int((time.time() - started) * 1000),
                session_id=agent_request.session_id or "anonymous",
                run_id=run_id,
                error=str(exc),
            ).model_dump()
            self.run_store.finish(
                run_id=run_id,
                route=response.get("route", "error"),
                status="failed",
                timings={"total_ms": response["response_time_ms"]},
                trace_summary=[],
                response=response,
                error=str(exc),
            )
            return response

    def stream(self, request: Union[AgentRequest, Dict[str, Any]]) -> Iterable[Dict[str, Any]]:
        agent_request = self._coerce_request(request)
        for event in self.graph.stream(agent_request):
            yield event

    def _coerce_request(self, request: Union[AgentRequest, Dict[str, Any]]) -> AgentRequest:
        if isinstance(request, AgentRequest):
            return request
        return AgentRequest(**request)


def initialize_agent_system(rag_engine: Any) -> AgentOrchestrator:
    return AgentOrchestrator(rag_engine)
