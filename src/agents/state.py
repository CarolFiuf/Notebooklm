import operator
from datetime import datetime
from typing import Annotated, Any, Dict, List, Optional, TypedDict
from uuid import uuid4

from pydantic import BaseModel, Field


class ImageInput(BaseModel):
    """Image or scanned-page input handed to the image agent."""

    file_path: str
    filename: Optional[str] = None
    content_type: Optional[str] = None
    document_id: Optional[int] = None
    page_number: Optional[int] = None
    force_vision: bool = False
    metadata: Dict[str, Any] = Field(default_factory=dict)


class AgentRequest(BaseModel):
    """Public request object for the multi-agent orchestrator."""

    question: str = ""
    document_ids: Optional[List[int]] = None
    session_id: Optional[str] = None
    top_k: int = 5
    images: List[ImageInput] = Field(default_factory=list)
    route_hint: Optional[str] = None
    use_vision: bool = False
    stream: bool = False
    metadata: Dict[str, Any] = Field(default_factory=dict)


class AgentSource(BaseModel):
    """Unified evidence source returned by text and image agents."""

    source_type: str = "text"
    document_id: Optional[int] = None
    document_filename: Optional[str] = None
    chunk_index: Optional[int] = None
    asset_id: Optional[int] = None
    page_number: Optional[int] = None
    content: str = ""
    content_preview: str = ""
    score: float = 0.0
    metadata: Dict[str, Any] = Field(default_factory=dict)


class ImageArtifact(BaseModel):
    """Gemini VLM output produced from an image or scanned document."""

    asset_id: Optional[int] = None
    document_id: Optional[int] = None
    file_path: Optional[str] = None
    filename: Optional[str] = None
    page_number: Optional[int] = None
    asset_type: str = "image"
    modality: str = "image"
    # ocr_text is kept for schema compatibility; new code should prefer extracted_text.
    ocr_text: str = ""
    extracted_text: str = ""
    layout_json: Dict[str, Any] = Field(default_factory=dict)
    caption: Optional[str] = None
    confidence: Optional[float] = None
    used_vision: bool = False
    error: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class VerificationResult(BaseModel):
    """Heuristic verification output for a generated answer."""

    grounded: bool = True
    needs_revision: bool = False
    confidence: float = 1.0
    issues: List[str] = Field(default_factory=list)


class AgentResponse(BaseModel):
    """Public response object for the multi-agent orchestrator."""

    answer: str
    sources: List[Dict[str, Any]] = Field(default_factory=list)
    image_artifacts: List[Dict[str, Any]] = Field(default_factory=list)
    verification: Dict[str, Any] = Field(default_factory=dict)
    agent_trace: List[Dict[str, Any]] = Field(default_factory=list)
    route: str = "normal_chat"
    total_sources: int = 0
    response_time_ms: int = 0
    session_id: str = "anonymous"
    run_id: str = Field(default_factory=lambda: str(uuid4()))
    error: Optional[str] = None
    requires_clarification: bool = False
    clarification_question: Optional[str] = None
    plan: Dict[str, Any] = Field(default_factory=dict)
    sub_queries: List[str] = Field(default_factory=list)
    evidence_grade: Dict[str, Any] = Field(default_factory=dict)
    retry_count: int = 0


class AgentState(TypedDict, total=False):
    """LangGraph state.

    List fields use reducers so fan-out nodes can append trace/events safely.
    Other fields are written by a single node in the graph.
    """

    request: Dict[str, Any]
    run_id: str
    session_id: str
    question: str
    document_ids: List[int]
    top_k: int
    conversation_history: List[Dict[str, Any]]
    route: str
    plan: Dict[str, Any]
    sub_queries: List[str]
    requires_clarification: bool
    clarification_question: str
    normalized_question: str
    requires_retrieval: bool
    requires_image: bool
    requires_metadata: bool
    requires_vision: bool
    retrieval_context: str
    retrieval_sources: List[Dict[str, Any]]
    image_artifacts: List[Dict[str, Any]]
    metadata_context: Dict[str, Any]
    subquery_results: List[Dict[str, Any]]
    evidence_grade: Dict[str, Any]
    compressed_context: str
    retry_count: int
    evidence_context: str
    evidence_sources: List[Dict[str, Any]]
    answer: str
    verification: Dict[str, Any]
    verify_count: int
    needs_answer_revision: bool
    revision_feedback: List[str]
    response: Dict[str, Any]
    timings: Annotated[Dict[str, float], operator.or_]
    errors: Annotated[List[str], operator.add]
    trace: Annotated[List[Dict[str, Any]], operator.add]


def trace_event(node: str, message: str, **extra: Any) -> Dict[str, Any]:
    event = {
        "node": node,
        "message": message,
        "timestamp": datetime.utcnow().isoformat(),
    }
    event.update(extra)
    return event
