import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config.settings import settings
from src.agents.graph import AgentGraph
from src.agents.state import AgentRequest
from src.agents.tools import CitationVerifierTool, EvidenceGraderTool, PlannerTool
from src.agents.tools.gemini_text import GeminiTextTool


class FakeRetrievalTool:
    def retrieve(self, question, document_ids, top_k=5):
        return (
            "[Source 1] Điều 1. Phạm vi điều chỉnh của Luật Đường sắt.",
            [
                {
                    "source_type": "text",
                    "document_id": 1,
                    "document_filename": "law.docx",
                    "chunk_index": 0,
                    "content": "Điều 1. Phạm vi điều chỉnh của Luật Đường sắt.",
                    "content_preview": "Điều 1. Phạm vi điều chỉnh của Luật Đường sắt.",
                    "score": 0.95,
                    "metadata": {"article": 1},
                }
            ],
        )


class FakeAnswerTool:
    def answer_with_context(self, question, context, route="legal_qa"):
        return "Theo Luật Đường sắt, Điều 1 quy định phạm vi điều chỉnh của văn bản."

    def direct_chat(self, question):
        return "Câu trả lời trực tiếp."

    def save_conversation(self, *args, **kwargs):
        return None


class FakeMetadataTool:
    def get_document_context(self, document_ids):
        return {"documents": [{"id": 1, "filename": "law.docx"}], "assets": []}


class FakeImageTool:
    def process_assets(self, images, question="", force_vision=False):
        return [
            {
                "asset_id": 10,
                "document_id": None,
                "file_path": "/tmp/image.png",
                "filename": "image.png",
                "page_number": 1,
                "asset_type": "image",
                "modality": "image",
                "ocr_text": "Văn bản Gemini VLM trong ảnh",
                "extracted_text": "Văn bản Gemini VLM trong ảnh",
                "layout_json": {"blocks": []},
                "caption": "Ảnh chứa văn bản pháp lý",
                "confidence": 0.88,
                "used_vision": force_vision,
                "error": None,
                "metadata": {},
            }
        ]


def build_graph():
    settings.AGENT_ENABLE_CHECKPOINTS = False
    settings.AGENT_ENABLE_LLM_PLANNER = False
    settings.AGENT_ENABLE_CONTEXT_COMPRESSION = False
    settings.VISION_PROVIDER = "disabled"
    return AgentGraph(
        retrieval_tool=FakeRetrievalTool(),
        answer_tool=FakeAnswerTool(),
        metadata_tool=FakeMetadataTool(),
        image_tool=FakeImageTool(),
    )


def test_router_selects_image_extract():
    graph = build_graph()
    state = {
        "request": {
            "question": "Trích xuất chữ trong ảnh này",
            "images": [{"file_path": "/tmp/image.png"}],
            "top_k": 5,
        },
        "question": "Trích xuất chữ trong ảnh này",
        "document_ids": [],
        "top_k": 5,
    }

    update = graph.router(state)

    assert update["route"] == "image_extract"
    assert update["requires_image"] is True
    assert update["requires_retrieval"] is False


def test_graph_merges_text_and_image_sources():
    graph = build_graph()
    response_state = graph.invoke(
        AgentRequest(
            question="Điều 1 quy định gì trong ảnh và tài liệu?",
            document_ids=[1],
            images=[{"file_path": "/tmp/image.png"}],
            use_vision=True,
        )
    )

    response = response_state["response"]

    assert response["route"] == "image_qa"
    assert response["verification"]["grounded"] is True
    assert response["total_sources"] == 2
    assert any(source["source_type"] == "text" for source in response["sources"])
    assert any(source["source_type"] == "image" for source in response["sources"])


def test_verifier_flags_missing_evidence_for_legal_route():
    graph = build_graph()
    update = graph.verifier_agent({
        "route": "legal_qa",
        "answer": "Theo luật, câu trả lời này thiếu nguồn.",
        "evidence_sources": [],
    })

    assert update["verification"]["grounded"] is False
    assert "no_evidence_sources" in update["verification"]["issues"]


def test_planner_fallback_requires_clarification_without_document_scope():
    planner = PlannerTool(gemini=GeminiTextTool(api_key=""))

    plan = planner.plan("Điều 1 quy định gì?", document_ids=None, has_images=False)

    assert plan["intent"] == "legal_qa"
    assert plan["needs_clarification"] is True
    assert plan["clarification_question"]
    assert plan["sub_queries"]


def test_graph_returns_clarification_instead_of_hallucinating():
    graph = build_graph()

    response_state = graph.invoke(
        AgentRequest(
            question="Điều 1 quy định gì?",
            document_ids=None,
            session_id="clarification-test",
        )
    )

    response = response_state["response"]
    assert response["requires_clarification"] is True
    assert response["clarification_question"]
    assert response["sources"] == []


def test_parent_child_legal_chunking_creates_parent_and_child_chunks():
    pytest.importorskip("langchain")
    from src.processing.document_processor import DocumentProcessor

    processor = DocumentProcessor(use_legal_chunking=True)
    text = """
LUẬT
Luật số: 95/2025/QH15

Chương I
Điều 1. Phạm vi điều chỉnh
1. Luật này quy định về hoạt động đường sắt, quyền và nghĩa vụ của tổ chức, cá nhân liên quan đến hoạt động đường sắt tại Việt Nam.
2. Luật này áp dụng đối với cơ quan, tổ chức, cá nhân trong nước và nước ngoài có liên quan đến hoạt động đường sắt.

Điều 2. Đối tượng áp dụng
1. Cơ quan quản lý nhà nước, doanh nghiệp kinh doanh đường sắt và người tham gia giao thông đường sắt phải tuân thủ quy định của Luật này.
""".strip()

    chunks = processor._create_legal_chunks(
        text,
        {"is_legal_document": True, "document_type": "Luật", "document_number": "95/2025/QH15"},
    )

    parents = [chunk for chunk in chunks if chunk["chunk_role"] == "parent"]
    children = [chunk for chunk in chunks if chunk["chunk_role"] == "child"]

    assert parents
    assert children
    assert children[0]["parent_key"] == parents[0]["parent_key"]
    assert children[0]["retrieval_text"].startswith("Luật - số 95/2025/QH15")


def test_evidence_grader_and_citation_verifier_fallbacks():
    grader = EvidenceGraderTool(gemini=GeminiTextTool(api_key=""))
    verifier = CitationVerifierTool(gemini=GeminiTextTool(api_key=""))

    grade = grader.grade("Điều 1 quy định gì?", sources=[], retry_count=0)
    verification = verifier.verify("Điều 1 quy định gì?", "Câu trả lời không có nguồn.", sources=[])

    assert grade["sufficient"] is False
    assert grade["suggested_rewrites"]
    assert verification["grounded"] is False
    assert "no_evidence_sources" in verification["issues"]


def test_gemini_json_boolean_strings_are_normalized():
    planner = PlannerTool(gemini=GeminiTextTool(api_key=""))
    fallback = planner._fallback_plan("Điều 1 quy định gì?", [1], False)
    plan = planner._normalize_plan(
        {"needs_retrieval": "false", "needs_image": "false", "needs_metadata": "true"},
        fallback,
    )

    grader = EvidenceGraderTool(gemini=GeminiTextTool(api_key=""))
    grade = grader._normalize_grade(
        {"sufficient": "false"},
        {"sufficient": True, "confidence": 0.8, "missing_aspects": [], "suggested_rewrites": []},
    )

    verifier = CitationVerifierTool(gemini=GeminiTextTool(api_key=""))
    verification = verifier._normalize_verify(
        {"grounded": "false", "needs_revision": "true"},
        {
            "grounded": True,
            "needs_revision": False,
            "confidence": 0.8,
            "issues": [],
            "unsupported_claims": [],
        },
    )

    assert plan["needs_retrieval"] is False
    assert plan["needs_image"] is False
    assert plan["needs_metadata"] is True
    assert grade["sufficient"] is False
    assert verification["grounded"] is False
    assert verification["needs_revision"] is True
