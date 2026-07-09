import re
from typing import Any, Dict, List, Optional

from config.settings import settings
from src.agents.tools.gemini_text import GeminiTextTool


class PlannerTool:
    """Gemini planner with deterministic fallback."""

    def __init__(self, gemini: Optional[GeminiTextTool] = None):
        self.gemini = gemini or GeminiTextTool(tier="economy")

    def plan(
        self,
        question: str,
        document_ids: Optional[List[int]],
        has_images: bool,
        conversation_history: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        fallback = self._fallback_plan(question, document_ids, has_images)
        if not settings.AGENT_ENABLE_LLM_PLANNER or not self.gemini.is_configured:
            return fallback

        history_preview = "\n".join(
            f"User: {item.get('user_message', '')}\nAssistant: {item.get('assistant_response', '')[:500]}"
            for item in (conversation_history or [])[-4:]
        )

        prompt = f"""
Bạn là planner cho hệ thống Document Intelligence (hỏi-đáp trên tài liệu doanh nghiệp đa định dạng).
Trả về DUY NHẤT một JSON object hợp lệ, không markdown.

Bối cảnh quan trọng: hệ thống LUÔN có sẵn một kho tài liệu đã index để tra cứu.
Khi chưa chọn Document IDs, retrieval sẽ tìm trên TOÀN BỘ kho, nên "chưa chọn tài liệu"
KHÔNG có nghĩa là không được retrieve.

Nhiệm vụ:
- Phân loại intent: normal_chat, doc_qa, summarize, compare, image_extract, image_qa.
- Xác định có cần retrieval, image, metadata, clarification không.
- QUY TẮC retrieval: với BẤT KỲ câu hỏi tìm thông tin/sự kiện/khái niệm/định nghĩa nào,
  đặt needs_retrieval=true (kể cả khi Document IDs trống → tìm toàn kho). Chỉ đặt
  needs_retrieval=false và intent=normal_chat cho chào hỏi, cảm ơn, tán gẫu thuần túy,
  hoặc câu hỏi về chính trợ lý — những trường hợp không cần tra cứu tài liệu.
- Nếu câu hỏi nhiều phần hoặc multi-hop, tách thành sub_queries ngắn, tối đa {settings.AGENT_MAX_SUB_QUERIES}.
- Nếu câu hỏi mơ hồ, đặt needs_clarification=true và viết clarification_question.

Schema:
{{
  "intent": "...",
  "normalized_question": "...",
  "needs_retrieval": true,
  "needs_image": false,
  "needs_metadata": true,
  "needs_clarification": false,
  "clarification_question": null,
  "sub_queries": ["..."],
  "rationale": "ngắn gọn"
}}

Câu hỏi: {question}
Document IDs đã chọn: {document_ids or []}
Có ảnh/PDF đính kèm: {has_images}
Lịch sử gần đây:
{history_preview or "Không có"}
"""
        plan = self.gemini.generate_json(prompt, fallback=fallback)
        return self._normalize_plan(plan, fallback)

    def _fallback_plan(self, question: str, document_ids: Optional[List[int]], has_images: bool) -> Dict[str, Any]:
        q = (question or "").strip()
        q_lower = q.lower()
        has_docs = bool(document_ids)

        if has_images and (not q or self._contains_any(q_lower, ["ocr", "trích xuất", "đọc chữ", "read text"])):
            intent = "image_extract"
        elif has_images:
            intent = "image_qa"
        elif self._contains_any(q_lower, ["tóm tắt", "summary", "summarize"]):
            intent = "summarize"
        elif self._contains_any(q_lower, ["so sánh", "compare", "khác nhau", "giống nhau"]):
            intent = "compare"
        elif has_docs:
            intent = "doc_qa"
        else:
            intent = "normal_chat"

        needs_retrieval = intent not in {"normal_chat", "image_extract"} and (has_docs or intent != "image_qa")
        if intent == "image_qa" and has_docs:
            needs_retrieval = True

        sub_queries = self._split_subqueries(q) or ([q] if q else [])

        return {
            "intent": intent,
            "normalized_question": re.sub(r"\s+", " ", q),
            "needs_retrieval": needs_retrieval,
            "needs_image": has_images,
            "needs_metadata": has_docs,
            "needs_clarification": self._needs_clarification(q, has_docs, has_images, intent),
            "clarification_question": self._clarification_question(intent) if self._needs_clarification(q, has_docs, has_images, intent) else None,
            "sub_queries": sub_queries[: settings.AGENT_MAX_SUB_QUERIES],
            "rationale": "fallback_rule_based",
        }

    def _normalize_plan(self, plan: Dict[str, Any], fallback: Dict[str, Any]) -> Dict[str, Any]:
        merged = {**fallback, **(plan or {})}
        merged["intent"] = merged.get("intent") or fallback["intent"]
        merged["normalized_question"] = merged.get("normalized_question") or fallback["normalized_question"]
        merged["sub_queries"] = [
            str(item).strip()
            for item in (merged.get("sub_queries") or fallback["sub_queries"])
            if str(item).strip()
        ][: settings.AGENT_MAX_SUB_QUERIES]
        if not merged["sub_queries"] and merged["normalized_question"]:
            merged["sub_queries"] = [merged["normalized_question"]]
        for key in ["needs_retrieval", "needs_image", "needs_metadata", "needs_clarification"]:
            merged[key] = self._coerce_bool(merged.get(key), fallback.get(key, False))
        return merged

    def _split_subqueries(self, question: str) -> List[str]:
        parts = re.split(r"\?|;|\bvà\b|\band\b", question, flags=re.IGNORECASE)
        return [part.strip(" .?") for part in parts if len(part.strip(" .?")) > 8]

    def _needs_clarification(self, question: str, has_docs: bool, has_images: bool, intent: str) -> bool:
        if has_images:
            return False
        if intent in {"doc_qa", "summarize", "compare"} and not has_docs:
            return True
        short_refs = {"nó", "tài liệu này", "cái này", "văn bản này", "phần này"}
        return len(question.split()) <= 4 and any(ref in question.lower() for ref in short_refs)

    def _clarification_question(self, intent: str) -> str:
        if intent == "compare":
            return "Bạn muốn so sánh những tài liệu hoặc phần nội dung cụ thể nào?"
        if intent == "summarize":
            return "Bạn muốn tóm tắt tài liệu nào? Hãy chọn hoặc tải lên tài liệu cần tóm tắt."
        return "Bạn muốn hỏi dựa trên tài liệu nào? Hãy chọn tài liệu hoặc nêu rõ phạm vi câu hỏi."

    def _contains_any(self, text: str, needles: List[str]) -> bool:
        return any(needle in text for needle in needles)

    def _coerce_bool(self, value: Any, default: bool = False) -> bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            normalized = value.strip().lower()
            if normalized in {"true", "1", "yes", "y", "có", "co"}:
                return True
            if normalized in {"false", "0", "no", "n", "không", "khong", "none", "null", ""}:
                return False
        if value is None:
            return default
        return bool(value)


class ClarificationTool:
    def build_response(self, plan: Dict[str, Any]) -> str:
        return plan.get("clarification_question") or "Bạn vui lòng bổ sung thêm tài liệu hoặc phạm vi câu hỏi."
