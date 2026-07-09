from typing import Any, Dict, List, Optional

from config.settings import settings
from src.agents.tools.gemini_text import GeminiTextTool


class EvidenceGraderTool:
    def __init__(self, gemini: Optional[GeminiTextTool] = None):
        # economy tier: a Langfuse A/B on "future directions of RAG" showed the quality model
        # returned the SAME "insufficient" verdict as economy (+55s, +$0.011 for nothing) — the
        # grader's misses were true-negatives (retrieval recall), not model weakness. Keep it cheap.
        self.gemini = gemini or GeminiTextTool(tier="economy")

    def grade(self, question: str, sources: List[Dict[str, Any]], retry_count: int = 0) -> Dict[str, Any]:
        fallback = self._fallback_grade(question, sources, retry_count)
        if not self.gemini.is_configured:
            return fallback

        # Grade against full parent_content (same evidence used for answering),
        # not the 300-char content_preview, so sufficiency isn't misjudged.
        GRADE_SOURCE_CHARS = 1500
        source_preview = "\n\n".join(
            f"[{idx + 1}] {(source.get('parent_content') or source.get('content') or source.get('content_preview') or '')[:GRADE_SOURCE_CHARS]}"
            for idx, source in enumerate(sources[:8])
        )
        prompt = f"""
Bạn là evidence grader cho hệ thống Document Intelligence. Trả về DUY NHẤT JSON.
Đánh giá bằng chứng có đủ để trả lời câu hỏi không.

Schema:
{{
  "sufficient": true,
  "confidence": 0.0,
  "missing_aspects": [],
  "suggested_rewrites": []
}}

Câu hỏi: {question}
Retry count: {retry_count}
Bằng chứng:
{source_preview}
"""
        grade = self.gemini.generate_json(prompt, fallback=fallback)
        return self._normalize_grade(grade, fallback)

    def _fallback_grade(self, question: str, sources: List[Dict[str, Any]], retry_count: int) -> Dict[str, Any]:
        sufficient = bool(sources)
        suggested = []
        if not sufficient and question:
            suggested = [question]
        return {
            "sufficient": sufficient,
            "confidence": 0.75 if sufficient else 0.2,
            "missing_aspects": [] if sufficient else ["no_evidence_sources"],
            "suggested_rewrites": suggested,
        }

    def _normalize_grade(self, grade: Dict[str, Any], fallback: Dict[str, Any]) -> Dict[str, Any]:
        merged = {**fallback, **(grade or {})}
        merged["sufficient"] = _coerce_bool(merged.get("sufficient"), fallback.get("sufficient", False))
        try:
            merged["confidence"] = float(merged.get("confidence", fallback["confidence"]))
        except Exception:
            merged["confidence"] = fallback["confidence"]
        merged["missing_aspects"] = list(merged.get("missing_aspects") or [])
        merged["suggested_rewrites"] = [
            str(item).strip()
            for item in (merged.get("suggested_rewrites") or [])
            if str(item).strip()
        ][: settings.AGENT_MAX_SUB_QUERIES]
        return merged


class ContextCompressionTool:
    def __init__(self, gemini: Optional[GeminiTextTool] = None):
        self.gemini = gemini or GeminiTextTool(tier="economy")

    def compress(self, question: str, context: str, sources: List[Dict[str, Any]]) -> str:
        if not context.strip():
            return ""
        if not settings.AGENT_ENABLE_CONTEXT_COMPRESSION or not self.gemini.is_configured:
            return context

        prompt = f"""
Bạn là context compressor cho hệ thống Document Intelligence.
Hãy nén bằng chứng thành ghi chú ngắn, giữ nguyên dữ kiện quan trọng, tên/số/nhãn tài liệu.
Không thêm thông tin ngoài bằng chứng.

QUAN TRỌNG — giữ nguyên nhãn nguồn:
- Bằng chứng được chia theo các nhãn [Source 1], [Source 2], ...
- MỖI dữ kiện/ý bạn giữ lại PHẢI kèm đúng nhãn [Source N] của nguồn chứa nó (đặt ngay sau ý đó).
- TUYỆT ĐỐI không đổi số nguồn, không gộp dữ kiện của các nguồn khác nhau vào chung một nhãn,
  không gán dữ kiện sang nhãn khác. Nếu một ý xuất hiện ở nhiều nguồn, ghi mọi nhãn [Source a][Source b].

Câu hỏi: {question}

Bằng chứng:
{context[:12000]}
"""
        try:
            compressed = self.gemini.generate(prompt)
            return compressed or context
        except Exception:
            return context


class CitationVerifierTool:
    def __init__(self, gemini: Optional[GeminiTextTool] = None):
        self.gemini = gemini or GeminiTextTool(tier="quality")  # gates correctness

    def verify(self, question: str, answer: str, sources: List[Dict[str, Any]]) -> Dict[str, Any]:
        fallback = self._fallback_verify(answer, sources)
        if not self.gemini.is_configured:
            return fallback

        # Verify against the SAME evidence the answer was generated from (full
        # parent_content), not the 300-char content_preview — otherwise the
        # verifier judges truncated snippets and raises false "unsupported" flags.
        VERIFY_SOURCE_CHARS = 1500
        source_preview = "\n\n".join(
            f"[{idx + 1}] {(source.get('parent_content') or source.get('content') or source.get('content_preview') or '')[:VERIFY_SOURCE_CHARS]}"
            for idx, source in enumerate(sources[:8])
        )
        prompt = f"""
Bạn là citation verifier cho hệ thống Document Intelligence. Trả về DUY NHẤT JSON.
Kiểm tra câu trả lời có bám bằng chứng không, và citation [Source N] có TRỎ ĐÚNG nguồn chứa dữ kiện không.

Quy tắc chấm:
- Một ý được coi là bám nguồn khi VĂN BẢN của nguồn được trích thực sự nêu ý đó (không xét theo tiêu đề/mục).
- Nếu một ý bị trích SAI số nguồn nhưng thực ra CÓ trong một nguồn khác trong danh sách, đó là lỗi citation
  SỬA ĐƯỢC: điền "correct_source" = số nguồn đúng. Đây vẫn tính là chưa grounded (cần sửa nhãn).
- Nếu một ý KHÔNG có trong bất kỳ nguồn nào, điền "correct_source": null (bịa đặt, phải bỏ).
- "cited_source" = số nguồn mà câu trả lời đã trích cho ý đó (null nếu không trích).

Schema:
{{
  "grounded": true,
  "needs_revision": false,
  "confidence": 0.0,
  "issues": [],
  "unsupported_claims": [
    {{"claim": "trích ngắn ý bị sai", "cited_source": 2, "correct_source": 1}}
  ]
}}

Câu hỏi: {question}
Câu trả lời:
{answer}

Sources (đánh số [1], [2], ... đúng thứ tự [Source N] trong câu trả lời):
{source_preview}
"""
        result = self.gemini.generate_json(prompt, fallback=fallback)
        return self._normalize_verify(result, fallback)

    def _fallback_verify(self, answer: str, sources: List[Dict[str, Any]]) -> Dict[str, Any]:
        issues = []
        if not answer.strip():
            issues.append("empty_answer")
        if not sources:
            issues.append("no_evidence_sources")
        grounded = not issues
        return {
            "grounded": grounded,
            "needs_revision": bool(issues),
            "confidence": 0.9 if grounded else 0.5,
            "issues": issues,
            "unsupported_claims": [],
        }

    def _normalize_verify(self, result: Dict[str, Any], fallback: Dict[str, Any]) -> Dict[str, Any]:
        merged = {**fallback, **(result or {})}
        merged["grounded"] = _coerce_bool(merged.get("grounded"), fallback.get("grounded", False))
        merged["needs_revision"] = _coerce_bool(
            merged.get("needs_revision"),
            fallback.get("needs_revision", False),
        )
        try:
            merged["confidence"] = float(merged.get("confidence", fallback["confidence"]))
        except Exception:
            merged["confidence"] = fallback["confidence"]
        merged["issues"] = list(merged.get("issues") or [])
        merged["unsupported_claims"] = list(merged.get("unsupported_claims") or [])
        return merged


def _coerce_bool(value: Any, default: bool = False) -> bool:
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
