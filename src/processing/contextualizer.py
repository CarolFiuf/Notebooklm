"""
Contextual Retrieval (Anthropic) — spec §5.6.6.

Generates a short context that situates a child chunk within its PARENT chunk, to be
prepended to `retrieval_text` before embedding (improves dense + sparse retrieval).

The LLM is injected (and used lazily) so this module stays import-safe / testable
without a model loaded. Returns "" when no LLM or insufficient input → caller keeps
the deterministic breadcrumb context.
"""
import logging
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

_PROMPT = """Bạn đang đánh chỉ mục tài liệu cho tìm kiếm.
Dưới đây là bối cảnh xung quanh (đoạn cha) và một đoạn nhỏ trích từ đó.
Hãy viết 1-2 câu ngắn bằng tiếng Việt đặt ĐOẠN NHỎ vào bối cảnh (chủ thể, thời điểm, mục liên quan) để dễ truy hồi.
Chỉ trả về câu context, không giải thích thêm.

[BỐI CẢNH]
{parent}

[ĐOẠN NHỎ]
{child}

Context:"""


class Contextualizer:
    def __init__(self, llm_service: Any = None, max_tokens: int = 96,
                 parent_char_budget: int = 4000, child_char_budget: int = 2000):
        self.llm = llm_service
        self.max_tokens = max_tokens
        self.parent_char_budget = parent_char_budget
        self.child_char_budget = child_char_budget

    def contextualize(
        self,
        child_text: str,
        parent_text: str,
        structure_path: Optional[Dict[str, Any]] = None,
    ) -> str:
        parent_text = (parent_text or "").strip()
        child_text = (child_text or "").strip()
        if not self.llm or not parent_text or not child_text:
            return ""
        try:
            prompt = _PROMPT.format(
                parent=parent_text[: self.parent_char_budget],
                child=child_text[: self.child_char_budget],
            )
            out = self.llm.generate_response(
                prompt=prompt, max_tokens=self.max_tokens, temperature=0.0
            )
            return (out or "").strip()
        except Exception as exc:
            logger.warning("Contextualizer failed (skipping context): %s", exc)
            return ""
