import logging
from pathlib import Path
from typing import Any, Dict, Optional

from config.settings import settings
from src.agents.tools.concurrency import vision_semaphore

logger = logging.getLogger(__name__)


class VisionTool:
    """Gemini VLM adapter for images and scanned PDFs."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
    ):
        self.api_key = api_key if api_key is not None else (settings.GEMINI_API_KEY or settings.VISION_API_KEY)
        self.model = model or settings.VISION_MODEL
        self._client = None

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key and settings.VISION_PROVIDER == "gemini")

    def analyze_file(
        self,
        file_path: str,
        question: str = "",
        mode: str = "qa",
    ) -> Dict[str, Any]:
        """Analyze one image/PDF with Gemini and return extracted text/caption."""
        if not self.is_configured:
            return {
                "text": "",
                "caption": None,
                "used_vision": False,
                "error": "Gemini VLM is not configured. Set GEMINI_API_KEY or GOOGLE_API_KEY.",
            }

        path = Path(file_path)
        if not path.exists():
            return {"text": "", "caption": None, "used_vision": False, "error": f"File not found: {file_path}"}

        prompt = self._build_prompt(question=question, mode=mode)

        try:
            client = self._get_client()
            contents = self._build_contents(client, path, prompt)

            with vision_semaphore:
                response = client.models.generate_content(
                    model=self.model,
                    contents=contents,
                )

            text = getattr(response, "text", "") or ""
            return {
                "text": text.strip(),
                "caption": text.strip(),
                "used_vision": True,
                "model": self.model,
                "mime_type": self._guess_mime(path),
                "layout_json": {
                    "engine": "gemini_vlm",
                    "model": self.model,
                    "mode": mode,
                    "source_file": str(path),
                },
            }
        except Exception as exc:
            logger.warning("Gemini VLM call failed for %s: %s", file_path, exc)
            return {"text": "", "caption": None, "used_vision": False, "error": str(exc)}

    def extract_document_text(self, file_path: str) -> Dict[str, Any]:
        """Extract document-like text from an image/PDF using Gemini VLM."""
        return self.analyze_file(file_path=file_path, mode="extract")

    def describe_image(self, image_path: str, question: str = "") -> Dict[str, Any]:
        """Backward-compatible method name used by older callers."""
        result = self.analyze_file(file_path=image_path, question=question, mode="qa")
        return {
            "caption": result.get("caption"),
            "text": result.get("text", ""),
            "used_vision": result.get("used_vision", False),
            "error": result.get("error"),
            "layout_json": result.get("layout_json", {}),
        }

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client

        try:
            from google import genai
        except Exception as exc:
            raise RuntimeError("Missing google-genai. Install dependencies with `pip install -r requirements.txt`.") from exc

        self._client = genai.Client(api_key=self.api_key)
        return self._client

    def _build_contents(self, client: Any, path: Path, prompt: str):
        mime_type = self._guess_mime(path)
        size_mb = path.stat().st_size / (1024 * 1024)

        if path.suffix.lower() == ".pdf" or size_mb > settings.VISION_INLINE_MAX_MB:
            uploaded_file = client.files.upload(file=str(path))
            return [uploaded_file, prompt]

        try:
            from google.genai import types
        except Exception as exc:
            raise RuntimeError("Missing google-genai types module.") from exc

        return [
            types.Part.from_bytes(
                data=path.read_bytes(),
                mime_type=mime_type,
            ),
            prompt,
        ]

    def _build_prompt(self, question: str, mode: str) -> str:
        if mode == "extract":
            return (
                "Bạn là Gemini VLM trong hệ thống RAG pháp lý Việt Nam.\n"
                "Hãy đọc ảnh hoặc PDF này và trích xuất toàn bộ văn bản nhìn thấy được bằng tiếng Việt.\n"
                "Giữ nguyên Điều/Khoản/Điểm, số hiệu văn bản, bảng biểu, thứ tự dòng quan trọng.\n"
                "Nếu có bảng, chuyển thành văn bản Markdown dễ nhúng vào RAG.\n"
                "Không suy đoán nội dung không nhìn thấy."
            )

        user_question = question.strip() or "Hãy mô tả và trích xuất thông tin quan trọng trong ảnh/PDF này."
        return (
            "Bạn là Gemini VLM trong hệ thống RAG pháp lý Việt Nam.\n"
            "Hãy trả lời bằng tiếng Việt dựa trên nội dung nhìn thấy trong ảnh/PDF.\n"
            "Nếu người dùng hỏi về chữ trong ảnh, hãy trích xuất chính xác văn bản liên quan.\n"
            "Nếu có bảng/biểu đồ/layout, hãy mô tả cấu trúc và dữ liệu quan trọng.\n"
            "Không bịa nội dung không có trong ảnh/PDF.\n\n"
            f"Câu hỏi: {user_question}"
        )

    def _guess_mime(self, path: Path) -> str:
        suffix = path.suffix.lower()
        if suffix in {".jpg", ".jpeg"}:
            return "image/jpeg"
        if suffix == ".webp":
            return "image/webp"
        if suffix == ".heic":
            return "image/heic"
        if suffix == ".heif":
            return "image/heif"
        if suffix == ".pdf":
            return "application/pdf"
        return "image/png"
