import logging
from pathlib import Path
from typing import Dict, Tuple

from src.agents.tools.vision_tools import VisionTool
from src.utils.exceptions import FileProcessingError
from src.utils.text_utils import clean_text

logger = logging.getLogger(__name__)


class ImageExtractor:
    """Gemini VLM extractor for standalone image uploads."""

    def __init__(self):
        self.vision_tool = VisionTool()
        logger.info("ImageExtractor initialized with Gemini VLM")

    def extract_text(self, file_path: str) -> Tuple[str, Dict]:
        path = Path(file_path)
        try:
            result = self.vision_tool.extract_document_text(str(path))
            if result.get("error"):
                raise FileProcessingError(result["error"])

            text = clean_text(result.get("text", "") or result.get("caption", "") or "")
            metadata = {
                "modality": "image",
                "layout_type": "vlm_extraction",
                "ocr_confidence": None,
                "extraction_engine": "gemini_vlm",
                "vision_model": self.vision_tool.model,
                "image_artifact": {
                    "asset_type": "image",
                    "modality": "image",
                    "file_path": str(path),
                    "page_number": 1,
                    "ocr_text": text,
                    "extracted_text": text,
                    "layout_json": result.get("layout_json") or {
                        "engine": "gemini_vlm",
                        "model": self.vision_tool.model,
                    },
                    "caption": result.get("caption"),
                    "confidence": None,
                },
            }
            return text, metadata
        except Exception as exc:
            logger.error("Gemini VLM extraction failed for %s: %s", file_path, exc)
            raise FileProcessingError(f"Gemini VLM extraction failed: {exc}")
