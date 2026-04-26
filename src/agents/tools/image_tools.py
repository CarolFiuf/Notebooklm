import logging
import shutil
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional
from uuid import uuid4

from config.settings import settings
from src.agents.state import ImageArtifact, ImageInput
from src.agents.tools.vision_tools import VisionTool
from src.utils.database import DocumentAsset, get_db_session

logger = logging.getLogger(__name__)


class ImageProcessingTool:
    """Gemini-only image/PDF processing tool."""

    def __init__(self, vision_tool: Optional[VisionTool] = None):
        self.vision_tool = vision_tool or VisionTool()

    def process_assets(
        self,
        images: Iterable[Dict[str, Any]],
        question: str = "",
        force_vision: bool = False,
    ) -> List[Dict[str, Any]]:
        artifacts: List[ImageArtifact] = []
        for item in images or []:
            image_input = item if isinstance(item, ImageInput) else ImageInput(**item)
            artifacts.append(self._process_single_input(image_input, question))
        return [artifact.model_dump() for artifact in artifacts]

    def _process_single_input(self, image_input: ImageInput, question: str) -> ImageArtifact:
        path = Path(image_input.file_path)
        if not path.exists():
            return ImageArtifact(
                file_path=str(path),
                filename=image_input.filename or path.name,
                document_id=image_input.document_id,
                page_number=image_input.page_number,
                error=f"File not found: {path}",
            )

        vision_result = self.vision_tool.analyze_file(str(path), question=question, mode="qa")
        extracted_text = vision_result.get("text", "") or ""

        artifact = ImageArtifact(
            document_id=image_input.document_id,
            file_path=str(path),
            filename=image_input.filename or path.name,
            page_number=image_input.page_number,
            asset_type="pdf_document" if path.suffix.lower() == ".pdf" else "image",
            modality="image",
            ocr_text=extracted_text,
            extracted_text=extracted_text,
            layout_json=vision_result.get("layout_json") or {
                "engine": "gemini_vlm",
                "model": self.vision_tool.model,
            },
            caption=vision_result.get("caption"),
            confidence=None,
            used_vision=bool(vision_result.get("used_vision")),
            error=vision_result.get("error"),
            metadata={
                **image_input.metadata,
                "source_file": str(path),
                "extraction_engine": "gemini_vlm",
                "vision_model": self.vision_tool.model,
            },
        )
        artifact.asset_id = self._save_artifact(artifact)
        return artifact

    def _save_artifact(self, artifact: ImageArtifact) -> Optional[int]:
        db = get_db_session()
        try:
            record = DocumentAsset(
                document_id=artifact.document_id,
                asset_type=artifact.asset_type,
                modality=artifact.modality,
                file_path=artifact.file_path,
                page_number=artifact.page_number,
                bbox=None,
                ocr_text=artifact.extracted_text or artifact.ocr_text,
                layout_json=artifact.layout_json,
                caption=artifact.caption,
                confidence=artifact.confidence,
                asset_metadata=artifact.metadata,
            )
            db.add(record)
            db.commit()
            db.refresh(record)
            return record.id
        except Exception as exc:
            db.rollback()
            logger.warning("Could not save document asset: %s", exc)
            return None
        finally:
            db.close()


def persist_uploaded_asset(uploaded_file: Any) -> str:
    """Persist a Streamlit uploaded file to the shared asset directory."""
    suffix = Path(getattr(uploaded_file, "name", "asset")).suffix.lower() or ".bin"
    filename = f"{uuid4().hex}{suffix}"
    target = settings.IMAGE_ASSETS_DIR / "uploads" / filename
    target.parent.mkdir(parents=True, exist_ok=True)

    with open(target, "wb") as handle:
        if hasattr(uploaded_file, "getbuffer"):
            handle.write(uploaded_file.getbuffer())
        elif hasattr(uploaded_file, "read"):
            shutil.copyfileobj(uploaded_file, handle)
        else:
            raise ValueError("Unsupported uploaded file object")

    return str(target)
