import logging
from typing import Any, Dict, List, Optional

from src.utils.database import Document, DocumentAsset, get_db_session

logger = logging.getLogger(__name__)


class MetadataTool:
    """Database metadata adapter used by the metadata agent."""

    def get_document_context(self, document_ids: Optional[List[int]]) -> Dict[str, Any]:
        if not document_ids:
            return {"documents": [], "assets": []}

        db = get_db_session()
        try:
            documents = db.query(Document).filter(Document.id.in_(document_ids)).all()
            assets = db.query(DocumentAsset).filter(DocumentAsset.document_id.in_(document_ids)).all()

            return {
                "documents": [
                    {
                        "id": doc.id,
                        "filename": doc.original_filename,
                        "file_type": doc.file_type,
                        "total_chunks": doc.total_chunks,
                        "summary": doc.summary,
                        "metadata": doc.document_metadata or {},
                    }
                    for doc in documents
                ],
                "assets": [
                    {
                        "id": asset.id,
                        "document_id": asset.document_id,
                        "asset_type": asset.asset_type,
                        "modality": asset.modality,
                        "page_number": asset.page_number,
                        "caption": asset.caption,
                        "confidence": asset.confidence,
                        "extracted_text_preview": (asset.ocr_text or "")[:300],
                        "metadata": asset.asset_metadata or {},
                    }
                    for asset in assets
                ],
            }
        except Exception as exc:
            logger.error("Error loading metadata context: %s", exc)
            return {"documents": [], "assets": [], "error": str(exc)}
        finally:
            db.close()
