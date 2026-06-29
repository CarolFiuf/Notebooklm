"""
Qdrant vector store — named vectors (dense + sparse) with native hybrid search.

Collection `text_chunks` holds two vector spaces per point:
  - "dense"  : BGE-M3 dense (cosine)
  - "sparse" : BGE-M3 lexical (Contextual BM25 replacement)

Hybrid search uses the Query API: prefetch(dense) + prefetch(sparse) → RRF fusion,
removing the old in-memory BM25 / EnsembleRetriever. Image vectors (M4) live in a
separate collection, so adding them never re-indexes text.
"""
import logging
import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional

import numpy as np
from qdrant_client import QdrantClient, models

from config.settings import settings
from src.utils.exceptions import VectorStoreError

logger = logging.getLogger(__name__)

DENSE = "dense"
SPARSE = "sparse"


class QdrantVectorStore:
    """Qdrant integration with dense+sparse named vectors and RRF hybrid search."""

    def __init__(self):
        self.host = settings.QDRANT_HOST
        self.port = settings.QDRANT_PORT
        self.collection_name = settings.QDRANT_COLLECTION_NAME
        self.embedding_dim = int(settings.EMBEDDING_DIMENSION)
        self.api_key = settings.QDRANT_API_KEY
        self.client: Optional[QdrantClient] = None
        self._connect()
        self._ensure_collection()

    # ------------------------------------------------------------------ setup

    def _connect(self):
        try:
            kwargs = dict(host=self.host, port=self.port, timeout=10)
            if self.api_key:
                kwargs.update(api_key=self.api_key, https=settings.QDRANT_USE_HTTPS)
            self.client = QdrantClient(**kwargs)
            self.client.get_collections()
            logger.info("Connected to Qdrant at %s:%s", self.host, self.port)
        except Exception as e:
            logger.error("Failed to connect to Qdrant: %s", e)
            raise VectorStoreError(f"Qdrant connection failed: {e}")

    def _ensure_collection(self):
        try:
            names = [c.name for c in self.client.get_collections().collections]
            if self.collection_name in names:
                logger.info("Collection '%s' already exists", self.collection_name)
                return
            logger.info("Creating collection '%s' (dense+sparse)", self.collection_name)
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config={
                    DENSE: models.VectorParams(size=self.embedding_dim, distance=models.Distance.COSINE),
                },
                sparse_vectors_config={
                    SPARSE: models.SparseVectorParams(),
                },
            )
        except Exception as e:
            logger.error("Error initializing collection: %s", e)
            raise VectorStoreError(f"Collection initialization failed: {e}")

    # ----------------------------------------------------------------- insert

    def insert_embeddings(
        self,
        document_id: int,
        chunks_data: List[Dict[str, Any]],
        dense: np.ndarray,
        sparse: List[Dict[int, float]],
    ) -> List[str]:
        if not chunks_data:
            return []
        if not (len(chunks_data) == len(dense) == len(sparse)):
            raise VectorStoreError(
                f"Length mismatch: chunks={len(chunks_data)}, dense={len(dense)}, sparse={len(sparse)}"
            )

        now = datetime.now().isoformat()
        points: List[models.PointStruct] = []
        point_ids: List[str] = []
        for i, chunk in enumerate(chunks_data):
            chunk_index = int(chunk.get("chunk_index", i))
            pid = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"doc:{document_id}:chunk:{chunk_index}"))
            point_ids.append(pid)
            sv = sparse[i] or {}
            points.append(models.PointStruct(
                id=pid,
                vector={
                    DENSE: np.asarray(dense[i], dtype=np.float32).tolist(),
                    SPARSE: models.SparseVector(indices=list(sv.keys()), values=list(sv.values())),
                },
                payload=self._prepare_payload(document_id, chunk, now),
            ))

        try:
            batch = 256
            for i in range(0, len(points), batch):
                self.client.upsert(self.collection_name, points=points[i:i + batch], wait=True)
            logger.info("Inserted %d points for document %d", len(point_ids), document_id)
            return point_ids
        except Exception as e:
            logger.error("Error inserting embeddings: %s", e)
            raise VectorStoreError(f"Embedding insertion failed: {e}")

    def _prepare_payload(self, document_id: int, chunk: Dict[str, Any], now: str) -> Dict[str, Any]:
        content = str(chunk.get("content", ""))[:30000]
        metadata = chunk.get("metadata") if isinstance(chunk.get("metadata"), dict) else {}
        clean_meta: Dict[str, Any] = {}
        import json
        for k, v in metadata.items():
            if isinstance(v, (str, int, float, bool, type(None))):
                clean_meta[k] = v
            else:
                try:
                    json.dumps(v)
                    clean_meta[k] = v
                except Exception:
                    clean_meta[k] = str(v)

        payload: Dict[str, Any] = {
            "document_id": int(document_id),
            "chunk_index": int(chunk.get("chunk_index", 0)),
            "content": content,
            "metadata": clean_meta,
            "created_at": now,
        }
        for key in ("modality", "page_number", "parent_chunk_id", "chunk_role",
                    "structure_path", "content_hash", "asset_id", "bbox"):
            value = chunk.get(key)
            if value is None:
                value = clean_meta.get(key)
            if value is not None:
                payload[key] = value
        return payload

    # ----------------------------------------------------------------- search

    def _doc_filter(self, document_ids: Optional[List[int]]) -> Optional[models.Filter]:
        if not document_ids:
            return None
        return models.Filter(must=[
            models.FieldCondition(key="document_id", match=models.MatchAny(any=list(document_ids)))
        ])

    def hybrid_search(
        self,
        query_dense: np.ndarray,
        query_sparse: Dict[int, float],
        top_k: int = 5,
        document_ids: Optional[List[int]] = None,
        prefetch_limit: int = 50,
    ) -> List[Dict[str, Any]]:
        """Dense + sparse prefetch → RRF fusion."""
        try:
            sv = query_sparse or {}
            resp = self.client.query_points(
                collection_name=self.collection_name,
                prefetch=[
                    models.Prefetch(
                        query=np.asarray(query_dense, dtype=np.float32).tolist(),
                        using=DENSE, limit=prefetch_limit,
                    ),
                    models.Prefetch(
                        query=models.SparseVector(indices=list(sv.keys()), values=list(sv.values())),
                        using=SPARSE, limit=prefetch_limit,
                    ),
                ],
                query=models.FusionQuery(fusion=models.Fusion.RRF),
                query_filter=self._doc_filter(document_ids),
                limit=top_k,
                with_payload=True,
                with_vectors=False,
            )
            return [self._to_result(p) for p in resp.points]
        except Exception as e:
            logger.error("Error in hybrid search: %s", e)
            raise VectorStoreError(f"Search failed: {e}")

    @staticmethod
    def _to_result(point: Any) -> Dict[str, Any]:
        payload = point.payload or {}
        return {
            "id": str(point.id),
            "document_id": payload.get("document_id"),
            "chunk_index": payload.get("chunk_index"),
            "content": payload.get("content", ""),
            "metadata": payload.get("metadata", {}),
            "score": float(point.score) if point.score is not None else 0.0,
            "modality": payload.get("modality"),
            "page_number": payload.get("page_number"),
            "parent_chunk_id": payload.get("parent_chunk_id"),
            "chunk_role": payload.get("chunk_role"),
            "structure_path": payload.get("structure_path"),
            "content_hash": payload.get("content_hash"),
            "asset_id": payload.get("asset_id"),
            "bbox": payload.get("bbox"),
        }

    # --------------------------------------------------------------- maintain

    def delete_by_document_id(self, document_id: int) -> int:
        try:
            flt = models.Filter(must=[
                models.FieldCondition(key="document_id", match=models.MatchValue(value=document_id))
            ])
            try:
                count = int(getattr(self.client.count(self.collection_name, count_filter=flt, exact=True), "count", 0) or 0)
            except Exception:
                count = 0
            self.client.delete(self.collection_name, points_selector=models.FilterSelector(filter=flt), wait=True)
            logger.info("Deleted points for document %d", document_id)
            return count
        except Exception as e:
            logger.error("Error deleting document %d: %s", document_id, e)
            raise VectorStoreError(f"Delete failed: {e}")

    def get_collection_stats(self) -> Dict[str, Any]:
        try:
            info = self.client.get_collection(self.collection_name)
            return {
                "collection_name": self.collection_name,
                "points_count": info.points_count or 0,
                "status": info.status.value,
            }
        except Exception as e:
            logger.error("Error getting collection stats: %s", e)
            return {"error": str(e)}

    def health_check(self) -> bool:
        try:
            self.client.get_collections()
            return True
        except Exception as e:
            logger.error("Qdrant health check failed: %s", e)
            return False
