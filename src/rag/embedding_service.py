"""
Embedding service — BGE-M3 (dense + sparse), spec §5.6.

One model produces both a dense vector (1024-d) and a sparse lexical vector, so
hybrid search lives natively in Qdrant (no separate in-memory BM25). Concurrency is
bounded by a semaphore.

Returned shapes:
  encode_texts(texts) -> {"dense": np.ndarray[n, 1024], "sparse": List[Dict[int, float]]}
  encode_query(text)  -> {"dense": np.ndarray[1024],    "sparse": Dict[int, float]}
"""
import logging
import os
import threading
import time
from collections import deque
from datetime import datetime
from typing import Any, Dict, List

import numpy as np

from config.settings import settings
from src.utils.exceptions import EmbeddingGenerationError

logger = logging.getLogger(__name__)


class EmbeddingService:
    """BGE-M3 dense + sparse embeddings with bounded concurrency."""

    def __init__(self, max_concurrent_requests: int = None):
        self.model_name = settings.EMBEDDING_MODEL_NAME
        self.model = None
        self.embedding_dim = None
        self.device = None

        cpu_count = os.cpu_count() or 4
        self.max_concurrent = max_concurrent_requests or max(cpu_count // 2, 4)
        self._semaphore = threading.Semaphore(self.max_concurrent)
        self._lock = threading.Lock()
        self._active_requests = 0
        self._total_requests = 0
        self._queue_wait_times = deque(maxlen=100)

        self._initialize_model()

    def _initialize_model(self):
        try:
            import torch
            from FlagEmbedding import BGEM3FlagModel

            use_cuda = torch.cuda.is_available()
            self.device = "cuda" if use_cuda else "cpu"
            logger.info("Loading BGE-M3 embedding model: %s on %s", self.model_name, self.device)
            start = datetime.now()
            self.model = BGEM3FlagModel(self.model_name, use_fp16=use_cuda)
            self.embedding_dim = int(settings.EMBEDDING_DIMENSION)
            logger.info("BGE-M3 loaded in %.2fs (dim=%d)",
                        (datetime.now() - start).total_seconds(), self.embedding_dim)
        except Exception as e:
            logger.error("Error loading BGE-M3 model: %s", e)
            raise EmbeddingGenerationError(f"Failed to load embedding model: {e}")

    @staticmethod
    def _to_sparse(lexical_weights: Dict[Any, float]) -> Dict[int, float]:
        """Convert BGE-M3 lexical_weights (token-id str → weight) to {int: float}."""
        out: Dict[int, float] = {}
        for k, v in (lexical_weights or {}).items():
            try:
                fv = float(v)
            except (TypeError, ValueError):
                continue
            if fv > 0:
                out[int(k)] = fv
        return out

    def encode_texts(
        self,
        texts: List[str],
        batch_size: int = 12,
    ) -> Dict[str, Any]:
        wait_start = time.time()
        if not self._semaphore.acquire(blocking=True, timeout=300):
            raise EmbeddingGenerationError("Failed to acquire embedding slot within 5 minutes")
        wait = time.time() - wait_start
        tracked = False
        try:
            with self._lock:
                self._active_requests += 1
                self._total_requests += 1
                self._queue_wait_times.append(wait)
                tracked = True

            non_empty = [t.strip() for t in texts if t and t.strip()]
            if not non_empty:
                return {"dense": np.zeros((0, self.embedding_dim), dtype=np.float32), "sparse": []}

            out = self.model.encode(
                non_empty,
                batch_size=batch_size,
                return_dense=True,
                return_sparse=True,
                return_colbert_vecs=False,
            )
            dense = np.asarray(out["dense_vecs"], dtype=np.float32)
            sparse = [self._to_sparse(w) for w in out["lexical_weights"]]
            return {"dense": dense, "sparse": sparse}

        except Exception as e:
            logger.error("Error generating embeddings: %s", e)
            raise EmbeddingGenerationError(f"Embedding generation failed: {e}")
        finally:
            self._semaphore.release()
            if tracked:
                with self._lock:
                    self._active_requests -= 1

    def encode_query(self, text: str) -> Dict[str, Any]:
        if not text or not text.strip():
            raise EmbeddingGenerationError("Empty query text")
        res = self.encode_texts([text], batch_size=1)
        return {"dense": res["dense"][0], "sparse": res["sparse"][0]}

    def get_model_info(self) -> Dict[str, Any]:
        avg_wait = (sum(self._queue_wait_times) / len(self._queue_wait_times)
                    if self._queue_wait_times else 0.0)
        return {
            "model_name": self.model_name,
            "device": self.device,
            "embedding_dimension": self.embedding_dim,
            "is_loaded": self.model is not None,
            "produces": ["dense", "sparse"],
            "concurrency": {
                "max_concurrent": self.max_concurrent,
                "active_requests": self._active_requests,
                "total_requests": self._total_requests,
                "avg_wait_time_s": round(avg_wait, 3),
            },
        }
