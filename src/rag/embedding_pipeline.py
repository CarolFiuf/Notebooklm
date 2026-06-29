import logging
from typing import Dict, Any, Tuple, List
from datetime import datetime

from .embedding_service import EmbeddingService
from src.rag.vector_store import QdrantVectorStore
from src.utils.database import get_db_session, DocumentChunk

logger = logging.getLogger(__name__)

class EmbeddingPipeline:
    """Pipeline for processing document embeddings"""
    
    def __init__(self):
        self.embedding_service = EmbeddingService()
        # Use config-only dimension in VectorStore
        self.vector_store = QdrantVectorStore()
    
    def process_document_embeddings(self, document_id: int) -> Dict[str, Any]:
        """
        Generate and store embeddings for a document's chunks
        
        Args:
            document_id: ID of the document to process
            
        Returns:
            Dictionary with processing results
        """
        try:
            logger.info(f"Processing embeddings for document {document_id}")
            start_time = datetime.now()
            
            # Get document chunks from database (filter out empty content)
            chunks_data, texts = self._get_document_chunks(document_id)
            
            if not chunks_data:
                raise ValueError(f"No valid chunks to embed for document {document_id}")
            
            logger.info(f"Generating embeddings for {len(texts)} chunks")

            # Generate dense + sparse embeddings in batches with progress reporting
            dense, sparse = self._generate_embeddings_with_progress(texts)

            # Insert into vector store (named vectors: dense + sparse)
            embedding_ids = self.vector_store.insert_embeddings(
                document_id, chunks_data, dense, sparse
            )

            # Update database with embedding IDs (align by chunk_index of filtered chunks)
            self._update_chunk_embedding_ids(document_id, embedding_ids, chunks_data)

            processing_time = (datetime.now() - start_time).total_seconds()

            result = {
                'document_id': document_id,
                'total_chunks': len(chunks_data),
                'embedding_ids': embedding_ids,
                'embedding_dimension': int(dense.shape[1]) if dense.size else 0,
                'processing_time_seconds': processing_time,
                'success': True
            }
            
            logger.info(f"Embedding processing completed in {processing_time:.2f}s")
            return result
            
        except Exception as e:
            logger.error(f"Error processing embeddings for document {document_id}: {e}")
            return {
                'document_id': document_id,
                'success': False,
                'error': str(e)
            }
    
    def _generate_embeddings_with_progress(self, texts: List[str], batch_size: int = 64):
        """
        Generate dense + sparse embeddings in batches with progress reporting.

        Returns:
            (dense: np.ndarray[n, dim], sparse: List[Dict[int, float]])
        """
        import numpy as np

        total_batches = (len(texts) + batch_size - 1) // batch_size
        dense_parts = []
        sparse_all: List[Dict[int, float]] = []

        logger.info(f"Processing {len(texts)} texts in {total_batches} batches of {batch_size}")

        for i in range(0, len(texts), batch_size):
            batch_num = i // batch_size + 1
            batch_texts = texts[i:i + batch_size]
            batch_start = datetime.now()

            out = self.embedding_service.encode_texts(batch_texts, batch_size=batch_size)
            dense_parts.append(out["dense"])
            sparse_all.extend(out["sparse"])

            batch_time = (datetime.now() - batch_start).total_seconds()
            logger.info(f"Batch {batch_num}/{total_batches} done in {batch_time:.2f}s")

        dense = np.vstack(dense_parts) if dense_parts else np.zeros((0, 0), dtype=np.float32)
        logger.info(f"Total embeddings: dense={dense.shape}, sparse={len(sparse_all)}")
        return dense, sparse_all

    def _get_document_chunks(self, document_id: int) -> Tuple[List[Dict[str, Any]], List[str]]:
        """Get document chunks and texts from database, filtering out empty content"""
        db = get_db_session()
        try:
            chunks = db.query(DocumentChunk).filter(
                DocumentChunk.document_id == document_id
            ).order_by(DocumentChunk.chunk_index).all()
            
            chunks_data = []
            texts = []
            skipped = 0
            
            for chunk in chunks:
                if getattr(chunk, "chunk_role", "text") == "parent":
                    skipped += 1
                    continue

                content = (getattr(chunk, "retrieval_text", None) or chunk.content or "").strip()
                if not content:
                    skipped += 1
                    continue
                metadata = dict(chunk.chunk_metadata or {})
                metadata.setdefault("parent_chunk_id", getattr(chunk, "parent_chunk_id", None))
                metadata.setdefault("chunk_role", getattr(chunk, "chunk_role", "text"))
                metadata.setdefault("modality", getattr(chunk, "modality", "text"))
                metadata.setdefault("structure_path", getattr(chunk, "structure_path", None))
                metadata.setdefault("page_number", getattr(chunk, "page_number", None))
                metadata.setdefault("content_hash", getattr(chunk, "content_hash", None))
                chunks_data.append({
                    'chunk_index': chunk.chunk_index,
                    'content': content,
                    'parent_chunk_id': getattr(chunk, "parent_chunk_id", None),
                    'chunk_role': getattr(chunk, "chunk_role", "text"),
                    'modality': getattr(chunk, "modality", "text"),
                    'structure_path': getattr(chunk, "structure_path", None),
                    'page_number': getattr(chunk, "page_number", None),
                    'content_hash': getattr(chunk, "content_hash", None),
                    'metadata': metadata
                })
                texts.append(content)
            
            if skipped:
                logger.warning(
                    f"Filtered out {skipped} non-embeddable/empty chunk(s) for document {document_id}"
                )
            
            return chunks_data, texts
            
        except Exception as e:
            logger.error(f"Error getting document chunks: {e}")
            raise
        finally:
            db.close()
    
    def _update_chunk_embedding_ids(self, document_id: int, embedding_ids: list, used_chunks: list):
        """Update database chunks with embedding IDs for the filtered set only"""
        db = get_db_session()
        try:
            # Build mapping: chunk_index -> embedding_id
            used_indices = [c.get('chunk_index') for c in used_chunks]
            index_to_embedding = {idx: emb for idx, emb in zip(used_indices, embedding_ids)}

            # Update only matched chunk indices
            chunks = db.query(DocumentChunk).filter(
                DocumentChunk.document_id == document_id,
                DocumentChunk.chunk_index.in_(used_indices)
            ).all()

            updated = 0
            for chunk in chunks:
                emb_id = index_to_embedding.get(chunk.chunk_index)
                if emb_id is not None:
                    chunk.embedding_id = emb_id
                    updated += 1
            
            db.commit()
            logger.info(f"Updated {updated} chunks with embedding IDs (filtered)")
            
        except Exception as e:
            db.rollback()
            logger.error(f"Error updating chunk embedding IDs: {e}")
            raise
        finally:
            db.close()
    
    def delete_document_embeddings(self, document_id: int) -> Dict[str, Any]:
        """Delete all embeddings for a document"""
        try:
            # Delete from vector store
            deleted_count = self.vector_store.delete_by_document_id(document_id)
            
            # Clear embedding IDs from database
            db = get_db_session()
            try:
                chunks = db.query(DocumentChunk).filter(
                    DocumentChunk.document_id == document_id
                ).all()
                
                for chunk in chunks:
                    chunk.embedding_id = None
                
                db.commit()
                db_updated_count = len(chunks)
                
            except Exception as e:
                db.rollback()
                raise e
            finally:
                db.close()
            
            return {
                'document_id': document_id,
                'deleted_from_vector_store': deleted_count,
                'updated_in_database': db_updated_count,
                'success': True
            }
            
        except Exception as e:
            logger.error(f"Error deleting embeddings for document {document_id}: {e}")
            return {
                'document_id': document_id,
                'success': False,
                'error': str(e)
            }

# ===================================
# Convenience function for backward compatibility
# ===================================
def process_document_embeddings(document_id: int) -> Dict[str, Any]:
    """
    Generate and store embeddings for a document's chunks using Qdrant
    
    Args:
        document_id: ID of the document to process
        
    Returns:
        Dictionary with processing results
    """
    pipeline = EmbeddingPipeline()
    return pipeline.process_document_embeddings(document_id)
