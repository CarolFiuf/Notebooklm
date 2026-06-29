import logging
from pathlib import Path
from typing import Dict, Any, List, Optional
from datetime import datetime
from sqlalchemy.exc import IntegrityError

from config.settings import settings
from src.utils.exceptions import DocumentProcessingError, UnsupportedFileTypeError
from src.utils.database import get_db_session, Document, DocumentChunk, DocumentAsset
from src.utils.file_utils import generate_file_hash, get_file_info
from src.processing.parsers import MinerUParser
from src.processing.chunker import StructureAwareChunker

logger = logging.getLogger(__name__)


def _build_token_counter():
    """BGE-M3 tokenizer-based counter; falls back to heuristic if unavailable."""
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(settings.EMBEDDING_MODEL_NAME)
        return lambda s: len(tok.encode(s, add_special_tokens=False))
    except Exception as exc:  # transformers/model not available → heuristic
        logger.info("BGE-M3 tokenizer unavailable (%s); using heuristic token count", exc)
        return None


class DocumentProcessor:
    """Main document processing pipeline: MinerU parse → structure-aware chunking."""

    def __init__(self):
        self.parser = MinerUParser()
        self.chunker = StructureAwareChunker(
            token_count=_build_token_counter(),
            target_child_tokens=settings.CHUNK_CHILD_TOKENS,
            child_overlap_tokens=settings.CHUNK_OVERLAP_TOKENS,
            target_parent_tokens=settings.CHUNK_PARENT_TOKENS,
        )
        self._contextualizer = None  # lazily built only if CONTEXTUAL_RETRIEVAL is on
        logger.info(
            "DocumentProcessor initialized (MinerU backend=%s, contextual=%s)",
            self.parser.backend, settings.CONTEXTUAL_RETRIEVAL,
        )

    def _apply_contextual_retrieval(self, chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Contextual Retrieval (spec §5.6.6): prepend parent-derived context to each
        embedded chunk's retrieval_text. No-op unless settings.CONTEXTUAL_RETRIEVAL."""
        if not settings.CONTEXTUAL_RETRIEVAL or not chunks:
            return chunks
        if self._contextualizer is None:
            from src.serving.llm_service import LlamaCppService
            from src.processing.contextualizer import Contextualizer
            self._contextualizer = Contextualizer(
                LlamaCppService(), max_tokens=settings.CONTEXTUAL_CONTEXT_MAX_TOKENS
            )
        parents = {
            c["parent_key"]: c["content"]
            for c in chunks
            if c.get("chunk_role") == "parent" and c.get("parent_key")
        }
        for c in chunks:
            if c.get("chunk_role") not in ("child", "text"):
                continue  # parents are not embedded
            parent_text = parents.get(c.get("parent_key"), "")
            prefix = self._contextualizer.contextualize(
                c.get("content", ""), parent_text, c.get("structure_path")
            )
            if prefix:
                base = c.get("retrieval_text") or c.get("content", "")
                c["retrieval_text"] = f"{prefix}\n{base}"
        return chunks
    
    def process_document(self, file_path: str, original_filename: str) -> Dict[str, Any]:
        """
        Process document through the complete pipeline
        
        Args:
            file_path: Path to the uploaded file
            original_filename: Original filename from user
            
        Returns:
            Dict containing processing results
        """
        try:
            start_time = datetime.now()
            logger.info(f"Starting document processing: {original_filename}")
            
            # Step 1: Validate file
            file_info = self._validate_file(file_path, original_filename)
            
            # Step 2: Check if document already exists
            existing_doc = self._check_existing_document(file_path, original_filename)
            if existing_doc:
                logger.info(f"Document already exists with ID: {existing_doc['id']}")
                return existing_doc
            
            # Step 3: Parse with MinerU → normalized blocks
            parse = self.parser.parse(file_path)

            # Step 4: Structure-aware parent-child chunking (+ image assets)
            doc_metadata = {
                'original_filename': original_filename,
                'file_type': file_info['file_type'],
            }
            chunks, assets = self.chunker.build(parse.blocks, doc_metadata=doc_metadata)

            # Contextual Retrieval (spec §5.6.6) — no-op unless enabled.
            chunks = self._apply_contextual_retrieval(chunks)

            # Resolve relative MinerU image paths against the parser output dir.
            if parse.output_dir:
                for asset in assets:
                    fp = asset.get('file_path')
                    if fp and not Path(fp).is_absolute():
                        asset['file_path'] = str(Path(parse.output_dir) / fp)

            # Step 5: Generate unique filename with timestamp
            file_hash = generate_file_hash(file_path)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            unique_filename = f"{file_hash}_{timestamp}_{original_filename}"

            # Step 6: Prepare result
            processing_time = (datetime.now() - start_time).total_seconds()

            result = {
                'filename': unique_filename,
                'original_filename': original_filename,
                'file_path': file_path,
                'file_size': file_info['size'],
                'file_type': file_info['file_type'],
                'chunks': chunks,
                'assets': assets,
                'metadata': {
                    **file_info,
                    'parser': 'mineru',
                    'mineru_backend': self.parser.backend,
                    'mineru_output_dir': parse.output_dir,
                    'processing_time_seconds': processing_time,
                    'processed_at': datetime.now().isoformat()
                },
                'total_chunks': len(chunks),
                'processing_status': 'completed'
            }

            logger.info(f"Document processing completed in {processing_time:.2f}s: "
                       f"{len(chunks)} chunks, {len(assets)} assets")

            return result
            
        except Exception as e:
            logger.error(f"Error processing document {original_filename}: {e}")
            raise DocumentProcessingError(f"Processing failed: {e}")
    
    def _check_existing_document(self, file_path: str, original_filename: str) -> Optional[Dict[str, Any]]:
        """Check if document with same content already exists"""
        try:
            file_hash = generate_file_hash(file_path)
            
            db = get_db_session()
            try:
                # Look for existing document with same file hash pattern
                existing_docs = db.query(Document).filter(
                    Document.filename.like(f"{file_hash}_%"),
                    Document.original_filename == original_filename
                ).first()
                
                if existing_docs:
                    logger.info(f"Found existing document: {existing_docs.id}")
                    return {
                        'id': existing_docs.id,
                        'filename': existing_docs.filename,
                        'original_filename': existing_docs.original_filename,
                        'file_path': existing_docs.file_path,
                        'file_size': existing_docs.file_size,
                        'file_type': existing_docs.file_type,
                        'total_chunks': existing_docs.total_chunks,
                        'processing_status': existing_docs.processing_status,
                        'metadata': existing_docs.document_metadata,
                        'already_exists': True
                    }
                
                return None
                
            finally:
                db.close()
                
        except Exception as e:
            logger.error(f"Error checking existing document: {e}")
            return None
    
    def _validate_file(self, file_path: str, original_filename: str) -> Dict[str, Any]:
        """Validate file and extract basic information"""
        path = Path(file_path)
        
        # Check if file exists
        if not path.exists():
            raise DocumentProcessingError(f"File not found: {file_path}")
        
        # Check file type
        file_extension = path.suffix.lower()
        if file_extension not in settings.SUPPORTED_FORMATS:
            raise UnsupportedFileTypeError(
                f"Unsupported file type: {file_extension}. "
                f"Supported: {', '.join(settings.SUPPORTED_FORMATS)}"
            )
        
        # Get file info
        file_info = get_file_info(file_path)
        file_info['file_type'] = file_extension
        
        # Check file size
        max_size_bytes = settings.MAX_FILE_SIZE_MB * 1024 * 1024
        if file_info['size'] > max_size_bytes:
            raise DocumentProcessingError(
                f"File too large: {file_info['size_mb']}MB > {settings.MAX_FILE_SIZE_MB}MB"
            )
        
        # Check if file is readable
        if not file_info['is_readable']:
            raise DocumentProcessingError(f"File is not readable: {file_path}")
        
        return file_info

    def save_to_database(self, processed_doc: Dict[str, Any]) -> int:
        """
        🔧 FIXED: Save processed document and chunks with optimized bulk insert

        Optimizations:
        - Use bulk_insert_mappings for large chunk sets (>100 chunks)
        - Batch commits to reduce transaction overhead
        - Better error handling and rollback
        """

        # If document already exists, return its ID
        if processed_doc.get('already_exists'):
            return processed_doc['id']

        db = get_db_session()
        try:
            logger.info(f"Saving document to database: {processed_doc['original_filename']}")

            # Create document record
            doc_record = Document(
                filename=processed_doc['filename'],
                original_filename=processed_doc['original_filename'],
                file_path=processed_doc['file_path'],
                file_size=processed_doc['file_size'],
                file_type=processed_doc['file_type'],
                processing_status="processing",
                total_chunks=processed_doc['total_chunks'],
                document_metadata=processed_doc['metadata']
            )

            db.add(doc_record)

            try:
                db.flush()  # Get the ID without committing
            except IntegrityError as e:
                if "duplicate key value violates unique constraint" in str(e):
                    db.rollback()
                    logger.warning(f"Document filename already exists, attempting to find existing record")

                    # Try to find the existing document
                    existing_doc = db.query(Document).filter(
                        Document.filename == processed_doc['filename']
                    ).first()

                    if existing_doc:
                        logger.info(f"Found existing document with ID: {existing_doc.id}")
                        return existing_doc.id
                    else:
                        # Generate a new unique filename with milliseconds
                        import time
                        timestamp_ms = int(time.time() * 1000)
                        file_hash = processed_doc['filename'].split('_')[0]
                        new_filename = f"{file_hash}_{timestamp_ms}_{processed_doc['original_filename']}"

                        doc_record.filename = new_filename
                        processed_doc['filename'] = new_filename

                        db.add(doc_record)
                        db.flush()
                        logger.info(f"Created new document with filename: {new_filename}")
                else:
                    raise e

            chunks_count = len(processed_doc['chunks'])
            self._save_chunks(db, doc_record.id, processed_doc['chunks'])

            # Update processing status
            doc_record.processing_status = "completed"

            # Persist image/figure assets extracted by MinerU (for KIE/M2 & multimodal/M4).
            for asset in processed_doc.get('assets') or []:
                sp = asset.get('structure_path') or {}
                db.add(DocumentAsset(
                    document_id=doc_record.id,
                    asset_type=asset.get('asset_type', 'image'),
                    modality=asset.get('modality', 'image'),
                    file_path=asset.get('file_path'),
                    page_number=asset.get('page_number'),
                    bbox=asset.get('bbox'),
                    caption=asset.get('caption'),
                    layout_json=sp or None,
                    asset_metadata={
                        'source': 'mineru',
                        'original_filename': processed_doc.get('original_filename'),
                    },
                ))

            # Commit all changes
            db.commit()
            db.refresh(doc_record)

            logger.info(f"Document saved successfully with ID: {doc_record.id} ({chunks_count} chunks)")
            return doc_record.id

        except Exception as e:
            db.rollback()
            logger.error(f"Error saving document to database: {e}")
            raise DocumentProcessingError(f"Database save failed: {e}")
        finally:
            db.close()

    def _save_chunks(self, db: Any, document_id: int, chunks: List[Dict[str, Any]]) -> None:
        """Persist chunks while preserving parent-child relationships."""
        has_parent_child = any(
            chunk.get('chunk_role') in {'parent', 'child'} or chunk.get('parent_key')
            for chunk in chunks
        )

        if has_parent_child:
            logger.info(f"Using relationship-aware insert for {len(chunks)} parent/child chunks")
            parent_ids: Dict[str, int] = {}

            for chunk in chunks:
                if chunk.get('chunk_role') != 'parent':
                    continue
                record = DocumentChunk(**self._chunk_record_kwargs(document_id, chunk, parent_chunk_id=None))
                db.add(record)
                db.flush()
                parent_key = chunk.get('parent_key')
                if parent_key:
                    parent_ids[str(parent_key)] = record.id

            for chunk in chunks:
                if chunk.get('chunk_role') == 'parent':
                    continue
                parent_key = chunk.get('parent_key')
                parent_id = parent_ids.get(str(parent_key)) if parent_key else None
                db.add(DocumentChunk(**self._chunk_record_kwargs(document_id, chunk, parent_chunk_id=parent_id)))
            return

        if len(chunks) > 100:
            logger.info(f"Using bulk insert for {len(chunks)} chunks")
            chunk_mappings = [
                self._chunk_record_kwargs(document_id, chunk, parent_chunk_id=None)
                for chunk in chunks
            ]
            batch_size = 500
            for i in range(0, len(chunk_mappings), batch_size):
                batch = chunk_mappings[i:i + batch_size]
                db.bulk_insert_mappings(DocumentChunk, batch)
                logger.debug(f"Inserted batch {i//batch_size + 1}/{(len(chunk_mappings)-1)//batch_size + 1}")
            return

        logger.info(f"Using add_all for {len(chunks)} chunks")
        db.add_all(
            DocumentChunk(**self._chunk_record_kwargs(document_id, chunk, parent_chunk_id=None))
            for chunk in chunks
        )

    def _chunk_record_kwargs(
        self,
        document_id: int,
        chunk: Dict[str, Any],
        parent_chunk_id: Optional[int],
    ) -> Dict[str, Any]:
        return {
            'document_id': document_id,
            'parent_chunk_id': parent_chunk_id,
            'chunk_index': chunk['chunk_index'],
            'chunk_role': chunk.get('chunk_role') or 'text',
            'modality': chunk.get('modality') or 'text',
            'content': chunk.get('content') or '',
            'retrieval_text': chunk.get('retrieval_text'),
            'structure_path': chunk.get('structure_path'),
            'page_number': chunk.get('page_number'),
            'content_hash': chunk.get('content_hash'),
            'chunk_metadata': chunk.get('metadata') or {},
        }
    
# Convenience function
def process_and_save_document(file_path: str, original_filename: str) -> int:
    """Process document and save to database"""
    processor = DocumentProcessor()
    processed_doc = processor.process_document(file_path, original_filename)
    document_id = processor.save_to_database(processed_doc)
    return document_id
