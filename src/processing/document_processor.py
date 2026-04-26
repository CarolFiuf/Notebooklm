import os
import logging
from pathlib import Path
from typing import Dict, Any, List, Optional
from datetime import datetime
from sqlalchemy.exc import IntegrityError

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.docstore.document import Document as LangChainDocument

from config.settings import settings
from config.settings import LEGAL_CHUNKING_CONFIG
from src.utils.exceptions import DocumentProcessingError, UnsupportedFileTypeError
from src.utils.database import get_db_session, Document, DocumentChunk, DocumentAsset
from src.utils.models import DocumentCreate
from src.utils.file_utils import generate_file_hash, generate_content_hash, get_file_info
from src.utils.legal_extractor import VietnameseLegalExtractor
from src.agents.tools.vision_tools import VisionTool
from .extractors import PDFExtractor, TextExtractor, WordExtractor, ImageExtractor

logger = logging.getLogger(__name__)

class DocumentProcessor:
    """Main document processing pipeline - Enhanced for Vietnamese Legal Documents"""

    def __init__(self, use_legal_chunking: bool = True):
        # Initialize extractors
        self.pdf_extractor = PDFExtractor()
        self.text_extractor = TextExtractor()
        self.word_extractor = WordExtractor()
        self.image_extractor = ImageExtractor()

        # Initialize legal extractor for Vietnamese legal documents
        self.legal_extractor = VietnameseLegalExtractor()
        self.use_legal_chunking = use_legal_chunking

        # Initialize text splitter with legal-specific config
        chunk_size = LEGAL_CHUNKING_CONFIG['chunk_size'] if use_legal_chunking else settings.CHUNK_SIZE
        chunk_overlap = LEGAL_CHUNKING_CONFIG['chunk_overlap'] if use_legal_chunking else settings.CHUNK_OVERLAP

        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ".", "!", "?", ",", " ", ""],
            length_function=len
        )

        # Supported file types mapping
        self.extractors = {
            '.pdf': self.pdf_extractor,
            '.txt': self.text_extractor,
            '.md': self.text_extractor,
            '.docx': self.word_extractor,
            '.doc': self.word_extractor,
            '.png': self.image_extractor,
            '.jpg': self.image_extractor,
            '.jpeg': self.image_extractor,
            '.webp': self.image_extractor,
            '.heic': self.image_extractor,
            '.heif': self.image_extractor,
        }

        logger.info(f"DocumentProcessor initialized with legal_chunking={use_legal_chunking}, "
                   f"chunk_size={chunk_size}, overlap={chunk_overlap}")
    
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
            
            # Step 3: Extract text
            text_content, extraction_metadata = self._extract_text(
                file_path, file_info['file_type']
            )
            original_extraction_metadata = extraction_metadata.copy() if isinstance(extraction_metadata, dict) else {}

            if file_info['file_type'] == '.pdf' and len((text_content or '').strip()) < 100:
                gemini_text, gemini_metadata = self._extract_scan_pdf_with_gemini(file_path)
                if gemini_text.strip():
                    text_content = gemini_text
                    original_extraction_metadata.update(gemini_metadata)

            # Step 3.5: Extract legal metadata if enabled (simplified - only essential fields)
            legal_metadata = {}
            if self.use_legal_chunking and text_content:
                legal_metadata = self.legal_extractor.extract_metadata(text_content)

                # Keep multimodal extraction metadata, then add essential legal metadata.
                extraction_metadata = original_extraction_metadata.copy()
                extraction_metadata.update(legal_metadata)
                extraction_metadata['is_legal_document'] = bool(legal_metadata.get('document_type'))

                logger.info(f"Legal metadata extracted: {legal_metadata.get('document_type')} - "
                           f"{legal_metadata.get('document_number')}")
            else:
                extraction_metadata = original_extraction_metadata

            # Step 4: Create chunks
            chunks = self._create_chunks(text_content, extraction_metadata)
            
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
                'text_content': text_content,
                'chunks': chunks,
                'metadata': {
                    **extraction_metadata,
                    **file_info,
                    'processing_time_seconds': processing_time,
                    'processed_at': datetime.now().isoformat()
                },
                'total_chunks': len(chunks),
                'processing_status': 'completed'
            }
            
            logger.info(f"Document processing completed in {processing_time:.2f}s: "
                       f"{len(chunks)} chunks created")
            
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
    
    def _extract_text(self, file_path: str, file_type: str) -> tuple[str, Dict[str, Any]]:
        """Extract text using appropriate extractor"""
        extractor = self.extractors.get(file_type)
        
        if not extractor:
            raise UnsupportedFileTypeError(f"No extractor available for {file_type}")
        
        try:
            return extractor.extract_text(file_path)
        except Exception as e:
            logger.error(f"Text extraction failed for {file_path}: {e}")
            raise DocumentProcessingError(f"Text extraction failed: {e}")

    def _extract_scan_pdf_with_gemini(self, file_path: str) -> tuple[str, Dict[str, Any]]:
        """Fallback scanned-PDF extraction through Gemini VLM."""
        try:
            vision_tool = VisionTool()
            result = vision_tool.extract_document_text(file_path)
            if result.get('error'):
                logger.warning(f"Gemini VLM PDF fallback failed: {result['error']}")
                return "", {}

            text = result.get('text', '') or result.get('caption', '') or ''
            metadata = {
                "modality": "image",
                "layout_type": "vlm_extraction",
                "ocr_confidence": None,
                "extraction_engine": "gemini_vlm",
                "vision_model": vision_tool.model,
                "image_artifact": {
                    "asset_type": "pdf_document",
                    "modality": "image",
                    "file_path": file_path,
                    "page_number": None,
                    "ocr_text": text,
                    "extracted_text": text,
                    "layout_json": result.get("layout_json") or {
                        "engine": "gemini_vlm",
                        "model": vision_tool.model,
                    },
                    "caption": result.get("caption"),
                    "confidence": None,
                },
            }
            logger.info(f"Gemini VLM extracted {len(text)} chars from scanned PDF")
            return text, metadata
        except Exception as exc:
            logger.warning(f"Gemini VLM PDF fallback failed: {exc}")
            return "", {}
    
    def _create_chunks(self, text: str, metadata: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Create text chunks using legal-aware chunking or standard chunking

        For Vietnamese legal documents, uses structure-aware chunking (Điều, Khoản, etc.)
        For other documents, uses standard RecursiveCharacterTextSplitter
        """
        try:
            if not text.strip():
                logger.warning("Empty text provided for chunking")
                return []

            # Check if this is a legal document and use legal chunking
            is_legal_doc = metadata.get('is_legal_document', False)

            if self.use_legal_chunking and is_legal_doc:
                logger.info("Using legal structure-aware chunking")
                return self._create_legal_chunks(text, metadata)
            else:
                logger.info("Using standard chunking")
                return self._create_standard_chunks(text, metadata)

        except Exception as e:
            logger.error(f"Error creating chunks: {e}")
            raise DocumentProcessingError(f"Chunk creation failed: {e}")

    def _create_legal_chunks(self, text: str, metadata: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Create parent/child chunks using Vietnamese legal structure."""
        try:
            chunk_size = LEGAL_CHUNKING_CONFIG['chunk_size']
            chunk_overlap = LEGAL_CHUNKING_CONFIG['chunk_overlap']
            structure = self.legal_extractor.extract_structure(text)

            if not structure.get('articles'):
                return self._create_standard_chunks(text, metadata)

            chunk_list = []
            chunk_index = 0
            articles = structure['articles']

            for i, article in enumerate(articles):
                start = article['position']
                end = articles[i + 1]['position'] if i + 1 < len(articles) else len(text)
                article_content = text[start:end].strip()
                if len(article_content) < 100:
                    continue

                parent_chapter = self.legal_extractor._find_parent_structure(article['position'], structure['chapters'])
                parent_section = self.legal_extractor._find_parent_structure(article['position'], structure['sections'])
                parent_key = f"article:{article['number']}"
                legal_path = {
                    'chapter': parent_chapter['number'] if parent_chapter else None,
                    'section': parent_section['number'] if parent_section else None,
                    'article': article['number'],
                }

                parent_metadata = {
                    **metadata,
                    'chunk_size': len(article_content),
                    'chunk_id': f"chunk_{chunk_index}",
                    'chunk_hash': generate_content_hash(article_content),
                    'chunk_type': 'article_parent',
                    'chunk_role': 'parent',
                    'parent_key': parent_key,
                    **legal_path,
                }
                chunk_list.append({
                    'chunk_index': chunk_index,
                    'content': article_content,
                    'retrieval_text': None,
                    'chunk_role': 'parent',
                    'parent_key': parent_key,
                    'legal_path': legal_path,
                    'content_hash': generate_content_hash(article_content),
                    'metadata': parent_metadata,
                })
                chunk_index += 1

                if len(article_content) <= chunk_size:
                    child_chunks = [{'content': article_content, 'type': 'article_child'}]
                else:
                    child_chunks = self.legal_extractor._split_long_article(
                        article_content,
                        chunk_size,
                        chunk_overlap,
                        start_position=start
                    )

                for child in child_chunks:
                    child_content = child.get('content', '').strip()
                    if len(child_content) < 80:
                        continue
                    child_metadata = {
                        **metadata,
                        'chunk_size': len(child_content),
                        'chunk_id': f"chunk_{chunk_index}",
                        'chunk_hash': generate_content_hash(child_content),
                        'chunk_type': child.get('type', 'article_child'),
                        'chunk_role': 'child',
                        'parent_key': parent_key,
                        **legal_path,
                    }
                    retrieval_text = self._build_child_retrieval_text(child_content, legal_path, metadata)
                    chunk_list.append({
                        'chunk_index': chunk_index,
                        'content': child_content,
                        'retrieval_text': retrieval_text,
                        'chunk_role': 'child',
                        'parent_key': parent_key,
                        'legal_path': legal_path,
                        'content_hash': generate_content_hash(child_content),
                        'metadata': child_metadata,
                    })
                    chunk_index += 1

            logger.info(f"Created {len(chunk_list)} parent/child legal chunks from {len(text)} characters")
            return chunk_list

        except Exception as e:
            logger.error(f"Error in legal chunking, falling back to standard: {e}")
            return self._create_standard_chunks(text, metadata)

    def _build_child_retrieval_text(self, content: str, legal_path: Dict[str, Any], metadata: Dict[str, Any]) -> str:
        citation_parts = []
        if metadata.get('document_type'):
            citation_parts.append(str(metadata['document_type']))
        if metadata.get('document_number'):
            citation_parts.append(f"số {metadata['document_number']}")
        if legal_path.get('chapter'):
            citation_parts.append(f"Chương {legal_path['chapter']}")
        if legal_path.get('section'):
            citation_parts.append(f"Mục {legal_path['section']}")
        if legal_path.get('article'):
            citation_parts.append(f"Điều {legal_path['article']}")
        prefix = " - ".join(citation_parts)
        return f"{prefix}\n{content}" if prefix else content

    def _create_standard_chunks(self, text: str, metadata: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Create chunks using standard LangChain text splitter"""
        # Create LangChain document
        langchain_doc = LangChainDocument(page_content=text, metadata=metadata)

        # Split into chunks
        chunks = self.text_splitter.split_documents([langchain_doc])

        # Convert to our format
        chunk_list = []
        for idx, chunk in enumerate(chunks):
            chunk_content = chunk.page_content.strip()

            chunk_data = {
                'chunk_index': idx,
                'content': chunk_content,
                'retrieval_text': chunk_content,
                'chunk_role': 'legacy',
                'parent_key': None,
                'legal_path': chunk.metadata.get('legal_path'),
                'content_hash': generate_content_hash(chunk_content),
                'metadata': {
                    **chunk.metadata,
                    'chunk_size': len(chunk_content),
                    'chunk_id': f"chunk_{idx}",
                    'chunk_hash': generate_content_hash(chunk_content),
                    'chunk_type': 'standard',
                    'chunk_role': 'legacy'
                }
            }

            # Only add non-empty chunks
            if chunk_data['content']:
                chunk_list.append(chunk_data)

        logger.info(f"Created {len(chunk_list)} standard chunks from {len(text)} characters")
        return chunk_list
    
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

            # Persist standalone Gemini VLM image/document artifact after document_id is known.
            image_artifact = (processed_doc.get('metadata') or {}).get('image_artifact')
            if image_artifact:
                asset_record = DocumentAsset(
                    document_id=doc_record.id,
                    asset_type=image_artifact.get('asset_type', 'image'),
                    modality=image_artifact.get('modality', 'image'),
                    file_path=image_artifact.get('file_path'),
                    page_number=image_artifact.get('page_number'),
                    ocr_text=image_artifact.get('ocr_text'),
                    layout_json=image_artifact.get('layout_json'),
                    caption=image_artifact.get('caption'),
                    confidence=image_artifact.get('confidence'),
                    asset_metadata={
                        'source': 'document_upload',
                        'original_filename': processed_doc.get('original_filename')
                    }
                )
                db.add(asset_record)
                db.flush()

                # Backfill asset_id into chunk metadata before commit so Qdrant payloads get it later.
                for chunk_record in db.query(DocumentChunk).filter(
                    DocumentChunk.document_id == doc_record.id
                ).all():
                    metadata = chunk_record.chunk_metadata or {}
                    metadata['asset_id'] = asset_record.id
                    metadata.setdefault('page_number', image_artifact.get('page_number'))
                    metadata.setdefault('modality', image_artifact.get('modality', 'image'))
                    metadata.setdefault('layout_type', 'vlm_extraction')
                    metadata.setdefault('ocr_confidence', image_artifact.get('confidence'))
                    metadata.setdefault('extraction_engine', 'gemini_vlm')
                    chunk_record.chunk_metadata = metadata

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
            'chunk_role': chunk.get('chunk_role') or 'legacy',
            'content': chunk.get('content') or '',
            'retrieval_text': chunk.get('retrieval_text'),
            'content_hash': chunk.get('content_hash'),
            'legal_path': chunk.get('legal_path'),
            'chunk_metadata': chunk.get('metadata') or {},
        }
    
    def get_processing_stats(self) -> Dict[str, Any]:
        """Get processing statistics"""
        db = get_db_session()
        try:
            total_docs = db.query(Document).count()
            completed_docs = db.query(Document).filter(
                Document.processing_status == "completed"
            ).count()
            total_chunks = db.query(DocumentChunk).count()
            
            return {
                'total_documents': total_docs,
                'completed_documents': completed_docs,
                'pending_documents': total_docs - completed_docs,
                'total_chunks': total_chunks,
                'average_chunks_per_doc': total_chunks / max(completed_docs, 1)
            }
        except Exception as e:
            logger.error(f"Error getting processing stats: {e}")
            return {}
        finally:
            db.close()

# Convenience function
def process_and_save_document(file_path: str, original_filename: str) -> int:
    """Process document and save to database"""
    processor = DocumentProcessor()
    processed_doc = processor.process_document(file_path, original_filename)
    document_id = processor.save_to_database(processed_doc)
    return document_id
