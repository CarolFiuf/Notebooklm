import streamlit as st
import logging
from typing import Dict
from pathlib import Path
from datetime import datetime

logger = logging.getLogger(__name__)

class UploadComponent:
    """Enhanced file upload component for Phase 2"""
    
    def __init__(self, document_processor, db_session):
        self.document_processor = document_processor
        self.db_session = db_session
        self.max_file_size = 100 * 1024 * 1024  # 100MB
        self.supported_extensions = ['.pdf', '.txt', '.md', '.docx', '.doc', '.png', '.jpg', '.jpeg', '.webp', '.heic', '.heif']
    
    def render_upload_interface(self) -> bool:
        """Render enhanced upload interface with progress tracking"""
        
        st.markdown("### 📁 **Upload Documents**")
        
        # Upload configuration
        with st.expander("⚙️ Upload Settings", expanded=False):
            self._render_upload_settings()
        
        # File upload area
        uploaded_files = st.file_uploader(
            "Choose files to upload:",
            type=['pdf', 'txt', 'md', 'docx', 'doc', 'png', 'jpg', 'jpeg', 'webp', 'heic', 'heif'],
            accept_multiple_files=True,
            help="Supported: PDF, TXT, MD, DOCX, DOC files (max 100MB each)"
        )
        
        if uploaded_files:
            return self._handle_file_uploads(uploaded_files)
        
        # Upload tips and status
        self._render_upload_guidance()
        
        return False
    
    def _render_upload_settings(self):
        """Render upload configuration options"""
        
        col1, col2 = st.columns(2)
        
        with col1:
            chunk_strategy = st.selectbox(
                "Chunking Strategy:",
                ["Recursive (Recommended)", "Semantic", "Fixed Size", "Paragraph-based"],
                help="How to split documents into chunks"
            )
            
            chunk_size = st.slider(
                "Chunk Size (characters):",
                min_value=500,
                max_value=2000,
                value=1000,
                step=100,
                help="Size of each text chunk"
            )
        
        with col2:
            chunk_overlap = st.slider(
                "Chunk Overlap (characters):",
                min_value=50,
                max_value=500,
                value=200,
                step=50,
                help="Overlap between adjacent chunks"
            )
            
            auto_summarize = st.checkbox(
                "Auto-generate summaries",
                value=True,
                help="Automatically create document summaries"
            )
        
        return {
            'chunk_strategy': chunk_strategy,
            'chunk_size': chunk_size,
            'chunk_overlap': chunk_overlap,
            'auto_summarize': auto_summarize
        }
    
    def _render_upload_guidance(self):
        """Show upload tips and current status"""
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**📋 Upload Tips:**")
            st.markdown("""
            - **PDF files**: Text-based PDFs work best
            - **Word files**: .docx and .doc formats supported
            - **Images**: PNG, JPG, WEBP, HEIC, HEIF are routed through Gemini VLM
            - **Text files**: UTF-8 encoding preferred
            - **File size**: Max 100MB per file
            - **Quality**: Clear, well-formatted text gives better results
            """)
        
        with col2:
            # Show recent upload statistics
            stats = self._get_upload_stats()
            st.markdown("**📊 Upload Statistics:**")
            st.metric("Today's Uploads", stats.get('today_uploads', 0))
            st.metric("Processing Queue", stats.get('pending_count', 0))
            st.metric("Success Rate", f"{stats.get('success_rate', 100):.1f}%")
    
    def _get_upload_stats(self) -> Dict:
        """Get upload statistics for the interface"""
        from src.utils.database import Document
        
        try:
            today = datetime.now().date()
            
            # Today's uploads
            today_uploads = self.db_session.query(Document).filter(
                Document.upload_date >= datetime.combine(today, datetime.min.time())
            ).count()
            
            # Pending processing
            pending_count = self.db_session.query(Document).filter(
                Document.processing_status.in_(['pending', 'processing'])
            ).count()
            
            # Success rate (completed vs total)
            total_docs = self.db_session.query(Document).count()
            completed_docs = self.db_session.query(Document).filter(
                Document.processing_status == 'completed'
            ).count()
            
            success_rate = (completed_docs / total_docs * 100) if total_docs > 0 else 100
            
            return {
                'today_uploads': today_uploads,
                'pending_count': pending_count,
                'success_rate': success_rate
            }
            
        except Exception as e:
            logger.error(f"Error getting upload stats: {e}")
            return {}
    
    def _handle_file_uploads(self, uploaded_files) -> bool:
        """Handle multiple file uploads with progress tracking"""
        
        st.markdown(f"**📤 Processing {len(uploaded_files)} file(s)...**")
        
        # Pre-upload validation
        validation_results = self._validate_uploads(uploaded_files)
        
        if not validation_results['valid']:
            st.error("Upload validation failed:")
            for error in validation_results['errors']:
                st.error(f"• {error}")
            return False
        
        # Get upload settings
        settings = self._render_upload_settings()
        
        # Process files with progress tracking
        success_count = 0
        total_files = len(uploaded_files)
        
        # Overall progress bar
        overall_progress = st.progress(0)
        status_placeholder = st.empty()
        
        for i, uploaded_file in enumerate(uploaded_files):
            
            # Update overall progress
            progress = i / total_files
            overall_progress.progress(progress)
            status_placeholder.text(f"Processing {uploaded_file.name}...")
            
            # Individual file processing
            success = self._process_single_file(
                uploaded_file, 
                settings, 
                file_number=i+1,
                total_files=total_files
            )
            
            if success:
                success_count += 1
        
        # Final progress update
        overall_progress.progress(1.0)
        
        # Show results
        if success_count == total_files:
            status_placeholder.success(f"✅ Successfully uploaded {success_count} file(s)!")
        else:
            status_placeholder.warning(f"⚠️ Uploaded {success_count}/{total_files} files successfully")
        
        return success_count > 0
    
    def _validate_uploads(self, uploaded_files) -> Dict:
        """Validate uploaded files before processing"""
        
        errors = []
        valid = True
        
        for file in uploaded_files:
            # Check file size
            if file.size > self.max_file_size:
                errors.append(f"{file.name}: File size {file.size/1024/1024:.1f}MB exceeds 100MB limit")
                valid = False
            
            # Check file extension
            file_ext = Path(file.name).suffix.lower()
            if file_ext not in self.supported_extensions:
                errors.append(f"{file.name}: Unsupported file type '{file_ext}'")
                valid = False
            
            # Check for duplicate names
            existing = self._check_duplicate_filename(file.name)
            if existing:
                errors.append(f"{file.name}: File with this name already exists")
                valid = False
        
        return {'valid': valid, 'errors': errors}
    
    def _check_duplicate_filename(self, filename: str) -> bool:
        """Check if filename already exists"""
        from src.utils.database import Document

        try:
            existing = self.db_session.query(Document).filter(
                Document.original_filename == filename
            ).first()
            return existing is not None
        except Exception as e:
            logger.error(f"Error checking duplicate filename '{filename}': {e}")
            return False  # Fail-safe: assume not duplicate on error
    
    def _process_single_file(self, uploaded_file, settings: Dict, 
                           file_number: int, total_files: int) -> bool:
        """Process a single uploaded file with detailed progress"""
        
        try:
            from src.rag.embedding_pipeline import process_document_embeddings
            from src.utils.file_utils import save_uploaded_file

            # Create expander for this file's progress
            with st.expander(f"📄 Processing {uploaded_file.name} ({file_number}/{total_files})", expanded=True):
                
                # File info
                file_size_mb = uploaded_file.size / (1024 * 1024)
                st.info(f"📊 Size: {file_size_mb:.2f} MB | Type: {Path(uploaded_file.name).suffix}")
                
                # Processing steps with progress
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                # Step 1: Save file
                status_text.text("💾 Saving file...")
                progress_bar.progress(0.1)
                
                file_path, _ = save_uploaded_file(uploaded_file)
                if not file_path:
                    st.error("Failed to save file")
                    return False
                
                # Step 2: Process document with the main pipeline.
                status_text.text("📖 Processing document...")
                progress_bar.progress(0.3)
                
                processed_doc = self.document_processor.process_document(file_path, uploaded_file.name)
                chunk_count = int(processed_doc.get('total_chunks', 0) or 0)

                # Step 3: Save to database
                status_text.text("💾 Saving to database...")
                progress_bar.progress(0.55)
                doc_id = self.document_processor.save_to_database(processed_doc)
                
                if not doc_id:
                    st.error("Failed to save to database")
                    return False

                # Step 4: Generate embeddings for new documents.
                if processed_doc.get('already_exists'):
                    status_text.text("Document already exists. Skipping embeddings.")
                    progress_bar.progress(1.0)
                    st.info(f"Document {uploaded_file.name} already exists.")
                    return True

                status_text.text("🔢 Generating embeddings...")
                progress_bar.progress(0.75)
                embedding_result = process_document_embeddings(doc_id)
                if not embedding_result.get('success'):
                    st.error(f"Failed to generate embeddings: {embedding_result.get('error', 'Unknown error')}")
                    return False
                
                # Complete
                progress_bar.progress(1.0)
                status_text.text("✅ Processing complete!")
                
                # Show results
                st.success(f"✅ Successfully processed {chunk_count} chunks")
                
                return True
                
        except Exception as e:
            logger.error(f"Error processing file {uploaded_file.name}: {e}")
            st.error(f"Error processing file: {str(e)}")
            return False
