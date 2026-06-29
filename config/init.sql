-- Initialize PostgreSQL database schema

-- Documents table
CREATE TABLE IF NOT EXISTS documents (
    id SERIAL PRIMARY KEY,
    filename VARCHAR(255) NOT NULL UNIQUE,
    original_filename VARCHAR(255) NOT NULL,
    file_path TEXT NOT NULL,
    file_size INTEGER NOT NULL,
    file_type VARCHAR(50) NOT NULL,
    upload_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    processing_status VARCHAR(50) DEFAULT 'pending',
    total_chunks INTEGER DEFAULT 0,
    summary TEXT,
    metadata JSONB,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Document chunks table
CREATE TABLE IF NOT EXISTS document_chunks (
    id SERIAL PRIMARY KEY,
    document_id INTEGER REFERENCES documents(id) ON DELETE CASCADE,
    parent_chunk_id INTEGER REFERENCES document_chunks(id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL,
    chunk_role VARCHAR(16) NOT NULL DEFAULT 'text',   -- text | parent | child
    modality VARCHAR(16) NOT NULL DEFAULT 'text',     -- text | table | image
    content TEXT NOT NULL,
    retrieval_text TEXT,
    structure_path JSONB,                              -- {heading, section, subsection, page, bbox}
    page_number INTEGER,
    content_hash VARCHAR(64),
    chunk_metadata JSONB,
    embedding_id VARCHAR(100),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Conversations table  
CREATE TABLE IF NOT EXISTS conversations (
    id SERIAL PRIMARY KEY,
    session_id VARCHAR(100) NOT NULL,
    user_message TEXT NOT NULL,
    assistant_response TEXT NOT NULL,
    context_documents INTEGER[],
    sources JSONB,
    response_time_ms INTEGER,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Additive asset table for images, scanned pages, tables, charts, and Gemini VLM output
CREATE TABLE IF NOT EXISTS document_assets (
    id SERIAL PRIMARY KEY,
    document_id INTEGER REFERENCES documents(id) ON DELETE CASCADE,
    asset_type VARCHAR(50) NOT NULL,
    modality VARCHAR(50) NOT NULL DEFAULT 'image',
    file_path TEXT,
    page_number INTEGER,
    bbox JSONB,
    ocr_text TEXT,
    layout_json JSONB,
    caption TEXT,
    confidence FLOAT,
    embedding_id VARCHAR(100),
    metadata JSONB,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Agent run audit table for graph route, trace, timings, and errors
CREATE TABLE IF NOT EXISTS agent_runs (
    id SERIAL PRIMARY KEY,
    run_id VARCHAR(100) NOT NULL UNIQUE,
    session_id VARCHAR(100),
    route VARCHAR(100),
    status VARCHAR(50) NOT NULL DEFAULT 'started',
    timings JSONB,
    trace_summary JSONB,
    planner_output JSONB,
    evidence_grades JSONB,
    retry_count INTEGER DEFAULT 0,
    request JSONB,
    response JSONB,
    error TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Create indexes for performance
CREATE INDEX IF NOT EXISTS idx_documents_filename ON documents(filename);
CREATE INDEX IF NOT EXISTS idx_documents_status ON documents(processing_status);
CREATE INDEX IF NOT EXISTS idx_documents_upload_date ON documents(upload_date);
CREATE INDEX IF NOT EXISTS idx_chunks_document_id ON document_chunks(document_id);
CREATE INDEX IF NOT EXISTS idx_chunks_embedding_id ON document_chunks(embedding_id);
CREATE INDEX IF NOT EXISTS idx_chunks_role ON document_chunks(document_id, chunk_role);
CREATE INDEX IF NOT EXISTS idx_chunks_parent ON document_chunks(document_id, parent_chunk_id);
CREATE INDEX IF NOT EXISTS idx_chunks_page ON document_chunks(document_id, page_number);
CREATE INDEX IF NOT EXISTS idx_chunks_content_hash ON document_chunks(content_hash);
CREATE INDEX IF NOT EXISTS idx_conversations_session ON conversations(session_id);
CREATE INDEX IF NOT EXISTS idx_conversations_created_at ON conversations(created_at);
CREATE INDEX IF NOT EXISTS idx_assets_document_id ON document_assets(document_id);
CREATE INDEX IF NOT EXISTS idx_assets_embedding_id ON document_assets(embedding_id);
CREATE INDEX IF NOT EXISTS idx_assets_document_page ON document_assets(document_id, page_number);
CREATE INDEX IF NOT EXISTS idx_assets_type_modality ON document_assets(asset_type, modality);
CREATE INDEX IF NOT EXISTS idx_agent_runs_run_id ON agent_runs(run_id);
CREATE INDEX IF NOT EXISTS idx_agent_runs_session_created ON agent_runs(session_id, created_at);
CREATE INDEX IF NOT EXISTS idx_agent_runs_route_status ON agent_runs(route, status);

-- Update timestamp trigger
CREATE OR REPLACE FUNCTION update_updated_at_column()
RETURNS TRIGGER AS $$
BEGIN
    NEW.updated_at = CURRENT_TIMESTAMP;
    RETURN NEW;
END;
$$ language 'plpgsql';

CREATE TRIGGER update_documents_updated_at 
    BEFORE UPDATE ON documents 
    FOR EACH ROW EXECUTE FUNCTION update_updated_at_column();

CREATE TRIGGER update_document_assets_updated_at
    BEFORE UPDATE ON document_assets
    FOR EACH ROW EXECUTE FUNCTION update_updated_at_column();

CREATE TRIGGER update_agent_runs_updated_at
    BEFORE UPDATE ON agent_runs
    FOR EACH ROW EXECUTE FUNCTION update_updated_at_column();
