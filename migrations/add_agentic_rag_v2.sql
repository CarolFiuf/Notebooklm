-- Additive migration for Agentic RAG V2 parent-child retrieval and richer traces.

ALTER TABLE document_chunks
    ADD COLUMN IF NOT EXISTS parent_chunk_id INTEGER REFERENCES document_chunks(id) ON DELETE CASCADE,
    ADD COLUMN IF NOT EXISTS chunk_role VARCHAR(50) NOT NULL DEFAULT 'legacy',
    ADD COLUMN IF NOT EXISTS retrieval_text TEXT,
    ADD COLUMN IF NOT EXISTS content_hash VARCHAR(64),
    ADD COLUMN IF NOT EXISTS legal_path JSONB;

CREATE INDEX IF NOT EXISTS idx_chunks_role ON document_chunks(document_id, chunk_role);
CREATE INDEX IF NOT EXISTS idx_chunks_parent ON document_chunks(document_id, parent_chunk_id);
CREATE INDEX IF NOT EXISTS idx_chunks_content_hash ON document_chunks(content_hash);

ALTER TABLE agent_runs
    ADD COLUMN IF NOT EXISTS planner_output JSONB,
    ADD COLUMN IF NOT EXISTS evidence_grades JSONB,
    ADD COLUMN IF NOT EXISTS retry_count INTEGER DEFAULT 0;
