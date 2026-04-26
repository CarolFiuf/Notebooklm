-- Additive migration for multi-agent orchestration and Gemini VLM image/document assets.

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
    metadata JSONB,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS agent_runs (
    id SERIAL PRIMARY KEY,
    run_id VARCHAR(100) NOT NULL UNIQUE,
    session_id VARCHAR(100),
    route VARCHAR(100),
    status VARCHAR(50) NOT NULL DEFAULT 'started',
    timings JSONB,
    trace_summary JSONB,
    request JSONB,
    response JSONB,
    error TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_assets_document_id ON document_assets(document_id);
CREATE INDEX IF NOT EXISTS idx_assets_document_page ON document_assets(document_id, page_number);
CREATE INDEX IF NOT EXISTS idx_assets_type_modality ON document_assets(asset_type, modality);
CREATE INDEX IF NOT EXISTS idx_agent_runs_run_id ON agent_runs(run_id);
CREATE INDEX IF NOT EXISTS idx_agent_runs_session_created ON agent_runs(session_id, created_at);
CREATE INDEX IF NOT EXISTS idx_agent_runs_route_status ON agent_runs(route, status);

CREATE OR REPLACE FUNCTION update_updated_at_column()
RETURNS TRIGGER AS $$
BEGIN
    NEW.updated_at = CURRENT_TIMESTAMP;
    RETURN NEW;
END;
$$ language 'plpgsql';

DROP TRIGGER IF EXISTS update_document_assets_updated_at ON document_assets;
CREATE TRIGGER update_document_assets_updated_at
    BEFORE UPDATE ON document_assets
    FOR EACH ROW EXECUTE FUNCTION update_updated_at_column();

DROP TRIGGER IF EXISTS update_agent_runs_updated_at ON agent_runs;
CREATE TRIGGER update_agent_runs_updated_at
    BEFORE UPDATE ON agent_runs
    FOR EACH ROW EXECUTE FUNCTION update_updated_at_column();
