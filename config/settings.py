"""
Unified Settings for the Document Intelligence System
"""
import os
from pathlib import Path
from pydantic import field_validator
from pydantic_settings import BaseSettings
from typing import List


class Settings(BaseSettings):
    # Environment
    ENVIRONMENT: str = "development"
    DEBUG: bool = True
    LOG_LEVEL: str = "INFO"

    # Project paths
    PROJECT_ROOT: Path = Path(__file__).parent.parent
    DATA_DIR: Path = PROJECT_ROOT / "data"
    DOCUMENTS_DIR: Path = DATA_DIR / "documents"
    EMBEDDINGS_DIR: Path = DATA_DIR / "embeddings"
    MODELS_DIR: Path = DATA_DIR / "models"
    LOGS_DIR: Path = PROJECT_ROOT / "logs"

    # Database Configuration
    POSTGRES_HOST: str = "localhost"
    POSTGRES_PORT: int = 5432
    POSTGRES_DB: str = "notebooklm"
    POSTGRES_USER: str = "postgres"
    POSTGRES_PASSWORD: str = "123456"

    # Redis Configuration
    REDIS_HOST: str = "localhost"
    REDIS_PORT: int = 6379
    REDIS_PASSWORD: str = ""

    # Qdrant Configuration
    QDRANT_HOST: str = "localhost"
    QDRANT_PORT: int = 6333
    QDRANT_GRPC_PORT: int = 6334
    QDRANT_API_KEY: str = ""
    QDRANT_COLLECTION_NAME: str = "text_chunks"
    QDRANT_USE_HTTPS: bool = False

    # LLM Configuration - llama.cpp
    LLM_MODEL_PATH: str = ""
    LLM_MODEL_NAME: str = "gemma-4-26b-a4b-it-UD-Q4_K_M.gguf"
    LLM_MODEL_FAMILY: str = "gemma"  # "gemma" | "qwen" - controls chat template & stop tokens
    LLM_MAX_TOKENS: int = 2048
    LLM_TEMPERATURE: float = 0.1
    LLM_TOP_P: float = 0.9
    LLM_CONTEXT_LENGTH: int = 8192  # Gemma 4 supports long context; fits parent chunks + multiple results.

    # llama.cpp specific settings
    LLAMACPP_N_GPU_LAYERS: int = 0
    LLAMACPP_N_BATCH: int = 64  # Increased for better performance
    LLAMACPP_N_THREADS: int = 4
    LLAMACPP_VERBOSE: bool = False

    # Embedding Configuration
    # One-way-door decision: BGE-M3 (MIT, strong Vietnamese, native dense+sparse, 8192 ctx, dim 1024).
    # Changing this requires re-embedding + re-indexing the entire corpus.
    EMBEDDING_MODEL_NAME: str = "BAAI/bge-m3"
    EMBEDDING_DIMENSION: int = 1024

    # Retrieval Configuration
    SEMANTIC_THRESHOLD: float = 0.3  # No threshold - get all results for debugging
    TOP_K_RESULTS: int = 10  # Increase to see more candidates

    # Reranker Configuration
    RERANKER_MODEL_NAME: str = "BAAI/bge-reranker-v2-m3"  # Multilingual, good for Vietnamese
    ENABLE_RERANKING: bool = True

    # Hybrid Search Weights
    SEMANTIC_WEIGHT: float = 0.7  # Weight for semantic/dense search (lower for exact queries)
    BM25_WEIGHT: float = 0.3  # Weight for BM25/keyword search (higher for exact match)

    # Document Processing & Chunking (structure-aware parent-child, measured in TOKENS)
    CHUNK_CHILD_TOKENS: int = 320       # embedded unit (precise retrieval)
    CHUNK_PARENT_TOKENS: int = 1024     # context returned to the LLM (cap)
    CHUNK_OVERLAP_TOKENS: int = 64      # overlap between children

    # Contextual Retrieval (Anthropic) — see spec §5.6.6.
    # OFF by default: generating per-child context with the LLM is an ingest cost.
    # When ON, a short context (derived from the chunk's PARENT) is prepended to
    # retrieval_text before embedding. Toggling requires re-embedding (not a schema change).
    CONTEXTUAL_RETRIEVAL: bool = False
    CONTEXTUAL_CONTEXT_MAX_TOKENS: int = 96

    # File Processing
    MAX_FILE_SIZE_MB: int = 100
    SUPPORTED_IMAGE_FORMATS: List[str] = [".png", ".jpg", ".jpeg", ".webp", ".heic", ".heif"]
    SUPPORTED_FORMATS: List[str] = [".pdf", ".txt", ".md", ".docx", ".doc"] + SUPPORTED_IMAGE_FORMATS

    # Streamlit Configuration
    STREAMLIT_SERVER_PORT: int = 8501
    STREAMLIT_SERVER_ADDRESS: str = "0.0.0.0"

    # ========================================================================
    # Multi-Agent Orchestration
    # ========================================================================
    AGENT_ORCHESTRATOR: str = "langgraph"
    AGENT_EXECUTION_MODE: str = "max_parallel"
    AGENT_LLM_MAX_CONCURRENCY: int = 1
    AGENT_VISION_MAX_CONCURRENCY: int = 2
    AGENT_MAX_VERIFY_LOOPS: int = 1
    AGENT_MAX_RETRIEVAL_LOOPS: int = 2
    AGENT_MAX_SUB_QUERIES: int = 4
    AGENT_CHILD_TOP_K: int = 8
    AGENT_PARENT_TOP_K: int = 4
    AGENT_ENABLE_CHECKPOINTS: bool = True
    AGENT_TRACE_MAX_ITEMS: int = 50
    AGENT_ENABLE_LLM_PLANNER: bool = True
    AGENT_ENABLE_CONTEXT_COMPRESSION: bool = True

    # Vision / image processing
    VISION_PROVIDER: str = "gemini"  # gemini or disabled
    GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", os.getenv("GOOGLE_API_KEY", ""))
    VISION_API_KEY: str = os.getenv("VISION_API_KEY", os.getenv("GEMINI_API_KEY", os.getenv("GOOGLE_API_KEY", "")))
    VISION_MODEL: str = os.getenv("VISION_MODEL", os.getenv("GEMINI_MODEL", "gemini-2.5-flash"))
    GEMINI_TEXT_MODEL: str = os.getenv("GEMINI_TEXT_MODEL", os.getenv("VISION_MODEL", os.getenv("GEMINI_MODEL", "gemini-2.5-flash")))
    VISION_TIMEOUT_SECONDS: int = 180
    VISION_INLINE_MAX_MB: int = 18
    IMAGE_ASSETS_DIR: Path = DATA_DIR / "assets"

    # ========================================================================
    # MinerU Parsing (Ingestion & Parsing layer)
    # ========================================================================
    # Backend chọn engine bóc tách của MinerU. Đổi thủ công qua env MINERU_BACKEND.
    # Output giống nhau giữa các backend → code tích hợp không đổi (cửa hai chiều).
    #   - "pipeline" : engine mô-đun, chạy CPU, độ chính xác ~86, không cần GPU.
    #   - "vlm"      : VLM end-to-end, cần GPU ≥8GB, độ chính xác ~95.
    #   - "hybrid"   : kết hợp (cần GPU).
    MINERU_BACKEND: str = os.getenv("MINERU_BACKEND", "pipeline")
    # Thiết bị cho backend vlm/hybrid: "cpu" | "cuda" | "cuda:0" | "mps".
    MINERU_DEVICE: str = os.getenv("MINERU_DEVICE", "cpu")
    # Ngôn ngữ ưu tiên cho OCR (MinerU hỗ trợ 109 ngôn ngữ); "" = auto.
    MINERU_LANG: str = os.getenv("MINERU_LANG", "")
    # Thư mục output trung gian của MinerU (chứa content_list.json, ảnh trang...).
    MINERU_OUTPUT_DIR: Path = DATA_DIR / "mineru_out"

    @field_validator("DEBUG", mode="before")
    @classmethod
    def parse_debug_flag(cls, value):
        if isinstance(value, str) and value.lower() in {"release", "prod", "production"}:
            return False
        return value

    @field_validator("LLM_MODEL_FAMILY", mode="before")
    @classmethod
    def normalize_model_family(cls, value):
        normalized = str(value or "gemma").strip().lower()
        if "qwen" in normalized:
            return "qwen"
        return "gemma"

    @field_validator("VISION_PROVIDER", mode="before")
    @classmethod
    def normalize_vision_provider(cls, value):
        if isinstance(value, str) and value.lower() in {"hybrid", "api", "local"}:
            return "gemini"
        return value

    @field_validator("MINERU_BACKEND", mode="before")
    @classmethod
    def normalize_mineru_backend(cls, value):
        normalized = str(value or "pipeline").strip().lower()
        if normalized not in {"pipeline", "vlm", "hybrid"}:
            return "pipeline"
        return normalized

    @field_validator("VISION_MODEL", mode="before")
    @classmethod
    def normalize_vision_model(cls, value):
        if isinstance(value, str) and "qwen" in value.lower():
            return "gemini-2.5-flash"
        return value

    # ========================================================================
    # Evaluation Configuration (RAGAS)
    # ========================================================================

    # LLM for RAGAS Evaluation
    EVAL_LLM_MODEL: str = "gpt-oss-120b"  # FPT Cloud model
    EVAL_LLM_API_KEY: str = os.getenv("EVAL_LLM_API_KEY", os.getenv("FPT_API_KEY", os.getenv("OPENAI_API_KEY", "")))
    EVAL_LLM_BASE_URL: str = os.getenv("EVAL_LLM_BASE_URL", "https://mkp-api.fptcloud.com/v1")
    EVAL_LLM_MAX_RETRIES: int = 5
    EVAL_LLM_TIMEOUT: int = 180  # seconds

    # Embeddings for RAGAS Evaluation (can be different from LLM)
    EVAL_EMBEDDING_MODEL: str = "Vietnamese_Embedding"
    EVAL_EMBEDDING_API_KEY: str = os.getenv("EVAL_EMBEDDING_API_KEY", os.getenv("EVAL_LLM_API_KEY", os.getenv("FPT_API_KEY", os.getenv("OPENAI_API_KEY", ""))))
    EVAL_EMBEDDING_BASE_URL: str = os.getenv("EVAL_EMBEDDING_BASE_URL", os.getenv("EVAL_LLM_BASE_URL", "https://mkp-api.fptcloud.com/v1"))

    # Evaluation Performance & Rate Limiting
    EVAL_MAX_CONCURRENT: int = 2  # Number of concurrent test cases (lower = safer)
    EVAL_QUERY_TOP_K: int = 10  # Number of chunks to retrieve per query

    # Results Directory
    EVAL_RESULTS_DIR: Path = PROJECT_ROOT / "evaluation" / "results"

    @property
    def database_url(self) -> str:
        return f"postgresql://{self.POSTGRES_USER}:{self.POSTGRES_PASSWORD}@{self.POSTGRES_HOST}:{self.POSTGRES_PORT}/{self.POSTGRES_DB}"

    @property
    def model_path(self) -> Path:
        if self.LLM_MODEL_PATH:
            return Path(self.LLM_MODEL_PATH)
        else:
            return self.MODELS_DIR / self.LLM_MODEL_NAME

    class Config:
        env_file = ".env"
        case_sensitive = True
        extra = "ignore"


# Create global settings instance
settings = Settings()

# Ensure directories exist
for directory in [settings.DATA_DIR, settings.DOCUMENTS_DIR,
                  settings.EMBEDDINGS_DIR, settings.MODELS_DIR, settings.LOGS_DIR,
                  settings.EVAL_RESULTS_DIR, settings.IMAGE_ASSETS_DIR,
                  settings.MINERU_OUTPUT_DIR]:
    directory.mkdir(parents=True, exist_ok=True)
