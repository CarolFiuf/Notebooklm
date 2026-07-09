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

    # Which backend synthesises the FINAL answer:
    #   "gemini" -> Gemini API (fast, needs GEMINI_API_KEY; sends retrieved context to Google)
    #   "gemma"  -> local Gemma via llama.cpp (fully private, but ~minutes/query on CPU)
    # Any failure or missing Gemini config falls back to local Gemma automatically.
    LLM_ANSWER_PROVIDER: str = os.getenv("LLM_ANSWER_PROVIDER", "gemini")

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
    RERANK_CANDIDATES_MAX: int = int(os.getenv("RERANK_CANDIDATES_MAX", "20"))  # cap docs sent to the (slow CPU) reranker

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
    # Summarize route loads the whole document (parent chunks) instead of top-k retrieval;
    # cap the concatenated context so it stays within a sane token/cost budget.
    SUMMARY_CONTEXT_MAX_CHARS: int = int(os.getenv("SUMMARY_CONTEXT_MAX_CHARS", "120000"))
    # If the whole-doc text exceeds this, summarize via map-reduce (summarize segments of this
    # size, then summarize the partials) instead of one call — avoids dropping the doc's tail.
    SUMMARY_MAP_CHARS: int = int(os.getenv("SUMMARY_MAP_CHARS", "45000"))

    # Vision / image processing
    VISION_PROVIDER: str = "gemini"  # gemini or disabled
    GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", os.getenv("GOOGLE_API_KEY", ""))  # primary (free tier, used first)
    # Fallback key used ONLY when the primary hits 429/quota. Put the PAID key here.
    GEMINI_API_KEY_PAID: str = os.getenv("GEMINI_API_KEY_PAID", "")
    # After the primary 429s, cool it down this long before retrying it (covers RPM & RPD).
    GEMINI_FREE_COOLDOWN_SECONDS: int = int(os.getenv("GEMINI_FREE_COOLDOWN_SECONDS", "60"))
    # Short cooldown for transient 5xx (503 UNAVAILABLE / 500) — advance cascade but retry soon.
    GEMINI_TRANSIENT_COOLDOWN_SECONDS: int = int(os.getenv("GEMINI_TRANSIENT_COOLDOWN_SECONDS", "5"))
    # On a transient 5xx, retry the SAME model this many times (linear backoff) before downgrading,
    # so a momentary blip doesn't needlessly drop answer quality to a weaker model.
    GEMINI_TRANSIENT_RETRIES: int = int(os.getenv("GEMINI_TRANSIENT_RETRIES", "1"))
    GEMINI_TRANSIENT_BACKOFF_SECONDS: float = float(os.getenv("GEMINI_TRANSIENT_BACKOFF_SECONDS", "0.8"))
    VISION_API_KEY: str = os.getenv("VISION_API_KEY", os.getenv("GEMINI_API_KEY", os.getenv("GOOGLE_API_KEY", "")))
    VISION_MODEL: str = os.getenv("VISION_MODEL", os.getenv("GEMINI_MODEL", "gemini-2.5-flash"))
    GEMINI_TEXT_MODEL: str = os.getenv("GEMINI_TEXT_MODEL", os.getenv("VISION_MODEL", os.getenv("GEMINI_MODEL", "gemini-2.5-flash")))
    # Model routing per node tier. Node tiers:
    #   quality = answer synthesis + citation verifier (user-facing / gates correctness)
    #   economy = planner + grader + compressor (high-frequency judgement/compression)
    # FREE key: cascade DOWN through these models as each hits 429 (no marginal cost -> start strong).
    # When the whole free cascade for a tier is exhausted, that tier fails over to the PAID key's
    # single model. Coupling: economy drops the model that quality is currently using (so both tiers
    # don't pile onto the same free-lite quota) — e.g. once quality falls to 3.1-flash-lite, economy
    # skips it and starts at 2.5-flash. When a tier's free cascade is exhausted it fails over to the
    # PAID key. Free cascades apply only when a paid fallback exists; single-key setups stay on the
    # paid model (never burn a pricey 3.x on an unknown key).
    GEMINI_FREE_QUALITY_CASCADE: List[str] = [m.strip() for m in os.getenv(
        "GEMINI_FREE_QUALITY_CASCADE",
        "gemini-3.5-flash,gemini-3-flash,gemini-3.1-flash-lite").split(",") if m.strip()]
    GEMINI_FREE_ECONOMY_CASCADE: List[str] = [m.strip() for m in os.getenv(
        "GEMINI_FREE_ECONOMY_CASCADE",
        "gemini-3.1-flash-lite,gemini-2.5-flash").split(",") if m.strip()]
    GEMINI_PAID_ANSWER_MODEL: str = os.getenv("GEMINI_PAID_ANSWER_MODEL", "gemini-2.5-flash")
    GEMINI_PAID_AGENT_MODEL: str = os.getenv("GEMINI_PAID_AGENT_MODEL", "gemini-3.1-flash-lite")
    VISION_TIMEOUT_SECONDS: int = 180
    VISION_INLINE_MAX_MB: int = 18
    IMAGE_ASSETS_DIR: Path = DATA_DIR / "assets"

    # ========================================================================
    # Observability (Langfuse)
    # ========================================================================
    # Opt-in: everything no-ops when disabled or keys are missing, so the answer
    # path is never affected. The SDK flushes traces asynchronously (off the request
    # path). Cloud first; to self-host later ONLY change LANGFUSE_HOST — no code change.
    LANGFUSE_ENABLED: bool = os.getenv("LANGFUSE_ENABLED", "false").lower() in {"1", "true", "yes"}
    LANGFUSE_PUBLIC_KEY: str = os.getenv("LANGFUSE_PUBLIC_KEY", "")
    LANGFUSE_SECRET_KEY: str = os.getenv("LANGFUSE_SECRET_KEY", "")
    LANGFUSE_HOST: str = os.getenv("LANGFUSE_HOST", "https://cloud.langfuse.com")
    # Real Gemini pricing (USD per 1M tokens, input/output) — see ai.google.dev/gemini-api/docs/pricing.
    # We compute per-generation cost ourselves so it doesn't depend on Langfuse knowing the model ID.
    GEMINI_PRICE_PER_1M: dict = {
        "gemini-2.5-flash": {"input": 0.30, "output": 2.50},
        "gemini-2.5-flash-lite": {"input": 0.10, "output": 0.40},
        "gemini-3.1-flash-lite": {"input": 0.25, "output": 1.50},
        "gemini-3-flash-preview": {"input": 0.30, "output": 2.50},  # estimate (preview, unpriced)
        "gemini-3.5-flash": {"input": 1.50, "output": 9.00},
        "gemini-3.1-pro-preview": {"input": 2.00, "output": 12.00},
    }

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
    # Provider for the RAGAS judge: "gemini" (default, via Gemini's OpenAI-compatible
    # endpoint) | "fpt" | "local". FPT is decommissioned; Gemini reuses the same
    # ChatOpenAI/OpenAIEmbeddings path — only the base_url/model/key differ.
    EVAL_LLM_PROVIDER: str = os.getenv("EVAL_LLM_PROVIDER", "gemini")

    # LLM for RAGAS Evaluation — defaults to Gemini's OpenAI-compatible endpoint.
    # Judge on a cheap model; keys default to the Gemini key (set EVAL_LLM_API_KEY to the
    # PAID key to keep judge spend off the free-tier answer quota).
    EVAL_LLM_MODEL: str = os.getenv("EVAL_LLM_MODEL", "gemini-2.5-flash-lite")
    EVAL_LLM_API_KEY: str = os.getenv("EVAL_LLM_API_KEY", os.getenv("GEMINI_API_KEY", os.getenv("GOOGLE_API_KEY", "")))
    EVAL_LLM_BASE_URL: str = os.getenv("EVAL_LLM_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai/")
    EVAL_LLM_MAX_RETRIES: int = 5
    EVAL_LLM_TIMEOUT: int = 180  # seconds

    # Embeddings for RAGAS Evaluation (can be different from LLM)
    EVAL_EMBEDDING_MODEL: str = os.getenv("EVAL_EMBEDDING_MODEL", "gemini-embedding-001")
    EVAL_EMBEDDING_API_KEY: str = os.getenv("EVAL_EMBEDDING_API_KEY", os.getenv("EVAL_LLM_API_KEY", os.getenv("GEMINI_API_KEY", os.getenv("GOOGLE_API_KEY", ""))))
    EVAL_EMBEDDING_BASE_URL: str = os.getenv("EVAL_EMBEDDING_BASE_URL", os.getenv("EVAL_LLM_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai/"))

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
