# Python 3.10+ required by MinerU 2.x
ARG PYTHON_VERSION=3.12
FROM python:${PYTHON_VERSION}-slim

LABEL version="2.0"

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app \
    # Persisted model/HF cache (mounted via app_data) so models aren't re-downloaded
    HF_HOME=/app/data/hf_cache \
    MINERU_MODEL_SOURCE=huggingface

# Set working directory
WORKDIR /app

# System dependencies.
#   build-essential/gcc/g++ : llama-cpp-python, native wheels
#   libpq-dev               : psycopg
#   libgl1 + libglib2.0-0   : MinerU layout/OCR (OpenCV runtime)
#   libreoffice             : MinerU conversion for DOCX/PPTX/XLSX (large; drop if PDF/image only)
#   poppler-utils           : PDF utilities
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    git \
    libpq-dev \
    gcc \
    g++ \
    libgl1 \
    libglib2.0-0 \
    poppler-utils \
    libreoffice \
    && rm -rf /var/lib/apt/lists/*

# Single-env install. Prefer requirements.lock (exact, fully-pinned, VERIFIED to
# run M1 — no resolver work, avoids pip "resolution-too-deep"). Falls back to
# requirements.txt (loose ranges = source of intent) if the lock is absent.
# Refresh the lock with: docker compose exec -T notebooklm-app pip freeze > requirements.lock
COPY requirements.txt requirements.lock* /app/
RUN pip install --no-cache-dir --upgrade pip \
 && if [ -f requirements.lock ]; then \
        echo "Installing from requirements.lock (pinned)" && \
        pip install --no-cache-dir -r requirements.lock ; \
    else \
        echo "requirements.lock not found, using requirements.txt" && \
        pip install --no-cache-dir -r requirements.txt ; \
    fi

# Copy application code
COPY . /app/

# Create necessary directories (incl. HF cache + MinerU output)
RUN mkdir -p /app/data/documents /app/data/embeddings /app/data/hf_cache /app/data/mineru_out /app/logs

# Expose port
EXPOSE 8501

# Health check
HEALTHCHECK --interval=30s --timeout=30s --start-period=120s --retries=3 \
  CMD curl -f http://localhost:8501/_stcore/health || exit 1

# Start application
CMD ["streamlit", "run", "src/frontend/app.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true", "--server.enableCORS=false"]
