# ==============================================================================
# ScholarGraph Backend ML & LangGraph Agent Service (CUDA PyTorch)
# Includes ~377 MB runtime corpus + pre-cached SciBERT encoder
# ==============================================================================
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.cache/huggingface \
    DISCUSSIONS_DB_PATH=/app/db/discussions.db

WORKDIR /app

# Install CUDA 12.8 PyTorch wheel first (matches local cu128 setup; falls back to CPU if no GPU attached)
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cu128 "torch>=2.2.0"

# Install application dependencies (retain CUDA 12.8 PyTorch index)
COPY requirements.txt .
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cu128 -r requirements.txt

# Pre-cache SciBERT model & tokenizer so startup works fast and offline during demos
RUN python -c "from transformers import AutoTokenizer, AutoModel; \
    AutoTokenizer.from_pretrained('allenai/scibert_scivocab_uncased'); \
    AutoModel.from_pretrained('allenai/scibert_scivocab_uncased')"

# Copy runtime application code, architecture diagrams, and pre-processed runtime index/graph artifacts
COPY backend/ ./backend/
COPY data/ ./data/
COPY college_submission/images/ ./college_submission/images/

# Persistent directory for SQLite discussions database
RUN mkdir -p /app/db

EXPOSE 8000

CMD ["uvicorn", "backend.app:app", "--host", "0.0.0.0", "--port", "8000"]
