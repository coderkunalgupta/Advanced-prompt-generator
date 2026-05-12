# Advanced Prompt Generator - FastAPI + Frontend Production Image
FROM python:3.11-slim-bookworm

LABEL maintainer="Advanced Prompt Generator Team"
LABEL version="1.0.0"
LABEL description="Production-grade AI prompt enhancement API with neo-brutalist frontend"

# Security: run as non-root
RUN groupadd -r appgroup && useradd -r -g appgroup appuser

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /app

# Copy requirements first for layer caching
COPY Docker-FastAPI-app/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Download spaCy model
RUN python -m spacy download en_core_web_md

# Copy application code
COPY Docker-FastAPI-app/app/ ./app/
COPY pipeline/ ./pipeline/

# Copy neo-brutalist frontend
COPY frontend/ ./frontend/

# Change ownership
RUN chown -R appuser:appgroup /app
USER appuser

# Environment
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV APP_NAME="Advanced Prompt Generator API"
ENV ENV=production
ENV MAX_HISTORY=200
ENV RATE_LIMIT_REQUESTS=60
ENV RATE_LIMIT_WINDOW=60
ENV MAX_PROMPT_LENGTH=10000
ENV LOG_LEVEL=info
ENV FRONTEND_DIR=frontend

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/api/health')" || exit 1

# Expose port
EXPOSE 8000

# Run with uvicorn
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2", "--proxy-headers"]
