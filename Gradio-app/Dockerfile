# Advanced Prompt Generator - Gradio UI Production Image
FROM python:3.11-slim-bookworm

LABEL maintainer="Advanced Prompt Generator Team"
LABEL version="1.0.0"
LABEL description="Production-grade AI prompt enhancement web UI"

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /app

# Copy requirements first for layer caching
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Download spaCy model
RUN python -m spacy download en_core_web_sm

# Copy application code
COPY app.py .
COPY pipeline.py .

# Environment
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV APP_TITLE="Advanced Prompt Generator"
ENV APP_DESC="Transform weak prompts into elite AI instructions"
ENV MAX_PROMPT_LENGTH=10000
ENV GRADIO_SERVER_NAME=0.0.0.0
ENV GRADIO_SERVER_PORT=7860

# Expose port
EXPOSE 7860

# Run Gradio
CMD ["python", "app.py"]
