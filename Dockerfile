# Use slim Python image
FROM python:3.11-slim

# Install build dependencies for llama-cpp-python
RUN apt-get update && apt-get install -y --no-install-recommends \
    wget \
    ca-certificates \
    build-essential \
    cmake \
    && rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /app

# Install Python dependencies first (for caching)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Create models directory
RUN mkdir -p /models

# Download Qwen2.5-3B-Instruct Q4_K_M (~1.8GB)
# Using HuggingFace direct link
RUN wget -q -O /models/qwen2.5-3b-instruct-q4_k_m.gguf \
    "https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/resolve/main/qwen2.5-3b-instruct-q4_k_m.gguf" \
    && ls -lh /models/

# Copy application code
COPY agent.py .
COPY category_router.py .
COPY fireworks_client.py .
COPY local_heuristics.py .
COPY sanity_checks.py .

# Create output directory
RUN mkdir -p /output

# Environment variables
# IMPORTANT: probing costs ~10 tokens PER MODEL but happens once at startup via a
# raw request (not through client.call()), so it is NOT counted in total_tokens_used.
# Without this, "allowed" models that aren't actually deployed on Fireworks silently
# 404 every task that routes to them. Probe once, know what's real.
ENV SKIP_MODEL_PROBE=0
ENV PYTHONUNBUFFERED=1

# Run the agent
CMD ["python", "agent.py"]