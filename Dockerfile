# HuggingFace Spaces (Free 16 GB RAM CPU) — Echophobia AI Balance Copilot
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=7860 \
    OLLAMA_HOST=127.0.0.1:11434 \
    OLLAMA_MODEL=qwen2.5:3b \
    HOME=/home/user

# Sistem bağımlılıkları ve Ollama (Açık kaynak yerel Quantized LLM motoru)
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    ca-certificates \
    zstd \
    && curl -fsSL https://ollama.com/install.sh | sh \
    && rm -rf /var/lib/apt/lists/*

# HuggingFace Spaces güvenlik gereksinimi: UID 1000 non-root kullanıcı
RUN useradd -m -u 1000 user
WORKDIR /app

# Python bağımlılıklarını kur (CPU-only PyTorch ile hafif imaj)
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r /app/requirements.txt

# Proje kaynak kodlarını ve PyTorch ağırlıklarını kopyala
COPY --chown=user:user . /app

# Windows CRLF satır sonlarını temizle ve başlangıç scriptine çalıştırma izni ver
RUN sed -i 's/\r$//' /app/start.sh \
    && chmod +x /app/start.sh \
    && mkdir -p /home/user/.ollama \
    && chown -R user:user /home/user /app

USER user
EXPOSE 7860

CMD ["/app/start.sh"]
