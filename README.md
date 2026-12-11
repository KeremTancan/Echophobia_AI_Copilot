---
title: Echophobia AI Balance Copilot
emoji: 🎮
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# Echophobia AI Balance Copilot (PyTorch Transformer + RAG + Local Quantized LLM)

**Echophobia** (1v3 asimetrik korku oyunu) için dış/ücretli bulut API'si (OpenAI, Gemini vb.) kullanmadan geliştirilmiş **Hibrit Derin Öğrenme, Canlı Telemetri Analitiği ve Yerel LLM** sunucusudur.

## Mimari Bileşenler
1. **Hibrit NLU Motoru (`hybrid_nlu.py`):** Sıfırdan PyTorch **Transformer Block + BPE Subword Tokenizer** (`model.py`, `bpe_tokenizer.py`) + **Representation Embeddings** (`representation_model.py`) — 14 Niyet, 13 BIO Slot.
2. **Canlı Telemetri & Analitik (`cloud_data_loader.py`):** Google Drive canlı senkronizasyon, çok oyunculu maç/olay tekilleştirme, K-Means ölüm bölgesi ısı haritası (*Gagné 2011*) ve Random Forest maç tahmini (*Machairidis 2021*).
3. **Yerel RAG & Output Verification (`rag_engine.py`, `local_llm.py`):** Oyun mekanikleri + canlı telemetri üzerinde anlamsal arama, açık kaynak Ollama nicemlenmiş model (`qwen2.5:3b` / `qwen2.5:7b`) ve sayısal halüsinasyon engelleme.
4. **Mobil REST API & Yapılandırılmış Grafikler (`api_server.py`, `visual_builder.py`):** `Echophobia_DevApp` (React Native / Expo) için `bar_chart`, `table` ve `metric_cards` JSON yanıtları.

## REST API Uç Noktaları
- `GET  /api/health` — Sunucu, aktif LLM modeli ve canlı maç sayısı durumu
- `GET  /api/stats`  — Canlı telemetri metrikleri ve K-Means ölüm bölgeleri
- `POST /api/chat`   — `{"message": "..."}` $\rightarrow$ `{"reply", "visual", "meta"}`
- `POST /api/sync`   — Google Drive'dan güncel maç verilerini çeker
- `POST /api/reset`  — Sohbet hafızasını sıfırlar

> **Model Değiştirme (Opsiyonel):** HuggingFace Spaces *Settings → Variables* ekranından `OLLAMA_MODEL` değişkenini `qwen2.5:7b` olarak tanımlayarak daha büyük modele geçebilirsiniz (varsayılan hızlı CPU yanıtı için `qwen2.5:3b`).
