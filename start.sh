#!/usr/bin/env bash
set -e

MODEL="${OLLAMA_MODEL:-qwen2.5:3b}"
PORT_NUM="${PORT:-7860}"

echo "============================================================"
echo "  Echophobia AI Balance Copilot — Bulut Sunucu Başlatılıyor"
echo "  Port: ${PORT_NUM} | Hedef Yerel LLM: ${MODEL}"
echo "============================================================"

# 1. Ollama servisini arka planda başlat
ollama serve > /tmp/ollama.log 2>&1 &

# 2. Ollama'nın ayağa kalkmasını bekle (en fazla 20 sn)
for i in $(seq 1 20); do
  if curl -s http://127.0.0.1:11434/api/tags > /dev/null 2>&1; then
    echo "[Ollama] Servis hazır."
    break
  fi
  sleep 1
done

# 3. Modeli arka planda indir (HF Spaces healthcheck'i 5 saniye içinde yeşil olsun!)
# İndirme tamamlandığında api_server.py otomatik olarak LLM moduna geçer.
(
  echo "[Ollama] Model kontrol ediliyor / indiriliyor: ${MODEL} ..."
  ollama pull "${MODEL}" > /tmp/ollama_pull.log 2>&1 && echo "[Ollama] Model hazır: ${MODEL}" || echo "[Ollama] Model indirilemedi, Akıllı Telemetri Aracı modu aktif kalacak."
) &

# 4. Ana Python REST API sunucusunu başlat (Google Drive canlı senkronizasyonlu)
exec python -u /app/api_server.py --host 0.0.0.0 --port "${PORT_NUM}"
