#!/usr/bin/env bash
# ==============================================================================
# Echophobia AI Balance Copilot — Tek Komut Canlı Güncelleme Scripti
# ==============================================================================
# GitHub'a yeni model / yeni dataset / yeni özellik pushladıktan sonra sunucuda:
#   sudo bash update_server.sh
# çalıştırdığınızda tüm mobil uygulamalar otomatik olarak yeni sürümle konuşur!
# ==============================================================================

set -euo pipefail
APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

cd "${APP_DIR}"
echo "[1/3] GitHub'dan en son sürüm çekiliyor..."
git pull origin main

echo "[2/3] Python bağımlılıkları kontrol ediliyor..."
"${APP_DIR}/.venv/bin/pip" install -r "${APP_DIR}/requirements.txt" -q

echo "[3/3] 7/24 AI Copilot servisi yeniden başlatılıyor..."
systemctl restart echophobia-copilot.service
sleep 3
systemctl --no-pager status echophobia-copilot.service | head -n 12

echo ""
echo "[Tamamlandı] Yeni sürüm yayında! Sağlık testi:"
curl -s http://127.0.0.1:8000/api/health
echo ""
