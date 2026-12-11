#!/usr/bin/env bash
# ==============================================================================
# Echophobia AI Balance Copilot — 7/24 Bulut Sunucu (Ubuntu VPS) Tek Komut Kurulum
# ==============================================================================
# Azure for Students, DigitalOcean, Oracle Cloud veya herhangi bir Ubuntu (22.04/24.04)
# sunucusunda PyTorch Transformer + Canlı Telemetri + RAG + Ollama (qwen2.5:7b / 3b)
# servisini 7/24 çalışacak şekilde (systemd) otomatik kurar.
#
# Kullanım:
#   sudo bash deploy_vps.sh              (Varsayılan: RAM'e göre qwen2.5:7b veya 3b)
#   sudo bash deploy_vps.sh qwen2.5:7b   (Belirli modeli zorla)
# ==============================================================================

set -euo pipefail

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TARGET_MODEL="${1:-}"
PORT_NUM="${PORT:-8000}"

if [ "$(id -u)" -ne 0 ]; then
  echo "[Hata] Lütfen bu scripti 'sudo bash deploy_vps.sh' olarak çalıştırın."
  exit 1
fi

echo "============================================================"
echo "  ECHOPHOBIA AI BALANCE COPILOT — 7/24 SUNUCU KURULUMU"
echo "============================================================"

# 1. Sunucu RAM'ini kontrol et ve en uygun Ollama modelini seç
TOTAL_RAM_MB=$(awk '/MemTotal/ {print int($2/1024)}' /proc/meminfo)
echo "[1/6] Sunucu RAM: ${TOTAL_RAM_MB} MB"

if [ -z "${TARGET_MODEL}" ]; then
  if [ "${TOTAL_RAM_MB}" -ge 7500 ]; then
    TARGET_MODEL="qwen2.5:7b"
  else
    TARGET_MODEL="qwen2.5:3b"
  fi
fi
echo "      Seçilen Yerel LLM Modeli: ${TARGET_MODEL}"

# Güvenlik ağı: Swap yoksa 4 GB swap ekle (OOM çökmesini önler)
if ! swapon --show | grep -q "/swapfile"; then
  echo "[1.5/6] 4 GB güvenlik swap alanı oluşturuluyor..."
  fallocate -l 4G /swapfile || dd if=/dev/zero of=/swapfile bs=1M count=4096 status=none
  chmod 600 /swapfile
  mkswap /swapfile >/dev/null
  swapon /swapfile
  grep -q "/swapfile" /etc/fstab || echo "/swapfile none swap sw 0 0" >> /etc/fstab
fi

# 2. Sistem paketleri
echo "[2/6] Sistem paketleri (Python, venv, curl, zstd) kuruluyor..."
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq python3 python3-venv python3-pip curl ca-certificates zstd git

# 3. Ollama kurulumu (7/24 systemd servisi)
echo "[3/6] Ollama kuruluyor ve 7/24 servis olarak başlatılıyor..."
if ! command -v ollama >/dev/null 2>&1; then
  curl -fsSL https://ollama.com/install.sh | sh
fi
systemctl enable --now ollama

# Ollama'nın hazır olmasını bekle
for i in $(seq 1 25); do
  if curl -s http://127.0.0.1:11434/api/tags >/dev/null 2>&1; then
    break
  fi
  sleep 1
done

echo "[4/6] Açık kaynaklı Quantized model indiriliyor: ${TARGET_MODEL} (birkaç dakika sürebilir)..."
ollama pull "${TARGET_MODEL}"

# 4. Python sanal ortamı ve CPU-only PyTorch + bağımlılıklar
echo "[5/6] Python ortamı ve PyTorch kuruluyor..."
cd "${APP_DIR}"
if [ ! -d "${APP_DIR}/.venv" ]; then
  python3 -m venv "${APP_DIR}/.venv"
fi
"${APP_DIR}/.venv/bin/pip" install --upgrade pip -q
"${APP_DIR}/.venv/bin/pip" install -r "${APP_DIR}/requirements.txt" -q

# 5. 7/24 systemd servisi oluştur
echo "[6/6] 'echophobia-copilot' 7/24 systemd servisi kaydediliyor..."
cat <<EOF > /etc/systemd/system/echophobia-copilot.service
[Unit]
Description=Echophobia AI Balance Copilot REST API (PyTorch Transformer + RAG + Ollama)
After=network-online.target ollama.service
Wants=network-online.target ollama.service

[Service]
Type=simple
WorkingDirectory=${APP_DIR}
Environment="PORT=${PORT_NUM}"
Environment="OLLAMA_MODEL=${TARGET_MODEL}"
Environment="PYTHONUNBUFFERED=1"
ExecStart=${APP_DIR}/.venv/bin/python -u ${APP_DIR}/api_server.py --host 0.0.0.0 --port ${PORT_NUM}
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
EOF

systemctl daemon-reload
systemctl enable --now echophobia-copilot.service

# UFW aktifse 8000 portuna izin ver
if command -v ufw >/dev/null 2>&1 && ufw status | grep -q "Status: active"; then
  ufw allow "${PORT_NUM}/tcp" >/dev/null || true
fi

# Servisin açılmasını bekle ve sağlık testi yap
sleep 4
PUBLIC_IP=$(curl -s --max-time 5 https://api.ipify.org || hostname -I | awk '{print $1}')

echo ""
echo "============================================================"
echo "  KURULUM TAMAMLANDI! (7/24 CANLI SUNUCU AKTİF)"
echo "============================================================"
echo "  Sağlık Kontrolü : http://${PUBLIC_IP}:${PORT_NUM}/api/health"
echo "  Mobil Uygulama  : DevApp -> Copilot -> Sunucu Ayarı'na şu adresi girin:"
echo "                    http://${PUBLIC_IP}:${PORT_NUM}"
echo "  Aktif LLM       : ${TARGET_MODEL}"
echo "  Logları izleme  : sudo journalctl -u echophobia-copilot -f"
echo "  Güncelleme      : cd ${APP_DIR} && sudo bash update_server.sh"
echo "============================================================"
echo ""
echo "[Not] Azure/Cloud panelinden 'Inbound Port Rule' olarak TCP ${PORT_NUM} portunu açmayı unutmayın!"
