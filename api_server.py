"""
Echophobia AI Copilot — Mobil Uygulama İçin Yerel REST API Sunucusu
-------------------------------------------------------------------
Echophobia_DevApp (React Native / Expo) uygulamasının bilgisayarınızdaki
yerel yapay zekâ motoruna (PyTorch Transformer + Representation + Canlı Telemetri
+ RAG + Ollama Quantized LLM) bağlanabilmesi için sıfır bağımlılıklı HTTP REST API.

Uç Noktalar (Endpoints):
  GET  /api/health  -> Sunucu, Ollama modeli ve canlı maç sayısı durumu
  GET  /api/stats   -> Canlı telemetri özeti (?coords=1 ile ham ısı haritası koordinatları dahil)
  POST /api/chat    -> Body: {"message": "..."}
                       Dönen JSON: {"reply": "...", "visual": {...}|null, "meta": {...}}
  POST /api/sync    -> Google Drive'dan canlı yeni maçları çeker ve RAG'i günceller
  POST /api/reset   -> Sohbet hafızasını (Conversation Memory) sıfırlar

Kullanım:
  py api_server.py
  (Varsayılan port: 8000 | Aynı Wi-Fi'deki telefonunuzdan http://<PC_IP>:8000 adresine bağlanın.)
"""

import os
import json
import socket
import threading
import argparse
from urllib.parse import urlparse, parse_qs
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from chat import EchophobiaChatbot
from nlp_summary_bridge import HybridMatchSummarizer


def get_local_lan_ip():
    """Bilgisayarın yerel Wi-Fi (LAN) IP adresini bulur (mobil bağlantı için)."""
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


def create_server(host="0.0.0.0", port=8000, auto_sync=True, llm_model=None):
    bot = EchophobiaChatbot(auto_sync=auto_sync, llm_model=llm_model)
    summarizer = HybridMatchSummarizer()
    bot_lock = threading.Lock()

    class CopilotAPIHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            print(f"[API] {self.client_address[0]} - {format % args}")

        def _send_json(self, status_code, payload):
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
            self.end_headers()
            self.wfile.write(body)

        def do_OPTIONS(self):
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
            self.end_headers()

        def do_GET(self):
            parsed = urlparse(self.path)
            path = parsed.path.rstrip("/")
            qs = parse_qs(parsed.query)

            if path in ("", "/api/health"):
                with bot_lock:
                    bot.llm.refresh_status()
                    payload = {
                        "status": "ok",
                        "service": "Echophobia AI Balance Copilot API",
                        "version": "3.3",
                        "llm_available": bot.llm.available,
                        "llm_model": bot.llm.model_name if bot.llm.available else None,
                        "installed_models": bot.llm.installed_models,
                        "nlu_architecture": "Hybrid (PyTorch Transformer Block + BPE + Representation Embeddings)",
                        "nlp_summary_available": summarizer.available,
                        "nlp_summary_model": summarizer.model_name,
                        "total_matches": bot.stats["total_matches"] if bot.stats else 0,
                        "total_raw_files": bot.stats["total_raw_files"] if bot.stats else 0,
                    }
                self._send_json(200, payload)
                return

            if path == "/api/stats":
                include_coords = qs.get("coords", ["0"])[0] == "1"
                with bot_lock:
                    if not bot.stats:
                        self._send_json(503, {"error": "Telemetri verisi hazır değil."})
                        return
                    data = dict(bot.stats)
                    if not include_coords and "hotspots" in data:
                        data["hotspots"] = {"clusters": data["hotspots"].get("clusters", [])}
                self._send_json(200, data)
                return

            self._send_json(404, {"error": f"Bilinmeyen uç nokta: {self.path}"})

        def do_POST(self):
            parsed = urlparse(self.path)
            path = parsed.path.rstrip("/")

            length = int(self.headers.get("Content-Length", 0))
            raw_body = self.rfile.read(length) if length > 0 else b"{}"
            try:
                body = json.loads(raw_body.decode("utf-8")) if raw_body else {}
            except Exception:
                self._send_json(400, {"error": "Geçersiz JSON gövdesi."})
                return

            if path == "/api/chat":
                message = str(body.get("message", "")).strip()
                if not message:
                    self._send_json(400, {"error": "'message' alanı boş olamaz."})
                    return

                with bot_lock:
                    reply, trace = bot.respond_with_trace(message)

                nlu = trace.get("nlu", {})
                response_payload = {
                    "reply": reply,
                    "visual": trace.get("visual"),
                    "meta": {
                        "intent": nlu.get("intent"),
                        "confidence": nlu.get("confidence"),
                        "entities": nlu.get("entities", {}),
                        "semantic_sim": nlu.get("semantic_sim"),
                        "top_attended_tokens": nlu.get("top_attended_tokens", []),
                        "rag_sources": trace.get("rag_chunks", []),
                        "engine": trace.get("engine"),
                        "memory_turns": trace.get("memory_turns", 0),
                    },
                }
                self._send_json(200, response_payload)
                return

            if path == "/api/sync":
                with bot_lock:
                    msg = bot.sync_live_data()
                    tot = bot.stats["total_matches"] if bot.stats else 0
                    raw_cnt = bot.stats["total_raw_files"] if bot.stats else 0
                self._send_json(200, {"message": msg, "total_matches": tot, "total_raw_files": raw_cnt})
                return

            if path == "/api/reset":
                with bot_lock:
                    bot.llm.clear_memory()
                    bot.context = {
                        "last_role": None,
                        "last_map": None,
                        "last_intent": None,
                        "last_query": None,
                        "last_tool_payload": None,
                    }
                self._send_json(200, {"status": "reset_ok", "message": "Sohbet hafızası sıfırlandı."})
                return

            if path == "/api/nlp/summarize":
                high_div = bool(body.get("highDiversity", body.get("high_diversity", True)))
                regen = bool(body.get("regenerate", False))
                result = summarizer.summarize(body, high_diversity=high_div, regenerate=regen)
                self._send_json(200, result)
                return

            if path == "/api/nlp/summarize_batch":
                items = body.get("matches", [])
                if not isinstance(items, list):
                    self._send_json(400, {"error": "'matches' alanı liste olmalıdır."})
                    return
                high_div = bool(body.get("highDiversity", body.get("high_diversity", True)))
                regen = bool(body.get("regenerate", False))
                results = summarizer.summarize_batch(items[:100], high_diversity=high_div, regenerate=regen)
                self._send_json(200, {"results": results, "model": summarizer.model_name})
                return

            self._send_json(404, {"error": f"Bilinmeyen uç nokta: {self.path}"})

    server = ThreadingHTTPServer((host, port), CopilotAPIHandler)
    return server, bot


def main():
    parser = argparse.ArgumentParser(description="Echophobia AI Copilot Yerel REST API Sunucusu")
    parser.add_argument("--host", default="0.0.0.0", help="Dinlenecek IP (varsayılan: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=8000, help="Port numarası (varsayılan: 8000)")
    parser.add_argument("--no-sync", action="store_true", help="Başlangıçta Google Drive senkronizasyonunu atla")
    parser.add_argument("--model", default=None, help="Belirli Ollama modeli (örn. qwen2.5:7b)")
    args = parser.parse_args()

    print("=" * 70)
    print("   ECHOPHOBIA AI BALANCE COPILOT — MOBİL UYGULAMA REST API SUNUCUSU")
    print("=" * 70)
    server, bot = create_server(host=args.host, port=args.port, auto_sync=not args.no_sync, llm_model=args.model)
    lan_ip = get_local_lan_ip()

    print(f"[Sunucu Aktif] Yerel Bilgisayar : http://127.0.0.1:{args.port}")
    print(f"[Sunucu Aktif] Mobil (Aynı WiFi) : http://{lan_ip}:{args.port}")
    print(f"[Aktif LLM]    Ollama Modeli     : {bot.llm.model_name if bot.llm.available else 'Kapalı (Akıllı Araç Modu)'}")
    print("[Uç Noktalar]  GET /api/health | GET /api/stats | POST /api/chat | POST /api/nlp/summarize | POST /api/nlp/summarize_batch | POST /api/sync | POST /api/reset")
    print("Durdurmak için CTRL+C tuşlarına basın.\n")

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[Kapatıldı] Echophobia AI Copilot API sunucusu durduruldu.")
        server.server_close()


if __name__ == "__main__":
    main()
