"""
Echophobia AI Copilot — Yerel REST API & Yapılandırılmış Grafik Testi
"""

import threading
import requests
from api_server import create_server
from visual_builder import render_visual_cli


def run_api_tests():
    port = 8099
    server, _ = create_server(host="127.0.0.1", port=port, auto_sync=False)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"

    try:
        # 1. /api/health
        r = requests.get(f"{base}/api/health", timeout=5)
        assert r.status_code == 200, f"Health fail: {r.status_code}"
        health = r.json()
        print("[OK] GET /api/health ->", health["status"], "| LLM:", health["llm_model"], "| Maç:", health["total_matches"])

        # 2. /api/stats
        r = requests.get(f"{base}/api/stats", timeout=5)
        assert r.status_code == 200
        stats = r.json()
        print(f"[OK] GET /api/stats  -> Hunter %{stats['hunter_win_rate']} vs Runner %{stats['runner_win_rate']} | Hotspots: {len(stats['hotspots']['clusters'])}")

        # 3. /api/chat -> bar_chart, table, metric_cards doğrulaması
        cases = [
            ("4/5 batarya takılan kaç maç var", "bar_chart"),
            ("ölüm bölgelerini tablo olarak göster", "table"),
            ("kazanma oranları nedir", "bar_chart"),
            ("hunter yakalama sayısı", "metric_cards"),
        ]
        for msg, expected_vtype in cases:
            r = requests.post(f"{base}/api/chat", json={"message": msg}, timeout=60)
            assert r.status_code == 200
            payload = r.json()
            v = payload.get("visual")
            assert v is not None and v.get("type") == expected_vtype, f"Beklenen {expected_vtype}, gelen: {v}"
            print(f"\n[OK] POST /api/chat ('{msg}') -> visual.type = {v['type']}")
            print("     Reply:", payload["reply"])
            print(render_visual_cli(v))

        # 4. /api/reset
        r = requests.post(f"{base}/api/reset", json={}, timeout=5)
        assert r.status_code == 200 and r.json()["status"] == "reset_ok"
        print("\n[OK] POST /api/reset -> Hafıza sıfırlandı.")
        print("\n[BAŞARILI] Tüm mobil API ve yapılandırılmış grafik testleri geçti!")
    finally:
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    run_api_tests()
