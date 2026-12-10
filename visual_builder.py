"""
Echophobia AI Copilot — Yapılandırılmış Grafik ve Tablo Üreticisi (Structured UI)
---------------------------------------------------------------------------------
Mobil uygulama (React Native / Expo) ve terminal sohbeti için PNG resim yerine
doğrudan çizilebilir, etkileşimli JSON grafik ve tablo verisi üretir.

Desteklenen Görsel Tipleri (visual.type):
  - "bar_chart"    : Sütun / Yatay çubuk grafik ({title, unit, data: [{label, value, color}]})
  - "table"        : Sütunlu veri tablosu ({title, headers: [...], rows: [[...], ...]})
  - "metric_cards" : KPI özet kartları ({title, cards: [{label, value, subtitle, tone}]})
"""

import re


def build_visual(user_query, nlu, stats):
    """
    Kullanıcı sorusuna, NLU niyetine ve canlı telemetri verisine göre
    en uygun yapılandırılmış görsel nesnesini (bar_chart / table / metric_cards) döner.
    Görsel gerektirmeyen selamlama / serbest sohbetlerde None döner.
    """
    if not stats:
        return None

    q = user_query.lower()
    intent = nlu.get("intent", "")
    io = stats.get("items_objectives", {})
    eg = stats.get("early_game", {})
    clusters = stats.get("hotspots", {}).get("clusters", [])

    wants_table = any(w in q for w in ["tablo", "liste", "listele", "kırılım", "döküm"])
    wants_chart = any(w in q for w in ["grafik", "sütun", "çubuk", "chart", "görsel", "dağılım"])

    # Selamlama, vedalaşma veya kapsam dışı sorularda görsel üretme
    if intent in ("greeting", "farewell", "unknown"):
        return None

    # 1. X/5 Batarya Dağılımı veya Batarya Toplama vs Sunağa Takma
    has_frac = bool(re.search(r"\b[0-5]\s*/\s*5\b", q))
    if "batarya" in q or has_frac or any(w in q for w in ["son kaçma", "5/5", "tüm batarya"]):
        dist = io.get("altar_delivery_distribution", {})
        if any(w in q for w in ["fark", "bulma", "alma", "oran", "dönüşüm"]) and not has_frac:
            data = [
                {"label": "Batarya Bulunan Maç", "value": io.get("matches_with_battery_pickup_pct", 0), "color": "#2E5EAA"},
                {"label": "Sunak Takılan Maç", "value": io.get("matches_with_altar_delivery_pct", 0), "color": "#F4A261"},
                {"label": "Batarya→Sunak Dönüşüm", "value": io.get("battery_to_altar_conversion_pct", 0), "color": "#E76F51"},
                {"label": "Minigame Tamamlama", "value": io.get("minigame_completion_rate", 0), "color": "#2A9D8F"},
            ]
            if wants_table:
                return {
                    "type": "table",
                    "title": f"Batarya Bulma vs Sunağa Takma ({io.get('runner_logged_matches', 0)} Runner Loglu Maç)",
                    "headers": ["Aşama", "Adet / Oran", "Açıklama"],
                    "rows": [
                        ["Yerden Batarya Toplama", f"{io.get('battery_pickups', 0)} adet (%{io.get('matches_with_battery_pickup_pct', 0)} maç)", "En az 1 batarya bulunan maçlar"],
                        ["Sunağa Takma (Altar)", f"{io.get('minigame_completes', 0)} adet (%{io.get('matches_with_altar_delivery_pct', 0)} maç)", "Toplananların %66.0'ı sunağa ulaştı"],
                        ["Minigame Başarısı", f"{io.get('minigame_completes', 0)}/{io.get('minigame_starts', 0)} (%{io.get('minigame_completion_rate', 0)})", f"Adım doğruluğu: %{io.get('minigame_step_accuracy', 0)}"],
                        ["5/5 Tam Kayıtlı Maç", f"{io.get('matches_5_of_5_logged', 0)} maç (%{io.get('matches_5_of_5_logged_pct', 0)})", f"Toplam Runner galibiyeti: {stats['runner_wins']} maç"],
                    ],
                }
            return {
                "type": "bar_chart",
                "title": "Batarya Bulma vs Sunağa Takma Oranları (%)",
                "unit": "%",
                "data": data,
            }

        # 0/5 .. 5/5 maç dağılımı
        palette = ["#E63946", "#F4A261", "#E9C46A", "#457B9D", "#2A9D8F", "#2E5EAA"]
        if wants_table:
            r_tot = max(1, io.get("runner_logged_matches", 1))
            return {
                "type": "table",
                "title": f"Maç Başına Sunağa Takılan Batarya Dağılımı ({r_tot} Runner Loglu Maç)",
                "headers": ["Batarya", "Maç Sayısı", "Oran"],
                "rows": [
                    [f"{k}/5", str(dist.get(k, 0)), f"%{round(dist.get(k, 0) / r_tot * 100, 1)}"]
                    for k in range(6)
                ],
            }
        return {
            "type": "bar_chart",
            "title": f"Sunağa Takılan Batarya Dağılımı ({io.get('runner_logged_matches', 0)} Maç)",
            "unit": "maç",
            "data": [
                {"label": f"{k}/5", "value": int(dist.get(k, 0)), "color": palette[k]}
                for k in range(6)
            ],
        }

    # 2. Kazanma Oranları (query_winrate)
    if intent == "query_winrate":
        if wants_table:
            return {
                "type": "table",
                "title": f"Rol Bazlı Galibiyet Tablosu ({stats['total_matches']} Maç)",
                "headers": ["Rol", "Galibiyet", "Oran", "Ort. Süre"],
                "rows": [
                    ["Hunter (Avcı)", f"{stats['hunter_wins']} maç", f"%{stats['hunter_win_rate']}", f"{stats['hunter_win_avg_dur_min']} dk"],
                    ["Runner (Kaçan)", f"{stats['runner_wins']} maç", f"%{stats['runner_win_rate']}", f"{stats['runner_win_avg_dur_min']} dk"],
                ],
            }
        return {
            "type": "bar_chart",
            "title": f"Kazanma Oranları ({stats['total_matches']} Benzersiz Maç)",
            "unit": "%",
            "data": [
                {"label": "Hunter (Avcı)", "value": stats["hunter_win_rate"], "color": "#E63946"},
                {"label": "Runner (Kaçan)", "value": stats["runner_win_rate"], "color": "#2A9D8F"},
                {"label": "İdeal Hedef", "value": 52.5, "color": "#6C757D"},
            ],
        }

    # 3. Ölüm Bölgeleri / Hotspots (query_hotspots)
    if intent == "query_hotspots" and clusters:
        if wants_chart and not wants_table:
            colors = ["#D62828", "#F77F00", "#E9C46A", "#457B9D"]
            return {
                "type": "bar_chart",
                "title": f"K-Means Ölüm Bölgeleri Dağılımı ({stats['downed_events']} Ölüm)",
                "unit": "ölüm",
                "data": [
                    {"label": f"#{c['rank']} {c['zone_label'].split(' ')[0]}", "value": c["count"], "color": colors[i % len(colors)]}
                    for i, c in enumerate(clusters)
                ],
            }
        return {
            "type": "table",
            "title": f"Construction Haritası — K-Means Ölüm Bölgeleri ({stats['downed_events']} Düşürülme)",
            "headers": ["Sıra", "Bölge / Kat", "Koordinat (X, Z)", "Ölüm", "Pay"],
            "rows": [
                [f"#{c['rank']}", c["zone_label"], f"({c['center_x']}, {c['center_z']})", str(c["count"]), f"%{c['share_pct']}"]
                for c in clusters
            ],
        }

    # 4. Maç Süresi (query_duration)
    if intent == "query_duration":
        return {
            "type": "bar_chart",
            "title": f"Maç Süresi Karşılaştırması ({stats['total_matches']} Maç)",
            "unit": "dk",
            "data": [
                {"label": "Genel Ortalama", "value": stats["avg_duration_min"], "color": "#2E5EAA"},
                {"label": "Medyan Süre", "value": stats["median_duration_min"], "color": "#457B9D"},
                {"label": "Hunter Zaferi", "value": stats["hunter_win_avg_dur_min"], "color": "#E63946"},
                {"label": "Runner Zaferi", "value": stats["runner_win_avg_dur_min"], "color": "#2A9D8F"},
            ],
        }

    # 5. Düşürülme & Kurtarma (query_downed / query_rescue)
    if intent in ("query_downed", "query_rescue"):
        if wants_chart:
            return {
                "type": "bar_chart",
                "title": "Düşürülme ve Kurtarma Olayları",
                "unit": "olay",
                "data": [
                    {"label": "Toplam Düşürülme", "value": stats["downed_events"], "color": "#E63946"},
                    {"label": "Kurtarma Kümesi", "value": stats["rescues"], "color": "#457B9D"},
                    {"label": "Kurtarma Girişimi", "value": stats["rescue_starts"], "color": "#F4A261"},
                    {"label": "Tamamlanan Kurtarma", "value": stats["rescue_completes"], "color": "#2A9D8F"},
                ],
            }
        return {
            "type": "metric_cards",
            "title": f"Düşürülme & Takım Oyunu Özeti ({stats['total_matches']} Maç)",
            "cards": [
                {"label": "Toplam Düşürülme", "value": str(stats["downed_events"]), "subtitle": f"Maç başı {stats['avg_downed_per_match']}", "tone": "danger"},
                {"label": "İlk Düşürülme", "value": f"{eg.get('avg_first_downed_sec', 0)} sn", "subtitle": "Ortalama süre", "tone": "warning"},
                {"label": "Kurtarma Başarısı", "value": f"%{stats['rescue_completion_rate']}", "subtitle": f"{stats['rescue_completes']}/{stats['rescue_starts']} girişim", "tone": "info"},
                {"label": "Toplam Kurtarma", "value": str(stats["rescues"]), "subtitle": f"Maç başı {stats['avg_rescues_per_match']}", "tone": "success"},
            ],
        }

    # 6. Eşya & Görev Özeti (query_items_objectives)
    if intent == "query_items_objectives":
        if wants_table:
            return {
                "type": "table",
                "title": "Eşya, Vault ve Sunak Minigame Tablosu",
                "headers": ["Öğe / Eylem", "Sayı", "Detay"],
                "rows": [
                    ["Batarya Toplama", str(io.get("battery_pickups", 0)), f"{io.get('battery_drops', 0)} yere bırakma"],
                    ["Sunak Teslimi", str(io.get("minigame_completes", 0)), f"Minigame tamamlama: %{io.get('minigame_completion_rate', 0)}"],
                    ["Decoy Toplama", str(io.get("decoy_pickups", 0)), f"{io.get('decoy_throws', 0)} fırlatma"],
                    ["Vault (Atlama)", str(io.get("vault_count", 0)), "Engelden atlama hareketi"],
                ],
            }
        return {
            "type": "bar_chart",
            "title": "Eşya ve Etkileşim Sayıları",
            "unit": "adet",
            "data": [
                {"label": "Batarya", "value": io.get("battery_pickups", 0), "color": "#2A9D8F"},
                {"label": "Vault", "value": io.get("vault_count", 0), "color": "#457B9D"},
                {"label": "Sunak Teslim", "value": io.get("minigame_completes", 0), "color": "#2E5EAA"},
                {"label": "Decoy Alım", "value": io.get("decoy_pickups", 0), "color": "#E9C46A"},
                {"label": "Decoy Atım", "value": io.get("decoy_throws", 0), "color": "#F4A261"},
            ],
        }

    # 7. Denge Tavsiyesi -> Random Forest Özellik Önemi Grafiği (Machairidis 2021)
    if intent == "balance_advice":
        imp = eg.get("feature_importances", {})
        if imp:
            top5 = list(imp.items())[:5]
            colors = ["#E63946", "#F77F00", "#E9C46A", "#2A9D8F", "#457B9D"]
            return {
                "type": "bar_chart",
                "title": f"Maç Sonucunu Belirleyen Faktörler (RF Acc: %{eg.get('rf_cv_accuracy', 0)})",
                "unit": "%",
                "data": [
                    {"label": name.replace(" (sn)", ""), "value": val, "color": colors[i % len(colors)]}
                    for i, (name, val) in enumerate(top5)
                ],
            }

    # 8. Harita Sorgusu (query_map) veya Genel İstatistik Talebi
    if intent == "query_map" or any(w in q for w in ["istatistik", "özet", "rapor", "durum", "grafik", "tablo"]):
        return {
            "type": "metric_cards",
            "title": f"Echophobia Canlı Telemetri Özeti ({stats['total_matches']} Maç)",
            "cards": [
                {"label": "Hunter WR", "value": f"%{stats['hunter_win_rate']}", "subtitle": f"{stats['hunter_wins']} galibiyet", "tone": "danger"},
                {"label": "Runner WR", "value": f"%{stats['runner_win_rate']}", "subtitle": f"{stats['runner_wins']} galibiyet", "tone": "success"},
                {"label": "Ort. Süre", "value": f"{stats['avg_duration_min']} dk", "subtitle": f"{stats['downed_events']} düşürme", "tone": "info"},
                {"label": "Kurtarma Oranı", "value": f"%{stats['rescue_completion_rate']}", "subtitle": f"Minigame: %{io.get('minigame_completion_rate', 0)}", "tone": "warning"},
            ],
        }

    return None


def render_visual_cli(visual):
    """
    Terminalde (py chat.py) test ederken yapılandırılmış görseli şık bir
    ASCII/Unicode sütun grafiği, tablo veya özet kart olarak biçimlendirir.
    """
    if not visual:
        return ""

    vtype = visual.get("type")
    title = visual.get("title", "")
    lines = ["", f"┌─ {title}"]

    if vtype == "bar_chart":
        data = visual.get("data", [])
        unit = visual.get("unit", "")
        max_val = max((d["value"] for d in data), default=1) or 1
        max_lbl = max((len(d["label"]) for d in data), default=10)
        bar_width = 24
        for d in data:
            val = d["value"]
            filled = int(round((val / max_val) * bar_width))
            bar = "█" * filled + "░" * (bar_width - filled)
            val_str = f"%{val}" if unit == "%" else f"{val} {unit}".strip()
            lines.append(f"│ {d['label']:<{max_lbl}} │ {bar} {val_str}")

    elif vtype == "table":
        headers = visual.get("headers", [])
        rows = visual.get("rows", [])
        all_rows = [headers] + rows
        widths = [max(len(str(r[i])) for r in all_rows) for i in range(len(headers))]
        sep = "│ " + " │ ".join("─" * w for w in widths) + " │"
        lines.append("│ " + " │ ".join(f"{str(h):<{widths[i]}}" for i, h in enumerate(headers)) + " │")
        lines.append(sep)
        for r in rows:
            lines.append("│ " + " │ ".join(f"{str(r[i]):<{widths[i]}}" for i, _ in enumerate(headers)) + " │")

    elif vtype == "metric_cards":
        for c in visual.get("cards", []):
            lines.append(f"│ • {c['label']}: {c['value']} ({c.get('subtitle', '')})")

    lines.append("└" + "─" * 56)
    return "\n".join(lines)
