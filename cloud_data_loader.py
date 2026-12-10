"""
Echophobia Canlı Telemetri Senkronizasyonu ve İleri Düzey Analitik Motoru (v2)
------------------------------------------------------------------------------
Literatür Uyumları:
  1. Çok Oyunculu Maç & Olay Tekilleştirme (Deduplication):
     Aynı maçtaki oyuncuların (1 Hunter + 3 Runner) ayrı JSON kayıtlarını zaman damgası
     ve maç süresine göre tek benzersiz karşılaşma altında birleştirir.
  2. Mekânsal Ölüm Bölgesi & Isı Haritası Analizi (Gagné et al., 2011; Balance & Flow Maps):
     PlayerDownedLocation ve RescueClusterFormed 3B koordinatları üzerinde K-Means kümeleme
     ile haritadaki en tehlikeli darboğaz ve ölüm bölgelerini (Hotspots) otomatik keşfeder.
  3. Erken Oyun Etkisi ve Maç Sonucu Tahmini (Machairidis, 2021):
     İlk 60 saniyedeki düşürülme (early downed) ve sunak teslimlerinin (AltarDelivered)
     kazanma oranına etkisini ve Random Forest Özellik Önemini (Feature Importance) hesaplar.
"""

import os
import json
import re
from datetime import datetime
import numpy as np
import requests
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score

CLOUD_WEBHOOK_URL = "https://script.google.com/macros/s/AKfycbzCu4S1_VfJIl_gG_BTHFHCZUWioUZZj6Y-8yhZnEW1kcLAAtwMm9W6oWRyfAgl0aoo/exec"
CACHE_FILE = os.path.join(os.path.dirname(__file__), "cloud_cache.json")

GLOBAL_MATCH_EVENTS = {"PlayerDownedLocation", "RescueClusterFormed"}
COORD_RE = re.compile(r"\(([-\d.]+),\s*([-\d.]+),\s*([-\d.]+)\)")


def check_and_sync_cloud():
    """
    Google Drive'ı canlı sorgular. Drive'da yeni maç oturumları varsa yerel önbelleği
    günceller; çevrimdışı durumlarda yerel cloud_cache.json ile kesintisiz çalışır.
    """
    cached_count = 0
    if os.path.exists(CACHE_FILE):
        try:
            with open(CACHE_FILE, "r", encoding="utf-8") as f:
                cached_data = json.load(f)
                cached_count = len(cached_data.get("data", []))
        except Exception:
            cached_count = 0

    print("[Bulut Senkronizasyonu] Google Drive kontrol ediliyor...")
    try:
        response = requests.get(CLOUD_WEBHOOK_URL, timeout=10)
        response.raise_for_status()
        match = re.search(r"\{.*\}", response.text, re.DOTALL)
        if match:
            new_data = json.loads(match.group(0), strict=False)
            live_count = len(new_data.get("data", []))

            if live_count != cached_count or not os.path.exists(CACHE_FILE):
                with open(CACHE_FILE, "w", encoding="utf-8") as f:
                    json.dump(new_data, f, ensure_ascii=False, indent=2)
                diff = live_count - cached_count
                if diff > 0:
                    print(f"[Canlı Güncelleme] Drive'dan {diff} YENİ maç oturumu eklendi! (Toplam: {live_count})")
                else:
                    print(f"[Canlı Güncelleme] Önbellek senkronize edildi. (Toplam: {live_count} dosya)")
                return new_data, diff
            else:
                print(f"[Güncel] Yeni dosya yok. Sistem en son Drive verisiyle çalışıyor. ({live_count} dosya)")
                return new_data, 0
    except Exception as e:
        print(f"[Bilgi] Drive'a anlık erişilemedi, yerel önbellek kullanılıyor ({cached_count} dosya).")
        if os.path.exists(CACHE_FILE):
            with open(CACHE_FILE, "r", encoding="utf-8") as f:
                return json.load(f), 0
    return None, 0


def parse_coords(details):
    m = COORD_RE.search(str(details))
    if m:
        return (float(m.group(1)), float(m.group(2)), float(m.group(3)))
    return None


def cluster_unique_matches(sessions):
    """
    Aynı karşılaşmada oynayan oyuncuların ayrı dosyalarını tarih damgası (<90 sn)
    ve maç süresine (<8 sn) göre tek bir benzersiz maç altında birleştirir.
    Global olayları (+-1.5 sn) ve birebir kopya olayları (+-0.15 sn) tekilleştirir.
    """
    parsed = []
    for s in sessions:
        fn = s.get("fileName", "")
        dur = round(float(s.get("totalDuration", 0)), 1)
        res = s.get("matchResult", "")
        map_name = s.get("mapName", "Construction")
        m = re.search(r"session_(\d{8}_\d{6})", fn)
        dt = datetime.strptime(m.group(1), "%Y%m%d_%H%M%S") if m else datetime.min
        parsed.append({
            "dt": dt,
            "dur": dur,
            "res": res,
            "map": map_name,
            "events": s.get("events", []),
            "file": fn,
            "role": s.get("role", ""),
        })

    parsed.sort(key=lambda x: x["dt"])

    matches = []
    for item in parsed:
        found = False
        for m in matches:
            time_diff = abs((item["dt"] - m["dt"]).total_seconds())
            dur_diff = abs(item["dur"] - m["dur"])
            if time_diff < 90 and dur_diff < 8:
                m["players"].append(item["role"])
                for new_ev in item["events"]:
                    ev_name = new_ev.get("eventName")
                    ev_t = float(new_ev.get("t", 0))
                    ev_det = new_ev.get("details", "")

                    if ev_name in GLOBAL_MATCH_EVENTS:
                        is_dup = any(
                            ex.get("eventName") == ev_name and abs(float(ex.get("t", 0)) - ev_t) < 1.5
                            for ex in m["events"]
                        )
                    else:
                        is_dup = any(
                            ex.get("eventName") == ev_name
                            and ex.get("details", "") == ev_det
                            and abs(float(ex.get("t", 0)) - ev_t) < 0.15
                            for ex in m["events"]
                        )
                    if not is_dup:
                        m["events"].append(new_ev)
                found = True
                break

        if not found:
            matches.append({
                "dt": item["dt"],
                "dur": item["dur"],
                "res": item["res"],
                "map": item["map"],
                "players": [item["role"]],
                "events": list(item["events"]),
            })
    return matches


def _describe_zone(x, y, z, x_mid, z_mid):
    ns = "Kuzey" if z >= z_mid else "Güney"
    ew = "Doğu" if x >= x_mid else "Batı"
    if y < -1.0:
        floor = "Alt Kat / Bodrum"
    elif y > 3.5:
        floor = "Üst Kat / İskele"
    else:
        floor = "Zemin Kat"
    return f"{ns}-{ew} ({floor})"


def analyze_spatial_hotspots(downed_coords, rescue_coords, n_clusters=4):
    """
    Gagné et al. (2011) ve GameAnalytics Balance & Flow Maps yaklaşımıyla
    ölüm koordinatlarını K-Means ile mekânsal ölüm bölgelerine (Hotspots) ayırır.
    """
    if len(downed_coords) < n_clusters:
        return {"clusters": [], "downed_coords": downed_coords, "rescue_coords": rescue_coords}

    arr = np.array(downed_coords)  # (N, 3) -> X, Y, Z
    xz = arr[:, [0, 2]]
    x_mid = float(np.median(arr[:, 0]))
    z_mid = float(np.median(arr[:, 2]))

    km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = km.fit_predict(xz)

    total_pts = len(downed_coords)
    clusters = []
    for cid in range(n_clusters):
        pts = arr[labels == cid]
        cnt = int(len(pts))
        cx, cy, cz = float(pts[:, 0].mean()), float(pts[:, 1].mean()), float(pts[:, 2].mean())
        clusters.append({
            "cluster_id": cid + 1,
            "zone_label": _describe_zone(cx, cy, cz, x_mid, z_mid),
            "center_x": round(cx, 1),
            "center_y": round(cy, 1),
            "center_z": round(cz, 1),
            "count": cnt,
            "share_pct": round((cnt / total_pts) * 100, 1),
        })

    clusters.sort(key=lambda c: c["count"], reverse=True)
    for rank, c in enumerate(clusters, start=1):
        c["rank"] = rank

    return {
        "clusters": clusters,
        "downed_coords": downed_coords,
        "rescue_coords": rescue_coords,
    }


def analyze_early_game_and_rf(match_rows):
    """
    Machairidis (2021) yaklaşımıyla:
    1) İlk 60 saniyedeki düşürülme ve sunak teslimlerinin maç sonucuna etkisini ölçer.
    2) Random Forest sınıflandırıcısı ile maç sonucunu en çok belirleyen faktörleri (Feature Importance) çıkarır.
    """
    labeled = [r for r in match_rows if r["hunter_win"] in (0, 1)]
    if not labeled:
        return {}

    early_downed = [r for r in labeled if r["first_downed_t"] is not None and r["first_downed_t"] <= 60.0]
    late_or_none = [r for r in labeled if r["first_downed_t"] is None or r["first_downed_t"] > 60.0]

    early_h_wr = round(100.0 * sum(r["hunter_win"] for r in early_downed) / len(early_downed), 1) if early_downed else 0.0
    late_h_wr = round(100.0 * sum(r["hunter_win"] for r in late_or_none) / len(late_or_none), 1) if late_or_none else 0.0

    first_times = [r["first_downed_t"] for r in labeled if r["first_downed_t"] is not None]
    avg_first_downed = round(float(np.mean(first_times)), 1) if first_times else 0.0

    with_altar = [r for r in labeled if r["altar_deliveries"] >= 1]
    no_altar = [r for r in labeled if r["altar_deliveries"] == 0]
    with_altar_r_wr = round(100.0 * sum(1 - r["hunter_win"] for r in with_altar) / len(with_altar), 1) if with_altar else 0.0
    no_altar_r_wr = round(100.0 * sum(1 - r["hunter_win"] for r in no_altar) / len(no_altar), 1) if no_altar else 0.0

    # Random Forest Özellik Önemi (Feature Importance) & 5-Katlı Çapraz Doğrulama
    feature_names = [
        "Maç Süresi (sn)",
        "Toplam Düşürülme",
        "İlk Düşürülme Süresi (sn)",
        "Kurtarma Sayısı",
        "Sunak Teslimi",
        "Decoy Fırlatma",
        "Batarya Toplama",
        "Vault (Atlama)",
    ]
    X = np.array([
        [
            r["dur"],
            r["downed"],
            r["first_downed_t"] if r["first_downed_t"] is not None else r["dur"],
            r["rescues"],
            r["altar_deliveries"],
            r["decoy_throws"],
            r["battery_pickups"],
            r["vaults"],
        ]
        for r in labeled
    ])
    y = np.array([r["hunter_win"] for r in labeled])

    rf_cv_acc = 0.0
    importances = {}
    if len(set(y)) == 2 and len(y) >= 15:
        rf = RandomForestClassifier(n_estimators=150, max_depth=5, random_state=42, class_weight="balanced")
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        rf_cv_acc = round(float(cross_val_score(rf, X, y, cv=cv, scoring="accuracy").mean()) * 100, 1)
        rf.fit(X, y)
        importances = {
            name: round(float(imp) * 100, 1)
            for name, imp in sorted(zip(feature_names, rf.feature_importances_), key=lambda kv: kv[1], reverse=True)
        }

    return {
        "avg_first_downed_sec": avg_first_downed,
        "early_downed_match_count": len(early_downed),
        "early_downed_hunter_wr": early_h_wr,
        "late_or_no_downed_match_count": len(late_or_none),
        "late_or_no_downed_hunter_wr": late_h_wr,
        "with_altar_match_count": len(with_altar),
        "with_altar_runner_wr": with_altar_r_wr,
        "no_altar_runner_wr": no_altar_r_wr,
        "rf_cv_accuracy": rf_cv_acc,
        "feature_importances": importances,
    }


def get_telemetry_stats(auto_sync=True):
    """
    Chatbot ve web arayüzü için tüm canlı telemetri metriklerini, mekânsal ölüm
    bölgelerini (hotspots) ve erken oyun analizlerini hesaplar.
    """
    if auto_sync or not os.path.exists(CACHE_FILE):
        data, _ = check_and_sync_cloud()
    else:
        with open(CACHE_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)

    if not data or "data" not in data:
        return None

    sessions = data["data"]
    unique_matches = cluster_unique_matches(sessions)
    total_matches = len(unique_matches)

    hunter_wins = 0
    runner_wins = 0
    durations = []
    hunter_win_durs = []
    runner_win_durs = []

    downed_events = 0
    rescues = 0
    rescue_starts = 0
    rescue_completes = 0

    decoy_pickups = 0
    decoy_throws = 0
    battery_pickups = 0
    battery_drops = 0
    vaults = 0

    minigame_starts = 0
    minigame_completes = 0
    minigame_step_success = 0
    minigame_step_fail = 0

    downed_coords = []
    rescue_coords = []
    maps_data = {}
    match_rows = []

    runner_logged_matches = 0
    hunter_only_matches = 0
    matches_with_bat_pickup = 0
    matches_with_altar_deliv = 0
    matches_5_of_5_logged = 0
    altar_dist = {0: 0, 1: 0, 2: 0, 3: 0, 4: 0, 5: 0}

    for m in unique_matches:
        has_runner_log = any("runner" in str(p).lower() for p in m.get("players", []))
        if has_runner_log:
            runner_logged_matches += 1
        else:
            hunter_only_matches += 1
        dur = m["dur"]
        durations.append(dur)
        res = str(m.get("res", "")).lower()
        m_name = m.get("map", "Construction")
        if m_name not in maps_data:
            maps_data[m_name] = {"total": 0, "hunter_wins": 0, "runner_wins": 0}
        maps_data[m_name]["total"] += 1

        h_win_flag = -1
        if "hunter" in res:
            hunter_wins += 1
            maps_data[m_name]["hunter_wins"] += 1
            hunter_win_durs.append(dur)
            h_win_flag = 1
        elif "runner" in res:
            runner_wins += 1
            maps_data[m_name]["runner_wins"] += 1
            runner_win_durs.append(dur)
            h_win_flag = 0

        m_downed = 0
        m_first_downed = None
        m_rescues = 0
        m_altars = 0
        m_decoy_t = 0
        m_bat_p = 0
        m_vaults = 0

        for ev in m.get("events", []):
            ev_name = ev.get("eventName", "")
            ev_det = str(ev.get("details", ""))
            ev_t = float(ev.get("t", 0))

            if ev_name == "PlayerDownedLocation":
                downed_events += 1
                m_downed += 1
                if m_first_downed is None or ev_t < m_first_downed:
                    m_first_downed = ev_t
                c = parse_coords(ev_det)
                if c:
                    downed_coords.append(c)
            elif ev_name == "RescueClusterFormed":
                rescues += 1
                m_rescues += 1
                c = parse_coords(ev_det)
                if c:
                    rescue_coords.append(c)
            elif ev_name == "RescueStart":
                rescue_starts += 1
            elif ev_name == "RescueComplete":
                rescue_completes += 1
            elif ev_name == "ItemPickup":
                if "Decoy" in ev_det:
                    decoy_pickups += 1
                elif "Battery" in ev_det:
                    battery_pickups += 1
                    m_bat_p += 1
            elif ev_name == "ItemThrow":
                if "Decoy" in ev_det:
                    decoy_throws += 1
                    m_decoy_t += 1
            elif ev_name == "ItemDrop":
                if "Battery" in ev_det:
                    battery_drops += 1
            elif ev_name == "Vault":
                vaults += 1
                m_vaults += 1
            elif ev_name == "MinigameStart":
                minigame_starts += 1
            elif ev_name == "MinigameComplete":
                minigame_completes += 1
                m_altars += 1
            elif ev_name == "MinigameStepSuccess":
                minigame_step_success += 1
            elif ev_name == "MinigameStepFail":
                minigame_step_fail += 1

        if has_runner_log:
            if m_bat_p >= 1:
                matches_with_bat_pickup += 1
            if m_altars >= 1:
                matches_with_altar_deliv += 1
            capped_alt = min(m_altars, 5)
            altar_dist[capped_alt] = altar_dist.get(capped_alt, 0) + 1
        if m_altars >= 5:
            matches_5_of_5_logged += 1

        match_rows.append({
            "dur": dur,
            "hunter_win": h_win_flag,
            "downed": m_downed,
            "first_downed_t": m_first_downed,
            "rescues": m_rescues,
            "altar_deliveries": m_altars,
            "decoy_throws": m_decoy_t,
            "battery_pickups": m_bat_p,
            "vaults": m_vaults,
        })

    avg_duration_min = (float(np.mean(durations)) / 60.0) if durations else 0.0
    median_duration_min = (float(np.median(durations)) / 60.0) if durations else 0.0
    h_win_dur_min = (float(np.mean(hunter_win_durs)) / 60.0) if hunter_win_durs else 0.0
    r_win_dur_min = (float(np.mean(runner_win_durs)) / 60.0) if runner_win_durs else 0.0

    hunter_win_rate = (hunter_wins / total_matches) * 100.0 if total_matches > 0 else 0.0
    runner_win_rate = (runner_wins / total_matches) * 100.0 if total_matches > 0 else 0.0

    total_steps = minigame_step_success + minigame_step_fail
    minigame_step_acc = (minigame_step_success / total_steps * 100.0) if total_steps > 0 else 0.0
    minigame_comp_rate = (minigame_completes / minigame_starts * 100.0) if minigame_starts > 0 else 0.0
    rescue_comp_rate = (rescue_completes / rescue_starts * 100.0) if rescue_starts > 0 else 0.0

    hotspots = analyze_spatial_hotspots(downed_coords, rescue_coords, n_clusters=4)
    early_game = analyze_early_game_and_rf(match_rows)

    return {
        "total_raw_files": len(sessions),
        "total_matches": total_matches,
        "hunter_wins": hunter_wins,
        "runner_wins": runner_wins,
        "hunter_win_rate": round(hunter_win_rate, 1),
        "runner_win_rate": round(runner_win_rate, 1),
        "avg_duration_min": round(avg_duration_min, 2),
        "median_duration_min": round(median_duration_min, 2),
        "hunter_win_avg_dur_min": round(h_win_dur_min, 2),
        "runner_win_avg_dur_min": round(r_win_dur_min, 2),
        "downed_events": downed_events,
        "avg_downed_per_match": round(downed_events / total_matches, 2) if total_matches else 0.0,
        "rescues": rescues,
        "avg_rescues_per_match": round(rescues / total_matches, 2) if total_matches else 0.0,
        "rescue_starts": rescue_starts,
        "rescue_completes": rescue_completes,
        "rescue_completion_rate": round(rescue_comp_rate, 1),
        "maps_data": maps_data,
        "items_objectives": {
            "required_batteries_for_escape": 5,
            "runner_logged_matches": runner_logged_matches,
            "hunter_only_matches": hunter_only_matches,
            "decoy_pickups": decoy_pickups,
            "decoy_throws": decoy_throws,
            "battery_pickups": battery_pickups,
            "battery_drops": battery_drops,
            "battery_to_altar_conversion_pct": round((minigame_completes / battery_pickups) * 100.0, 1) if battery_pickups else 0.0,
            "matches_with_battery_pickup": matches_with_bat_pickup,
            "matches_with_battery_pickup_pct": round((matches_with_bat_pickup / runner_logged_matches) * 100.0, 1) if runner_logged_matches else 0.0,
            "matches_with_altar_delivery": matches_with_altar_deliv,
            "matches_with_altar_delivery_pct": round((matches_with_altar_deliv / runner_logged_matches) * 100.0, 1) if runner_logged_matches else 0.0,
            "matches_5_of_5_logged": matches_5_of_5_logged,
            "matches_5_of_5_logged_pct": round((matches_5_of_5_logged / runner_logged_matches) * 100.0, 1) if runner_logged_matches else 0.0,
            "altar_delivery_distribution": altar_dist,
            "vault_count": vaults,
            "minigame_starts": minigame_starts,
            "minigame_completes": minigame_completes,
            "minigame_step_success": minigame_step_success,
            "minigame_step_fail": minigame_step_fail,
            "minigame_step_accuracy": round(minigame_step_acc, 1),
            "minigame_completion_rate": round(minigame_comp_rate, 1),
        },
        "hotspots": hotspots,
        "early_game": early_game,
    }


if __name__ == "__main__":
    stats = get_telemetry_stats(auto_sync=False)
    if stats:
        io = stats["items_objectives"]
        eg = stats["early_game"]
        print("\n" + "=" * 62)
        print("         ECHOPHOBIA İLERİ DÜZEY TELEMETRİ ANALİZİ (v2)        ")
        print("=" * 62)
        print(f"Ham Dosya / Tekil Maç       : {stats['total_raw_files']} dosya -> {stats['total_matches']} benzersiz maç")
        print(f"Hunter / Runner Galibiyet   : %{stats['hunter_win_rate']} ({stats['hunter_wins']}) vs %{stats['runner_win_rate']} ({stats['runner_wins']})")
        print(f"Ortalama Maç Süresi         : {stats['avg_duration_min']} dk (Hunter zaferi: {stats['hunter_win_avg_dur_min']} dk | Runner zaferi: {stats['runner_win_avg_dur_min']} dk)")
        print(f"Düşürülme / Kurtarma        : {stats['downed_events']} düşürme ({stats['avg_downed_per_match']}/maç) | {stats['rescues']} kurtarma")
        print(f"Kurtarma Tamamlama Oranı    : %{stats['rescue_completion_rate']} ({stats['rescue_completes']}/{stats['rescue_starts']} girişim)")
        print(f"Eşya & Hareket              : {io['battery_pickups']} Batarya | {io['decoy_pickups']} Decoy ({io['decoy_throws']} fırlatma) | {io['vault_count']} Vault")
        print(f"Sunak Minigame              : {io['minigame_completes']}/{io['minigame_starts']} tamamlandı (%{io['minigame_completion_rate']}) | Adım Başarısı: %{io['minigame_step_accuracy']}")
        print("-" * 62)
        print("[Ölüm Bölgeleri / Spatial Hotspots (Gagné 2011)]")
        for c in stats["hotspots"]["clusters"]:
            print(f"  #{c['rank']} {c['zone_label']:28s} | X={c['center_x']:6.1f}, Z={c['center_z']:5.1f}, Y={c['center_y']:4.1f} | {c['count']:3d} ölüm (%{c['share_pct']})")
        print("-" * 62)
        print("[Erken Oyun & Random Forest Tahmini (Machairidis 2021)]")
        print(f"  İlk Düşürülme Ortalaması  : {eg['avg_first_downed_sec']} saniye")
        print(f"  İlk 60sn Düşürülme Varsa  : Hunter Kazanma Oranı %{eg['early_downed_hunter_wr']} ({eg['early_downed_match_count']} maç)")
        print(f"  İlk 60sn Düşürülme Yoksa  : Hunter Kazanma Oranı %{eg['late_or_no_downed_hunter_wr']} ({eg['late_or_no_downed_match_count']} maç)")
        print(f"  Random Forest 5-Fold Acc  : %{eg['rf_cv_accuracy']}")
        print("  En Etkili Özellikler      :", list(eg["feature_importances"].items())[:4])
        print("=" * 62 + "\n")
