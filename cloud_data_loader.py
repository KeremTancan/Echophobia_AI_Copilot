import os
import json
import re
from datetime import datetime
import requests

CLOUD_WEBHOOK_URL = "https://script.google.com/macros/s/AKfycbzCu4S1_VfJIl_gG_BTHFHCZUWioUZZj6Y-8yhZnEW1kcLAAtwMm9W6oWRyfAgl0aoo/exec"
CACHE_FILE = os.path.join(os.path.dirname(__file__), "cloud_cache.json")

def check_and_sync_cloud():
    """
    Google Drive'ı canlı sorgular. Eğer Drive'da yeni maçlar varsa 
    yerel önbelleği otomatik olarak günceller ve kaç yeni dosya geldiğini döner.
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
        response = requests.get(CLOUD_WEBHOOK_URL, timeout=60)
        response.raise_for_status()
        match = re.search(r'\{.*\}', response.text, re.DOTALL)
        if match:
            new_data = json.loads(match.group(0), strict=False)
            live_count = len(new_data.get("data", []))
            
            # Yeni veri geldi mi veya önbellek yok mu?
            if live_count != cached_count or not os.path.exists(CACHE_FILE):
                with open(CACHE_FILE, "w", encoding="utf-8") as f:
                    json.dump(new_data, f, ensure_ascii=False, indent=2)
                diff = live_count - cached_count
                if diff > 0:
                    print(f"[Canlı Güncelleme] Drive'dan {diff} YENİ maç oturumu tespit edildi ve sisteme eklendi! (Toplam: {live_count})")
                else:
                    print(f"[Canlı Güncelleme] Önbellek senkronize edildi. (Toplam: {live_count} dosya)")
                return new_data, diff
            else:
                print(f"[Güncel] Yeni dosya yok. Sistem en son Drive verisiyle çalışıyor. ({live_count} dosya)")
                return new_data, 0
    except Exception as e:
        print(f"[Uyarı] Drive'a anlık erişilemedi, mevcut önbellek kullanılacak: {e}")
        if os.path.exists(CACHE_FILE):
            with open(CACHE_FILE, "r", encoding="utf-8") as f:
                return json.load(f), 0
    return None, 0

def cluster_unique_matches(sessions):
    """
    Aynı karşılaşmada oynayan oyuncuların ayrı dosyalarını 
    tarih damgası ve maç süresine göre tek bir benzersiz maç altında birleştirir.
    """
    parsed = []
    for s in sessions:
        fn = s.get('fileName', '')
        dur = round(float(s.get('totalDuration', 0)), 1)
        res = s.get('matchResult', '')
        map_name = s.get('mapName', 'Construction')
        m = re.search(r'session_(\d{8}_\d{6})', fn)
        dt = datetime.strptime(m.group(1), '%Y%m%d_%H%M%S') if m else datetime.min
        parsed.append({
            'dt': dt,
            'dur': dur,
            'res': res,
            'map': map_name,
            'events': s.get('events', []),
            'file': fn,
            'role': s.get('role', '')
        })

    parsed.sort(key=lambda x: x['dt'])

    matches = []
    for item in parsed:
        found = False
        for m in matches:
            time_diff = abs((item['dt'] - m['dt']).total_seconds())
            dur_diff = abs(item['dur'] - m['dur'])
            if time_diff < 90 and dur_diff < 8:
                m['players'].append(item['role'])
                # Aynı maçta birden fazla oyuncunun kaydettiği ortak olayları (Downed, Rescue) tekilleştir
                for new_ev in item['events']:
                    ev_name = new_ev.get('eventName')
                    ev_t = new_ev.get('t', 0)
                    is_dup = any(
                        ex.get('eventName') == ev_name and abs(ex.get('t', 0) - ev_t) < 1.5
                        for ex in m['events']
                    )
                    if not is_dup:
                        m['events'].append(new_ev)
                found = True
                break
        if not found:
            matches.append({
                'dt': item['dt'],
                'dur': item['dur'],
                'res': item['res'],
                'map': item['map'],
                'players': [item['role']],
                'events': list(item['events'])
            })
    return matches

def get_telemetry_stats(auto_sync=True):
    """
    Chatbot motoru için canlı telemetri istatistiklerini hesaplar.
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
    total_duration = 0
    downed_events = 0
    rescues = 0
    maps_data = {}
    
    for m in unique_matches:
        dur = m['dur']
        total_duration += dur
        res = str(m.get('res', '')).lower()
        m_name = m.get('map', 'Construction')
        if m_name not in maps_data:
            maps_data[m_name] = {'total': 0, 'hunter_wins': 0, 'runner_wins': 0}
            
        maps_data[m_name]['total'] += 1
        
        if "hunter" in res:
            hunter_wins += 1
            maps_data[m_name]['hunter_wins'] += 1
        elif "runner" in res:
            runner_wins += 1
            maps_data[m_name]['runner_wins'] += 1
            
        for ev in m.get('events', []):
            ev_name = ev.get('eventName', '')
            if ev_name == 'PlayerDownedLocation':
                downed_events += 1
            elif ev_name == 'RescueClusterFormed':
                rescues += 1

    avg_duration_min = (total_duration / total_matches) / 60 if total_matches > 0 else 0
    hunter_win_rate = (hunter_wins / total_matches) * 100 if total_matches > 0 else 0
    runner_win_rate = (runner_wins / total_matches) * 100 if total_matches > 0 else 0

    return {
        'total_raw_files': len(sessions),
        'total_matches': total_matches,
        'hunter_wins': hunter_wins,
        'runner_wins': runner_wins,
        'hunter_win_rate': round(hunter_win_rate, 1),
        'runner_win_rate': round(runner_win_rate, 1),
        'avg_duration_min': round(avg_duration_min, 2),
        'downed_events': downed_events,
        'rescues': rescues,
        'maps_data': maps_data
    }

if __name__ == "__main__":
    stats = get_telemetry_stats(auto_sync=True)
    if stats:
        print("\n" + "="*50)
        print("      ECHOPHOBIA CANLI TELEMETRİ ANALİZİ        ")
        print("="*50)
        print(f"Toplam Ham Dosya Sayısı     : {stats['total_raw_files']}")
        print(f"Tekilleştirilmiş Maç Sayısı : {stats['total_matches']}")
        print(f"Ortalama Maç Süresi         : {stats['avg_duration_min']} Dakika")
        print(f"Hunter Kazanma Oranı        : %{stats['hunter_win_rate']} ({stats['hunter_wins']} maç)")
        print(f"Runner Kazanma Oranı        : %{stats['runner_win_rate']} ({stats['runner_wins']} maç)")
        print(f"Toplam Düşürülme (Downed)   : {stats['downed_events']}")
        print(f"Toplam Kurtarma (Rescue)    : {stats['rescues']}")
        print("="*50 + "\n")