import json
import os
import re
from nlp_utils import preprocess_text

# Raw phrase definitions with intent
RAW_DATA = [
    # 1. GREETING
    ("merhaba", "greeting"),
    ("merhaba asistan", "greeting"),
    ("selam", "greeting"),
    ("selamlar", "greeting"),
    ("selam asistan", "greeting"),
    ("selam canım", "greeting"),
    ("hey", "greeting"),
    ("hey selam", "greeting"),
    ("nasılsın", "greeting"),
    ("naber", "greeting"),
    ("iyi günler", "greeting"),
    ("kolay gelsin", "greeting"),
    ("günaydın", "greeting"),
    ("iyi akşamlar", "greeting"),
    ("yardımcı olur musun", "greeting"),
    ("bana yardım et", "greeting"),
    ("burada mısın", "greeting"),
    ("hazır mısın", "greeting"),
    ("asistan bakar mısın", "greeting"),
    ("selam kral", "greeting"),
    ("hey dostum", "greeting"),
    ("yardım edebilir misin", "greeting"),
    ("merhaba dostum", "greeting"),
    ("oradasın değil mi", "greeting"),
    ("selamlar kolay gelsin", "greeting"),
    ("naber nasılsın", "greeting"),
    ("günaydın asistan", "greeting"),
    ("yardım lazım", "greeting"),
    ("bir şey sorabilir miyim", "greeting"),
    ("bakabilir misin", "greeting"),
    ("asistan merhaba", "greeting"),
    ("selam bir bakar mısın", "greeting"),
    ("asistan", "greeting"),
    ("bot burada mısın", "greeting"),
    ("merhaba iyi çalışmalar", "greeting"),
    ("selam sana", "greeting"),
    ("hoş geldin asistan", "greeting"),

    # 2. FAREWELL
    ("görüşürüz", "farewell"),
    ("hoşça kal", "farewell"),
    ("bay bay", "farewell"),
    ("hadi görüşürüz", "farewell"),
    ("çıkış", "farewell"),
    ("çıkış yap", "farewell"),
    ("programı kapat", "farewell"),
    ("kapat", "farewell"),
    ("sağol teşekkürler", "farewell"),
    ("teşekkür ederim iyi çalışmalar", "farewell"),
    ("sağol görüşmek üzere", "farewell"),
    ("eyvallah", "farewell"),
    ("sağ olasın", "farewell"),
    ("şimdilik bu kadar", "farewell"),
    ("kapatıyorum", "farewell"),
    ("tamamdır teşekkürler", "farewell"),
    ("eline sağlık", "farewell"),
    ("iyi günler görüşürüz", "farewell"),
    ("sonra konuşuruz", "farewell"),
    ("şimdilik kapat", "farewell"),
    ("güle güle", "farewell"),
    ("çok teşekkürler", "farewell"),
    ("baybay", "farewell"),
    ("kendine iyi bak", "farewell"),
    ("çıkabilirsin", "farewell"),
    ("görüşürüz canım", "farewell"),
    ("kapat asistan", "farewell"),
    ("teşekkürler asistan", "farewell"),
    ("sağol asistan", "farewell"),
    ("şimdilik eyvallah", "farewell"),
    ("tamam teşekkür ederim", "farewell"),

    # 3. QUERY_WINRATE
    # Genel
    ("en çok hangi rol kazanmış", "query_winrate"),
    ("en çok kim kazanıyor", "query_winrate"),
    ("kim daha çok kazanmış", "query_winrate"),
    ("kim önde", "query_winrate"),
    ("hangi taraf daha üstün", "query_winrate"),
    ("kazanma oranlarını göster", "query_winrate"),
    ("galibiyet oranları ne durumda", "query_winrate"),
    ("son maçlarda kim galip geldi", "query_winrate"),
    ("kazanma istatistiklerini getir", "query_winrate"),
    ("rollerin kazanma oranları", "query_winrate"),
    ("win rate verilerini göster", "query_winrate"),
    ("genel galibiyet durumları nedir", "query_winrate"),
    ("kim kazanıyor genelde", "query_winrate"),
    ("tarafların kazanma yüzdeleri", "query_winrate"),
    ("skor tablosu nasıl kim önde", "query_winrate"),
    ("oyunları kim alıyor", "query_winrate"),
    ("en çok zafer kimde", "query_winrate"),
    ("kim galip geliyor", "query_winrate"),
    ("skor durumu nedir", "query_winrate"),
    ("zafer yüzdeleri nasıl", "query_winrate"),
    ("genel kazanma durumu", "query_winrate"),
    ("kim eziyor kim eziliyor", "query_winrate"),
    ("maç sonuçları ne durumda", "query_winrate"),
    ("galibiyet dağılımı nasıl", "query_winrate"),
    ("kazanan taraf genelde kim", "query_winrate"),
    ("maçları kim alıyor genelde", "query_winrate"),
    ("istatistiklerde kim önde", "query_winrate"),
    ("oyunun hakimi kim", "query_winrate"),
    ("maçlar kime gidiyor", "query_winrate"),
    ("galibiyet yüzdeleri nedir", "query_winrate"),
    ("hangi taraf daha çok kazanmış", "query_winrate"),
    ("kim kazanıyor", "query_winrate"),
    ("winrate oranları", "query_winrate"),
    ("galibiyetler kime gidiyor", "query_winrate"),
    
    # Hunter / Avcı
    ("hunter kazanma oranı nasıl", "query_winrate"),
    ("hunter kazanma oranı nedir", "query_winrate"),
    ("hunter galibiyet oranı kaç", "query_winrate"),
    ("hunter kaç maç kazanmış", "query_winrate"),
    ("hunter kaç maç aldı", "query_winrate"),
    ("hunter kazanma yüzdesi ne", "query_winrate"),
    ("hunter ne kadar kazanıyor", "query_winrate"),
    ("hunter tarafı kaç maç aldı", "query_winrate"),
    ("hunter kazanma durumu nedir", "query_winrate"),
    ("avcı kazanma oranı kaç", "query_winrate"),
    ("avcı ne kadar kazanıyor", "query_winrate"),
    ("avcının galibiyet yüzdesi ne", "query_winrate"),
    ("avcı kaç kere galip geldi", "query_winrate"),
    ("avcının kazanma şansı yüzde kaç", "query_winrate"),
    ("avcı kaç maç aldı", "query_winrate"),
    ("avcılar kazanabiliyor mu", "query_winrate"),
    ("avcı tarafının kazanma oranı", "query_winrate"),
    ("avcı çok mu kazanıyor", "query_winrate"),
    ("avcı kazanma oranı nedir", "query_winrate"),
    ("canavar kaç maç kazandı", "query_winrate"),
    ("canavar kazanma oranı kaç", "query_winrate"),
    ("katil tarafı kaç maç aldı", "query_winrate"),
    ("avcı kazanıyor mu", "query_winrate"),
    ("avcının zafer sayısı kaç", "query_winrate"),
    ("hunter galibiyet sayısı", "query_winrate"),
    ("avcılar kaç maç götürdü", "query_winrate"),
    ("hunterlar ne kadar kazanmış", "query_winrate"),
    ("avcı kaç oyun kazandı", "query_winrate"),
    ("hunter kazanma yüzdesi kaç", "query_winrate"),
    ("avcıların galibiyet durumu", "query_winrate"),

    # Runner / Kaçan
    ("runner kazanma oranı nedir", "query_winrate"),
    ("runnerların kazanma oranı nasıl", "query_winrate"),
    ("runner kaç maç kazanmış", "query_winrate"),
    ("runnerlar kaç maç aldı", "query_winrate"),
    ("runner kazanma yüzdesi kaç", "query_winrate"),
    ("runner ne kadar kazanıyor", "query_winrate"),
    ("runner kazanabiliyor mu", "query_winrate"),
    ("kaçanların galibiyet yüzdesi kaç", "query_winrate"),
    ("kaçanlar kazanabiliyor mu", "query_winrate"),
    ("kaçanlar kaç maç kazandı", "query_winrate"),
    ("survivor kazanma oranı nedir", "query_winrate"),
    ("kaçan taraf hiç kazanabilmiş mi", "query_winrate"),
    ("kaçanlar hiç kazanabiliyor mu ya", "query_winrate"),
    ("kaçanların yüzü gülüyor mu", "query_winrate"),
    ("kaçanlar kaç maç aldı", "query_winrate"),
    ("kaçan taraf kazanıyor mu", "query_winrate"),
    ("runnerların kazanma şansı ne", "query_winrate"),
    ("runner tarafı galip geliyor mu", "query_winrate"),
    ("survivorlar kazanabiliyor mu", "query_winrate"),
    ("kaçanlar hiç galip gelmiş mi", "query_winrate"),
    ("runner kazanma oranı kaç", "query_winrate"),
    ("kaçanlar çok mu kaybediyor", "query_winrate"),
    ("runnerlar hiç maç aldı mı", "query_winrate"),
    ("kaçanların kazanma yüzdesi ne kadar", "query_winrate"),
    ("survivor galibiyet oranı", "query_winrate"),
    ("kaçanlar ne kadar maç kazanmış", "query_winrate"),
    
    # Karşılaştırma
    ("avcı mı çok kazanıyor runner mı", "query_winrate"),
    ("runner mı önde hunter mı", "query_winrate"),
    ("kaçanlar mı üstün avcı mı", "query_winrate"),
    ("avcı ile runner kazanma oranları", "query_winrate"),
    ("taraflar arasında kim kazanıyor", "query_winrate"),
    ("hunter mı daha çok kazanıyor kaçanlar mı", "query_winrate"),
    ("avcı mı önde kaçanlar mı", "query_winrate"),

    # 4. QUERY_DURATION
    ("maçlar ortalama kaç dakika sürüyor", "query_duration"),
    ("ortalama maç süresi nedir", "query_duration"),
    ("ortalama karşılaşma süresi kaç dakika", "query_duration"),
    ("oyunlar ne kadar sürüyor", "query_duration"),
    ("maç süresi ortalaması kaç", "query_duration"),
    ("oyunlar hızlı mı bitiyor", "query_duration"),
    ("bir maç ortalama kaç dakika", "query_duration"),
    ("maç süreleri dengeli mi", "query_duration"),
    ("karşılaşmalar çok mu uzun", "query_duration"),
    ("oyun süresi ortalaması nedir", "query_duration"),
    ("millet kaç dakikada pes ediyor", "query_duration"),
    ("oyunlar çabuk mu bitiyor", "query_duration"),
    ("maçlar çok mu kısa", "query_duration"),
    ("ortalama süre kaç", "query_duration"),
    ("ne kadar sürüyor genelde bir oyun", "query_duration"),
    ("kaç dakikada bitiyor bu oyunlar", "query_duration"),
    ("süre ortalaması nasıl", "query_duration"),
    ("ortalama oynanış süresi nedir", "query_duration"),
    ("millet oyunda kaç dakika dayanıyor", "query_duration"),
    ("maçlar uzun mu sürüyor", "query_duration"),
    ("bir tur kaç dakika", "query_duration"),
    ("oyun süresi ne kadar", "query_duration"),
    ("karşılaşmalar kaç dakika sürüyor", "query_duration"),
    ("maç süresi bilgisi ver", "query_duration"),
    ("oyunlar kaç dk sürüyor", "query_duration"),
    ("kaç dakika sürüyor oyunlar", "query_duration"),
    ("oyun süresi nasıl", "query_duration"),
    ("süreler ne alemde", "query_duration"),
    ("oyunlar çok mu çabuk bitiyor", "query_duration"),
    ("maçların bitiş süresi kaç dakika", "query_duration"),
    ("oyuncular ne kadar süre hayatta kalıyor", "query_duration"),
    ("bir oyun ortalama kaç dk", "query_duration"),
    ("ortalama oyun zamanı kaç dakika", "query_duration"),
    ("kaç dakika sürüyor bir karşılaşma", "query_duration"),
    ("oyun süresi ortalamaları", "query_duration"),
    ("karşılaşma süresi nedir", "query_duration"),

    # 5. QUERY_DOWNED
    ("toplam kaç kişi yere düştü", "query_downed"),
    ("kaç runner düşürüldü", "query_downed"),
    ("kaç kaçan yere serildi", "query_downed"),
    ("toplam downed sayısı kaç", "query_downed"),
    ("downed sayısı ne kadar", "query_downed"),
    ("avcı kaç kişiyi avladı", "query_downed"),
    ("kaçanlar kaç kere yere serildi", "query_downed"),
    ("downed istatistiklerini söyle", "query_downed"),
    ("hunter kaç oyuncu düşürmüş", "query_downed"),
    ("düşürülme sayıları ne kadar", "query_downed"),
    ("avlanan oyuncu sayısı nedir", "query_downed"),
    ("maç başına düşürme sayısı", "query_downed"),
    ("kaç kere düşmüşler", "query_downed"),
    ("yere düşen sayısı kaç", "query_downed"),
    ("avcı milleti çok mu düşürüyor", "query_downed"),
    ("kaç defa downed oldu", "query_downed"),
    ("yere serilme sayısı kaç", "query_downed"),
    ("kaçanlar çok mu düşüyor", "query_downed"),
    ("avcı milleti biçmiş mi", "query_downed"),
    ("kaç runner yere serildi", "query_downed"),
    ("toplam düşürme sayısı nedir", "query_downed"),
    ("avcı kaç kişiyi indirdi", "query_downed"),
    ("yere düşen kaçan sayısı kaç", "query_downed"),
    ("runnerlar çok mu düşüyor", "query_downed"),
    ("avcı herkesi düşürmüş mü", "query_downed"),
    ("kaç kere nakavt oldular", "query_downed"),
    ("kaç kişi öldü", "query_downed"),
    ("avlanan sayısı kaç", "query_downed"),
    ("down olan oyuncu sayısı", "query_downed"),
    ("yere düşmeler ne alemde", "query_downed"),
    ("kaç runner nakavt edildi", "query_downed"),
    ("avcının düşürdüğü oyuncu sayısı", "query_downed"),
    ("hunter milleti yere serdi mi", "query_downed"),
    ("avlanan kaçan sayısı", "query_downed"),
    ("kaç defa yere düşmüşler", "query_downed"),
    ("toplam nakavt sayısı kaç", "query_downed"),

    # 6. QUERY_RESCUE
    ("kaç kurtarma yapıldı", "query_rescue"),
    ("toplam kurtarma sayısı nedir", "query_rescue"),
    ("arkadaşlarını kurtarıyorlar mı", "query_rescue"),
    ("rescue sayısı kaç", "query_rescue"),
    ("runnerlar birbirini kurtarmış mı", "query_rescue"),
    ("kurtarma istatistikleri nasıl", "query_rescue"),
    ("kaç kere kurtarma yapılmış", "query_rescue"),
    ("yerden kaldırılan oyuncu sayısı", "query_rescue"),
    ("kaç kişi kurtarıldı", "query_rescue"),
    ("birbirlerini kurtarabiliyorlar mı", "query_rescue"),
    ("revive sayısı kaç", "query_rescue"),
    ("kaç kişi revivelanmış", "query_rescue"),
    ("arkadaşını kaldıran oldu mu", "query_rescue"),
    ("kurtarma oranları nasıl", "query_rescue"),
    ("takım yardımlaşması ne durumda", "query_rescue"),
    ("kaç kere yardım edildi", "query_rescue"),
    ("runnerlar birbirine yardım ediyor mu", "query_rescue"),
    ("toplam revive kaç tane", "query_rescue"),
    ("kaçanlar arkadaşlarını kurtardı mı", "query_rescue"),
    ("kurtarma operasyonları ne alemde", "query_rescue"),
    ("kaç defa revive atıldı", "query_rescue"),
    ("kaldırılan oyuncu sayısı kaç", "query_rescue"),
    ("yerden kalkan oldu mu", "query_rescue"),
    ("birbirini rezleyen var mı", "query_rescue"),
    ("yardımlaşma nasıl kurtarma yapılıyor mu", "query_rescue"),
    ("kaç kişi ayağa kaldırıldı", "query_rescue"),
    ("kurtarma sayısı kaç oldu", "query_rescue"),
    ("revive istatistiklerini ver", "query_rescue"),
    ("kaçanlar yardımlaşıyor mu", "query_rescue"),
    ("kurtarılan kaçan sayısı kaç", "query_rescue"),
    ("kaç defa kurtarma yapıldı", "query_rescue"),
    ("runnerlar birbirini kaldırıyor mu", "query_rescue"),
    ("yerden kaç kişi kalktı", "query_rescue"),

    # 7. BALANCE_ADVICE
    ("oyun dengeli mi", "balance_advice"),
    ("dengeleme tavsiyesi ver", "balance_advice"),
    ("dengeleme önerisi nedir", "balance_advice"),
    ("denge açısından ne önerirsin", "balance_advice"),
    ("oyunda dengesizlik var mı", "balance_advice"),
    ("durum vahim mi bi rapor dök", "balance_advice"),
    ("kimi zayıflatmalıyız kimi güçlendirmeliyiz", "balance_advice"),
    ("oyun dengesini nasıl iyileştirebilirim", "balance_advice"),
    ("karakterlerde düzenleme yapmalı mıyım", "balance_advice"),
    ("avcı çok mu güçlü", "balance_advice"),
    ("avcı çok mu güçlü nerf lazım mı", "balance_advice"),
    ("hunter çok mu güçlü nerflemeli miyiz", "balance_advice"),
    ("avcıyı nerflememiz lazım mı", "balance_advice"),
    ("avcının hasarını kısmak lazım mı sence", "balance_advice"),
    ("avcı aşırı güçlü ne yapmalıyım", "balance_advice"),
    ("runnerları güçlendirmeli miyiz", "balance_advice"),
    ("kaçanları bufflamamız lazım mı", "balance_advice"),
    ("kaçanlar çok mu güçsüz", "balance_advice"),
    ("bizim elemanlar çok mu eziliyor ne diyosun", "balance_advice"),
    ("kaçanların hiç şansı yok mu", "balance_advice"),
    ("runner tarafını nasıl güçlendiririz", "balance_advice"),
    ("oyun çok mu tek taraflı", "balance_advice"),
    ("dengeyi nasıl sağlarım", "balance_advice"),
    ("nerf veya buff tavsiyesi ver", "balance_advice"),
    ("avcıya nerf şart mı", "balance_advice"),
    ("kaçanlara buff gerekiyor mu", "balance_advice"),
    ("oyun adaletsiz mi", "balance_advice"),
    ("canavar tek atıyor ne yapalım", "balance_advice"),
    ("avcıyı zayıflatmak gerekir mi", "balance_advice"),
    ("runnerlara buff atmalı mıyız", "balance_advice"),
    ("avcının bekleme süresini artıralım mı", "balance_advice"),
    ("oyunda adalet var mı sence", "balance_advice"),
    ("avcı çok op nerf lazım", "balance_advice"),
    ("bu oyun dengeli mi sence", "balance_advice"),
    ("avcı çok üstün ne önerirsin", "balance_advice"),
    ("runner tarafı eziliyor nasıl düzeltiriz", "balance_advice"),
    ("oyun dengesi hakkında ne düşünüyorsun", "balance_advice"),
    ("karakter dengesi nasıl", "balance_advice"),
    ("dengesizlik var mı düzeltelim", "balance_advice"),
    ("denge raporu ver", "balance_advice"),
    ("tasarım tavsiyesi ver", "balance_advice"),
    ("kimi güçlendirelim kimi zayıflatalım", "balance_advice"),
    ("avcı çok vuruyor nerfleyelim mi", "balance_advice"),
    ("kaçanların hızını artıralım mı", "balance_advice"),
    ("meta dengeli mi", "balance_advice"),
    ("avcıyı biraz kısmak lazım mı", "balance_advice"),
    ("oyun dengesi iyi mi", "balance_advice"),
    ("dengesizlik hissediyorum sence nasıl", "balance_advice"),
    ("hunter çok güçlü ne yapalım", "balance_advice"),
    ("kaçanlar zayıf kalmış buff verelim mi", "balance_advice"),

    # 8. QUERY_MAP
    ("construction haritasında durum nasıl", "query_map"),
    ("construction harita istatistikleri", "query_map"),
    ("construction map verileri nedir", "query_map"),
    ("construction haritasında kim kazanmış", "query_map"),
    ("hangi haritalarda oynanmış", "query_map"),
    ("harita istatistiklerini getir", "query_map"),
    ("haritalarda kazanma oranları", "query_map"),
    ("harita bazlı denge durumu", "query_map"),
    ("construction nasıl bir harita", "query_map"),
    ("construction haritası nasıl", "query_map"),
    ("haritalar hakkında bilgi ver", "query_map"),
    ("hangi mapte oynandı", "query_map"),
    ("harita verilerini göster", "query_map"),
    ("construction haritası istatistikleri nedir", "query_map"),
    ("harita dağılımı nasıl", "query_map"),
    ("construction haritasında avcı mı kazanmış", "query_map"),
    ("harita istatistiği göster", "query_map"),
    ("hangi haritalar var verilerde", "query_map"),
    ("harita bazlı sonuçlar neler", "query_map"),
    ("haritaların durumu nasıl", "query_map")
]

ROLE_TOKENS = {"avcı", "hunter", "kaçan", "runner"}
MAP_TOKENS = {"construction"}

def assign_slots(tokens):
    slots = []
    for t in tokens:
        if t in ROLE_TOKENS:
            slots.append("B-ROLE")
        elif t in MAP_TOKENS:
            slots.append("B-MAP")
        else:
            slots.append("O")
    return slots

def build_and_save():
    intents = sorted(list(set(intent for _, intent in RAW_DATA)))
    slots = ["O", "B-ROLE", "I-ROLE", "B-MAP", "I-MAP"]
    
    examples = []
    seen = set()
    
    for text, intent in RAW_DATA:
        tokens = preprocess_text(text)
        if not tokens:
            continue
        token_str = " ".join(tokens)
        key = (token_str, intent)
        if key in seen:
            continue
        seen.add(key)
        
        assigned_slots = assign_slots(tokens)
        assert len(tokens) == len(assigned_slots), f"Mismatch in {text}"
        
        examples.append({
            "text": text,
            "intent": intent,
            "slots": assigned_slots
        })
        
    dataset = {
        "intents": [
            "query_winrate",
            "query_duration",
            "query_downed",
            "query_rescue",
            "balance_advice",
            "query_map",
            "greeting",
            "farewell"
        ],
        "slots": slots,
        "examples": examples
    }
    
    out_path = os.path.join(os.path.dirname(__file__), "dataset.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(dataset, f, ensure_ascii=False, indent=2)
        
    print(f"[Tamamlandı] {len(examples)} benzersiz doğal Türkçe örnek başarıyla 'dataset.json' dosyasına yazıldı!")
    print(f"[Niyet Dağılımı]")
    from collections import Counter
    counts = Counter(ex["intent"] for ex in examples)
    for it, c in counts.items():
        print(f"  • {it}: {c} örnek")

if __name__ == "__main__":
    build_and_save()
