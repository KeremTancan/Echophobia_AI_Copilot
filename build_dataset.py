"""
Echophobia AI Copilot — Genişletilmiş NLU Veri Seti Üreticisi (v2)
------------------------------------------------------------------
14 Niyet (Intent) ve 6 Anlamsal Varlık Kategorisi (13 BIO Slot Etiketi):
  - ROLE      : avcı, hunter, canavar, katil, kaçan, runner, survivor, kurban
  - MAP       : construction, şantiye
  - ABILITY   : pounce, atılma, sonic scream, çığlık, ses dalgası, ekolokasyon, heartbeat, kalp atışı, stamina
  - ITEM      : decoy, sahte ses, batarya, sis bombası, flaş bombası, tuzak, kalkan, taş
  - OBJECTIVE : sunak, altar, ritüel, minigame, vinç kapısı, crane gate, asansör, çıkış kapısı
  - METRIC    : kazanma oranı, galibiyet oranı, winrate, maç süresi, düşürülme, downed, kurtarma,
                revive, ısı haritası, ölüm bölgesi, hotspot, denge

Ayrıca eğitimde HİÇ GÖRÜLMEYEN doğal/günlük Türkçe cümlelerden oluşan
bağımsız bir 'unseen_test.json' (Genelleme Stres Testi) oluşturur.
"""

import json
import os
from collections import Counter
from nlp_utils import clean_words, normalize_token


INTENTS = [
    "query_winrate",
    "query_duration",
    "query_downed",
    "query_rescue",
    "balance_advice",
    "query_map",
    "query_hotspots",
    "query_items_objectives",
    "game_mechanics_chat",
    "design_ideas_chat",
    "game_dev_chitchat",
    "player_behavior_chat",
    "greeting",
    "farewell",
]

SLOTS = [
    "O",
    "B-ROLE", "I-ROLE",
    "B-MAP", "I-MAP",
    "B-ABILITY", "I-ABILITY",
    "B-ITEM", "I-ITEM",
    "B-OBJECTIVE", "I-OBJECTIVE",
    "B-METRIC", "I-METRIC",
]

# Çok kelimeli (Multi-word) BIO varlık desenleri (normalize edilmiş kök dizileri)
MULTI_WORD_PATTERNS = [
    # ABILITY
    (("sonic", "scream"), "ABILITY"),
    (("ses", "dalgası"), "ABILITY"),
    (("ses", "dalgaları"), "ABILITY"),
    (("kalp", "atışı"), "ABILITY"),
    # ITEM
    (("sahte", "ses"), "ITEM"),
    (("sis", "bombası"), "ITEM"),
    (("flaş", "bombası"), "ITEM"),
    # OBJECTIVE
    (("vinç", "kapısı"), "OBJECTIVE"),
    (("crane", "gate"), "OBJECTIVE"),
    (("çıkış", "kapısı"), "OBJECTIVE"),
    (("ritüel", "sunak"), "OBJECTIVE"),
    # METRIC
    (("kazanma", "oranı"), "METRIC"),
    (("kazanma", "oranları"), "METRIC"),
    (("kazanma", "oranlarını"), "METRIC"),
    (("kazanma", "yüzdesi"), "METRIC"),
    (("kazanma", "yüzdeleri"), "METRIC"),
    (("galibiyet", "oranı"), "METRIC"),
    (("galibiyet", "oranları"), "METRIC"),
    (("galibiyet", "yüzdesi"), "METRIC"),
    (("win", "rate"), "METRIC"),
    (("maç", "süre"), "METRIC"),
    (("oyun", "süre"), "METRIC"),
    (("ısı", "harita"), "METRIC"),
    (("ölüm", "bölgesi"), "METRIC"),
    (("ölüm", "bölgeleri"), "METRIC"),
    (("ölüm", "noktaları"), "METRIC"),
]

# Tek kelimeli varlık sözlükleri (normalize edilmiş kök -> kategori)
SINGLE_WORD_ENTITIES = {
    # ROLE
    "avcı": "ROLE", "hunter": "ROLE", "canavar": "ROLE", "katil": "ROLE", "yaratık": "ROLE",
    "kaçan": "ROLE", "runner": "ROLE", "survivor": "ROLE", "kurban": "ROLE",
    # MAP
    "construction": "MAP", "şantiye": "MAP",
    # ABILITY
    "pounce": "ABILITY", "atılma": "ABILITY", "çığlık": "ABILITY", "ekolokasyon": "ABILITY",
    "heartbeat": "ABILITY", "stamina": "ABILITY",
    # ITEM
    "decoy": "ITEM", "batarya": "ITEM", "tuzak": "ITEM", "kalkan": "ITEM",
    # OBJECTIVE
    "sunak": "OBJECTIVE", "altar": "OBJECTIVE", "ritüel": "OBJECTIVE", "minigame": "OBJECTIVE",
    "asansör": "OBJECTIVE",
    # METRIC
    "winrate": "METRIC", "downed": "METRIC", "düşürülme": "METRIC", "nakavt": "METRIC",
    "kurtarma": "METRIC", "revive": "METRIC", "hotspot": "METRIC", "denge": "METRIC",
    "süre": "METRIC", "vault": "METRIC",
}


def assign_bio_slots(words):
    """
    Ham kelime listesi üzerinde çok kelimeli ve tek kelimeli BIO slot etiketleri üretir.
    Örn: ['avcının', 'sonic', 'scream', 'yeteneği'] -> ['B-ROLE', 'B-ABILITY', 'I-ABILITY', 'O']
    """
    stems = [normalize_token(w) for w in words]
    n = len(words)
    tags = ["O"] * n
    i = 0
    while i < n:
        matched = False
        # Önce 2 kelimelik desenleri kontrol et
        if i + 1 < n:
            pair = (stems[i], stems[i + 1])
            pair_raw = (words[i], words[i + 1])
            for pat, ent_type in MULTI_WORD_PATTERNS:
                if pair == pat or pair_raw == pat or (stems[i] == pat[0] and words[i + 1].startswith(pat[1][:4])):
                    tags[i] = f"B-{ent_type}"
                    tags[i + 1] = f"I-{ent_type}"
                    i += 2
                    matched = True
                    break
        if matched:
            continue

        # Tek kelimeli varlık kontrolü
        st = stems[i]
        if st in SINGLE_WORD_ENTITIES:
            tags[i] = f"B-{SINGLE_WORD_ENTITIES[st]}"
        elif words[i] in ("taş", "taşı"):
            tags[i] = "B-ITEM"
        i += 1
    return tags


RAW_DATA = [
    # ==========================================================
    # 1. GREETING (Selamlama)
    # ==========================================================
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
    ("bot burada mısın", "greeting"),
    ("merhaba iyi çalışmalar", "greeting"),
    ("hoş geldin asistan", "greeting"),

    # ==========================================================
    # 2. FAREWELL (Vedalaşma)
    # ==========================================================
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
    ("kapat asistan", "farewell"),
    ("teşekkürler asistan", "farewell"),
    ("sağol asistan", "farewell"),
    ("şimdilik eyvallah", "farewell"),
    ("tamam teşekkür ederim", "farewell"),

    # ==========================================================
    # 3. QUERY_WINRATE (Kazanma Oranları)
    # ==========================================================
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
    ("maç sonuçları ne durumda", "query_winrate"),
    ("galibiyet dağılımı nasıl", "query_winrate"),
    ("kazanan taraf genelde kim", "query_winrate"),
    ("maçları kim alıyor genelde", "query_winrate"),
    ("istatistiklerde kim önde", "query_winrate"),
    ("oyunun hakimi kim", "query_winrate"),
    ("maçlar kime gidiyor", "query_winrate"),
    ("galibiyet yüzdeleri nedir", "query_winrate"),
    ("winrate oranları nedir", "query_winrate"),
    ("hunter kazanma oranı nasıl", "query_winrate"),
    ("hunter kazanma oranı nedir", "query_winrate"),
    ("hunter galibiyet oranı kaç", "query_winrate"),
    ("hunter kaç maç kazanmış", "query_winrate"),
    ("hunter kaç maç aldı", "query_winrate"),
    ("hunter kazanma yüzdesi ne", "query_winrate"),
    ("hunter ne kadar kazanıyor", "query_winrate"),
    ("hunter tarafı kaç maç aldı", "query_winrate"),
    ("avcı kazanma oranı kaç", "query_winrate"),
    ("avcı ne kadar kazanıyor", "query_winrate"),
    ("avcının galibiyet yüzdesi ne", "query_winrate"),
    ("avcı kaç kere galip geldi", "query_winrate"),
    ("avcının kazanma şansı yüzde kaç", "query_winrate"),
    ("avcı kaç maç aldı", "query_winrate"),
    ("avcılar kazanabiliyor mu", "query_winrate"),
    ("avcı tarafının kazanma oranı", "query_winrate"),
    ("avcı kazanma oranı nedir", "query_winrate"),
    ("canavar kaç maç kazandı", "query_winrate"),
    ("canavar kazanma oranı kaç", "query_winrate"),
    ("katil tarafı kaç maç aldı", "query_winrate"),
    ("avcının zafer sayısı kaç", "query_winrate"),
    ("hunter galibiyet sayısı", "query_winrate"),
    ("avcılar kaç maç götürdü", "query_winrate"),
    ("hunterlar ne kadar kazanmış", "query_winrate"),
    ("avcı kaç oyun kazandı", "query_winrate"),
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
    ("kaçanlar kaç maç aldı", "query_winrate"),
    ("kaçan taraf kazanıyor mu", "query_winrate"),
    ("runnerların kazanma şansı ne", "query_winrate"),
    ("survivorlar kazanabiliyor mu", "query_winrate"),
    ("kaçanlar hiç galip gelmiş mi", "query_winrate"),
    ("runner kazanma oranı kaç", "query_winrate"),
    ("kaçanlar çok mu kaybediyor", "query_winrate"),
    ("runnerlar hiç maç aldı mı", "query_winrate"),
    ("survivor galibiyet oranı", "query_winrate"),
    ("avcı mı çok kazanıyor runner mı", "query_winrate"),
    ("runner mı önde hunter mı", "query_winrate"),
    ("kaçanlar mı üstün avcı mı", "query_winrate"),
    ("avcı ile runner kazanma oranları", "query_winrate"),
    ("hunter mı daha çok kazanıyor kaçanlar mı", "query_winrate"),

    # ==========================================================
    # 4. QUERY_DURATION (Maç Süresi)
    # ==========================================================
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
    ("karşılaşma süresi nedir", "query_duration"),

    # ==========================================================
    # 5. QUERY_DOWNED (Düşürülme / Downed İstatistikleri)
    # ==========================================================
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
    ("kaç runner nakavt edildi", "query_downed"),
    ("avcının düşürdüğü oyuncu sayısı", "query_downed"),
    ("hunter milleti yere serdi mi", "query_downed"),
    ("toplam nakavt sayısı kaç", "query_downed"),

    # ==========================================================
    # 6. QUERY_RESCUE (Kurtarma / Revive İstatistikleri)
    # ==========================================================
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
    ("runnerlar birbirini kaldırıyor mu", "query_rescue"),

    # ==========================================================
    # 7. BALANCE_ADVICE (Dengeleme Tavsiyesi)
    # ==========================================================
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
    ("avcının pounce bekleme süresini artıralım mı", "balance_advice"),
    ("sonic scream çok mu güçlü nerf lazım mı", "balance_advice"),
    ("runner stamina dengesi nasıl", "balance_advice"),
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
    ("meta dengeli mi", "balance_advice"),
    ("avcıyı biraz kısmak lazım mı", "balance_advice"),
    ("hunter çok güçlü ne yapalım", "balance_advice"),
    ("kaçanlar zayıf kalmış buff verelim mi", "balance_advice"),
    ("pounce saldırısını zayıflatmalı mıyız", "balance_advice"),

    # ==========================================================
    # 8. QUERY_MAP (Harita İstatistikleri)
    # ==========================================================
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
    ("haritaların durumu nasıl", "query_map"),
    ("şantiye haritasında kaç maç oynandı", "query_map"),
    ("şantiye haritası dengeli mi", "query_map"),
    ("construction haritasında runner kazanma oranı", "query_map"),
    ("haritalara göre galibiyet dağılımı", "query_map"),
    ("construction maç sayısı kaç", "query_map"),
    ("map bazlı istatistikleri dök", "query_map"),

    # ==========================================================
    # 9. QUERY_HOTSPOTS (Ölüm Bölgeleri & Isı Haritası — YENİ)
    # ==========================================================
    ("kaçanlar haritada en çok nerede ölüyor", "query_hotspots"),
    ("en tehlikeli ölüm bölgeleri neresi", "query_hotspots"),
    ("ısı haritası verilerini göster", "query_hotspots"),
    ("downed hotspot koordinatları neler", "query_hotspots"),
    ("avcı oyuncuları en çok hangi bölgede yakalıyor", "query_hotspots"),
    ("construction haritasında ölüm bölgeleri nereler", "query_hotspots"),
    ("runnerlar en sık nerede yere düşüyor", "query_hotspots"),
    ("haritanın en riskli noktaları neresi", "query_hotspots"),
    ("hotspot analizi yapar mısın", "query_hotspots"),
    ("ölüm noktaları nerede kümelenmiş", "query_hotspots"),
    ("düşürülme koordinatları hangi alanda yoğun", "query_hotspots"),
    ("haritada darboğaz veya ölüm bölgesi var mı", "query_hotspots"),
    ("ısı haritasında dikkat çeken bir bölge var mı", "query_hotspots"),
    ("avcı en çok hangi konumda avlanıyor", "query_hotspots"),
    ("kaçanların en çok yakalandığı yerler neresi", "query_hotspots"),
    ("şantiye haritasında ölüm bölgeleri neler", "query_hotspots"),
    ("kurtarmalar haritanın neresinde yoğunlaşıyor", "query_hotspots"),
    ("hangi koordinatlarda daha çok downed olmuş", "query_hotspots"),
    ("harita ısı haritası özeti ver", "query_hotspots"),
    ("ölüm bölgesi istatistiklerini getir", "query_hotspots"),
    ("runner ölüm noktaları nerede toplanıyor", "query_hotspots"),
    ("avcının en çok kill aldığı bölgeler", "query_hotspots"),
    ("haritada tehlikeli noktalar neresi", "query_hotspots"),
    ("mekansal hotspot dağılımı nasıl", "query_hotspots"),
    ("oyuncular en çok nerede yakalanıyor", "query_hotspots"),
    ("en çok düşürülme hangi bölgede yaşanmış", "query_hotspots"),

    # ==========================================================
    # 10. QUERY_ITEMS_OBJECTIVES (Eşya & Görev Telemetrisi — YENİ)
    # ==========================================================
    ("decoy ne kadar kullanılıyor", "query_items_objectives"),
    ("oyuncular kaç kere decoy fırlatmış", "query_items_objectives"),
    ("sahte ses tuzağı kullanım istatistiği nedir", "query_items_objectives"),
    ("toplam kaç batarya toplanmış", "query_items_objectives"),
    ("kaçanlar bataryaları sunaklara taşıyabiliyor mu", "query_items_objectives"),
    ("batarya toplama istatistiklerini getir", "query_items_objectives"),
    ("kaç kere vault yani engelden atlama yapılmış", "query_items_objectives"),
    ("vault kullanım sayısı kaç", "query_items_objectives"),
    ("decoy eşyası maçlarda işe yarıyor mu", "query_items_objectives"),
    ("sunak etkileşim sayıları nasıl", "query_items_objectives"),
    ("vinç kapısı kaç maçta açılmış", "query_items_objectives"),
    ("crane gate açılma istatistikleri nedir", "query_items_objectives"),
    ("çıkış kapısı kaç kez açıldı", "query_items_objectives"),
    ("eşya kullanım istatistiklerini göster", "query_items_objectives"),
    ("runnerlar decoy atıyor mu", "query_items_objectives"),
    ("kaç tane batarya alınmış maçlarda", "query_items_objectives"),
    ("decoy fırlatma sayısı nedir", "query_items_objectives"),
    ("görev ve eşya verilerini özetle", "query_items_objectives"),
    ("asansör ve çıkış kapısı istatistikleri", "query_items_objectives"),
    ("oyuncular eşyaları ne sıklıkla topluyor", "query_items_objectives"),
    ("sahte ses kullanım oranı kaç", "query_items_objectives"),
    ("sunak ve batarya verileri ne durumda", "query_items_objectives"),
    ("kaç defa item pickup yapılmış", "query_items_objectives"),
    ("decoy ve batarya istatistikleri", "query_items_objectives"),
    ("runnerlar engellerden çok mu atlıyor vault sayısı kaç", "query_items_objectives"),
    ("ritüel sunak istatistikleri nasıl", "query_items_objectives"),

    # ==========================================================
    # 11. GAME_MECHANICS_CHAT (Oyun Mekanikleri & Oynanış Sohbeti)
    # ==========================================================
    ("sunak mekaniği sence nasıl çalışıyor", "game_mechanics_chat"),
    ("sunaklar sence kolay mı zor mu", "game_mechanics_chat"),
    ("avcının pounce yeteneği sence nasıl", "game_mechanics_chat"),
    ("pounce mekaniğini beğendin mi", "game_mechanics_chat"),
    ("oyunun ses mekaniğini nasıl buluyorsun", "game_mechanics_chat"),
    ("ekolokasyon mekaniği sence nasıl", "game_mechanics_chat"),
    ("oyunda ses çıkarmak çok mu riskli", "game_mechanics_chat"),
    ("oyunun temel dinamikleri nasıl sence", "game_mechanics_chat"),
    ("minigameler hakkında ne düşünüyorsun", "game_mechanics_chat"),
    ("avcının yetenekleri sence eğlenceli mi", "game_mechanics_chat"),
    ("kaçanların mekanikleri nasıl olmuş", "game_mechanics_chat"),
    ("mekanikler genel olarak oturmuş mu", "game_mechanics_chat"),
    ("ses dalgası sistemi sence iyi çalışıyor mu", "game_mechanics_chat"),
    ("avcı sesleri iyi takip edebiliyor mu", "game_mechanics_chat"),
    ("sunakları tamamlamak çok mu zor", "game_mechanics_chat"),
    ("oyunun oynanış mekaniği nasıl sence", "game_mechanics_chat"),
    ("pounce ile avlamak sence çok mu kolay", "game_mechanics_chat"),
    ("sunak minigamesi eğlenceli mi sence", "game_mechanics_chat"),
    ("ses mekaniği korku hissini artırmış mı", "game_mechanics_chat"),
    ("sonic scream yeteneği sence nasıl olmuş", "game_mechanics_chat"),
    ("kalp atışı mekaniği gerilimi artırıyor mu", "game_mechanics_chat"),
    ("heartbeat sistemi oyuna yakışmış mı", "game_mechanics_chat"),
    ("vinç kapısı açılma mekaniği nasıl sence", "game_mechanics_chat"),
    ("decoy mekaniği sence avcıyı kandırabiliyor mu", "game_mechanics_chat"),
    ("stamina sistemi kaçanları çok mu kısıtlıyor", "game_mechanics_chat"),
    ("mikrofon sesiyle avcının yer bulması nasıl fikir", "game_mechanics_chat"),

    # ==========================================================
    # 12. DESIGN_IDEAS_CHAT (Tasarım Fikirleri & Beyin Fırtınası)
    # ==========================================================
    ("kaçanlara sis bombası versek nasıl olur", "design_ideas_chat"),
    ("avcının hızını düşürsem nasıl olur", "design_ideas_chat"),
    ("kaçanlara taş atma mekaniği eklesek mi", "design_ideas_chat"),
    ("haritaya yeni bir kaçış yolu eklemeyi düşünüyorum", "design_ideas_chat"),
    ("kaçanların canını artırsak sence nasıl olur", "design_ideas_chat"),
    ("avcıya yeni bir yetenek eklesek ne önerirsin", "design_ideas_chat"),
    ("sunak sayısını azaltsak mı sence", "design_ideas_chat"),
    ("kaçanlara geçici bir kalkan versek nasıl olur", "design_ideas_chat"),
    ("haritayı biraz daha aydınlatsam mı sence", "design_ideas_chat"),
    ("kaçanların koşu hızını artırmayı düşünüyorum", "design_ideas_chat"),
    ("avcıya tuzak kurma mekaniği eklesek mi", "design_ideas_chat"),
    ("oyuna yeni bir eşya eklemek istiyorum ne dersin", "design_ideas_chat"),
    ("kaçanlara flaş bombası koysak nasıl olur", "design_ideas_chat"),
    ("avcının görüşünü biraz kısıtlasak mı", "design_ideas_chat"),
    ("oyuna gizlenme dolapları eklesek nasıl olur", "design_ideas_chat"),
    ("haritaya kestirme tüneller koysak mı sence", "design_ideas_chat"),
    ("yeni bir yetenek fikri var aklımda ne dersin", "design_ideas_chat"),
    ("kaçanlara iz kaybetme eşyası verelim mi", "design_ideas_chat"),
    ("kaçanlar maça bir decoy ile başlasa nasıl olur", "design_ideas_chat"),
    ("batarya sayısını azaltıp süreyi kısaltsak mı", "design_ideas_chat"),
    ("sonic scream bekleme süresini uzatsam nasıl olur", "design_ideas_chat"),
    ("pounce ıskalayınca avcı sersemlese nasıl olur", "design_ideas_chat"),
    ("vinç kapısı yanına ikinci bir çıkış kapısı eklesek mi", "design_ideas_chat"),
    ("asansör kaçışını daha hızlı yapsak ne dersin", "design_ideas_chat"),

    # ==========================================================
    # 13. GAME_DEV_CHITCHAT (Geliştirici Sohbeti & Proje)
    # ==========================================================
    ("sence bu oyun tutar mı", "game_dev_chitchat"),
    ("oyun sence korkutucu mu", "game_dev_chitchat"),
    ("oyun çok mu zor oldu ya", "game_dev_chitchat"),
    ("sence en zevkli rol hangisi", "game_dev_chitchat"),
    ("oyunu yaparken çok uğraştım sence nasıl", "game_dev_chitchat"),
    ("oyuncular sence eğleniyor mudur", "game_dev_chitchat"),
    ("bu projeyi hocaya nasıl sunacağız", "game_dev_chitchat"),
    ("proje sence nasıl gidiyor", "game_dev_chitchat"),
    ("oyunun atmosferi sence nasıl olmuş", "game_dev_chitchat"),
    ("sence oyun potansiyel taşıyor mu", "game_dev_chitchat"),
    ("bu asimetrik korku oyunu sence sarar mı", "game_dev_chitchat"),
    ("oyunu steamde yayınlasak ilgi görür mü", "game_dev_chitchat"),
    ("oyunu geliştirirken çok yoruldum ne diyosun", "game_dev_chitchat"),
    ("sence ortaya güzel bir iş çıktı mı", "game_dev_chitchat"),
    ("oyun hakkında ne düşünüyorsun genel olarak", "game_dev_chitchat"),
    ("projenin gidişatı sence nasıl", "game_dev_chitchat"),
    ("bu oyun sence başarılı olur mu", "game_dev_chitchat"),
    ("sence doğru yolda mıyız", "game_dev_chitchat"),
    ("sunumda hocaya neleri öne çıkaralım", "game_dev_chitchat"),
    ("bağımsız geliştirici olarak güzel iş çıkardık mı", "game_dev_chitchat"),
    ("echophobia genel olarak nasıl bir oyun oldu", "game_dev_chitchat"),
    ("sence oyuncular oyunu beğenir mi", "game_dev_chitchat"),

    # ==========================================================
    # 14. PLAYER_BEHAVIOR_CHAT (Oyuncu Tavırları & Psikolojisi)
    # ==========================================================
    ("bence kaçanlar çok panik yapıyor", "player_behavior_chat"),
    ("avcı oynayanlar çok acımasız", "player_behavior_chat"),
    ("oyuncular birbirine hiç yardım etmiyor sence neden", "player_behavior_chat"),
    ("kaçanlar sunakları bırakıp kaçıyor", "player_behavior_chat"),
    ("bence insanlar avcı oynamayı daha çok seviyor", "player_behavior_chat"),
    ("kaçan tarafında oynamak çok stresli", "player_behavior_chat"),
    ("oyuncular oyunu çözebilmiş mi sence", "player_behavior_chat"),
    ("kaçanlar neden bu kadar çabuk ölüyor", "player_behavior_chat"),
    ("avcıyı durdurmanın bir yolu yok mu", "player_behavior_chat"),
    ("oyuncular taktik yapabiliyor mu sence", "player_behavior_chat"),
    ("millet oyunu anlamış mı sence", "player_behavior_chat"),
    ("kaçanlar neden hemen yere seriliyor", "player_behavior_chat"),
    ("avcıdan kaçmak imkansız gibi oynuyorlar", "player_behavior_chat"),
    ("kalp atışı duyunca oyuncular panikleyip hata yapıyor", "player_behavior_chat"),
    ("kaçanlar decoy atmak yerine düz koşuyor neden", "player_behavior_chat"),
    ("avcılar genelde sunak başlarında mı bekliyor", "player_behavior_chat"),
    ("oyuncular mikrofondan bağırınca hemen yakalanıyor", "player_behavior_chat"),
    ("takım oyunu neden zayıf kalıyor sence", "player_behavior_chat"),
    ("runner oynayanlar çabuk pes ediyor gibi", "player_behavior_chat"),
    ("insanlar korkudan saklanmak yerine koşuyor", "player_behavior_chat"),
]

# Eğitimde HİÇ GÖRÜLMEYEN doğal/günlük/farklı çekimli genelleme stres testi (Unseen Stress Test)
UNSEEN_STRESS_TEST = [
    ("selamlar hocam kolay gelsin", "greeting"),
    ("hadi kaçtım ben görüşmek üzere", "farewell"),
    ("bizim avcılar son oyunlarda yüzde kaç galip gelmiş", "query_winrate"),
    ("kaçan tayfa hiç yüz güldürebilmiş mi kazanma oranı ne", "query_winrate"),
    ("bir el ortalama kaç dakika sürüyor oyunda", "query_duration"),
    ("oyuncular genelde ne kadar hayatta kalabiliyor", "query_duration"),
    ("hunter toplamda kaç tane kaçanı yere indirmiş", "query_downed"),
    ("maçlarda kaç kere nakavt yaşanmış", "query_downed"),
    ("yerdeki arkadaşını ayağa kaldıran kaç kişi olmuş", "query_rescue"),
    ("takım arkadaşları birbirini reviveliyor mu", "query_rescue"),
    ("canavar çok aşırı op olmuş sence nasıl dengeleriz", "balance_advice"),
    ("avcının pounce yeteneğine nerf atmak şart mı", "balance_advice"),
    ("construction haritasındaki genel tablo nasıl", "query_map"),
    ("şantiye haritasında hangi taraf baskın", "query_map"),
    ("kaçanlar en çok hangi ölüm bölgesinde yakalanıyor", "query_hotspots"),
    ("haritanın ısı haritasında yoğunlaşılan noktalar neresi", "query_hotspots"),
    ("oyuncular maç içinde decoy ve batarya kullanıyor mu", "query_items_objectives"),
    ("vinç kapısı şimdiye kadar kaç kere açılabilmiş", "query_items_objectives"),
    ("avcının sonic scream ve ekolokasyon mekaniği sence oturmuş mu", "game_mechanics_chat"),
    ("ritüel sunak minigamesi oyuncuları fazla mı zorluyor", "game_mechanics_chat"),
    ("kaçanlara sis bombası ya da ek kalkan eklesek nasıl olur", "design_ideas_chat"),
    ("haritaya ekstra bir asansör veya çıkış kapısı koysak mı", "design_ideas_chat"),
    ("sence echophobia steamde yayınlansa tutar mı", "game_dev_chitchat"),
    ("bence kaçanlar kalp atışı sesini duyunca aşırı panikliyor", "player_behavior_chat"),
]


def build_entries(raw_pairs):
    examples = []
    seen = set()
    for text, intent in raw_pairs:
        words = clean_words(text)
        if not words:
            continue
        key = (" ".join(words), intent)
        if key in seen:
            continue
        seen.add(key)

        slots = assign_bio_slots(words)
        stems = [normalize_token(w) for w in words]
        assert len(words) == len(slots) == len(stems), f"Hizalama hatası: {text}"

        examples.append({
            "text": text,
            "words": words,
            "stems": stems,
            "intent": intent,
            "slots": slots,
        })
    return examples


def build_and_save():
    base_dir = os.path.dirname(__file__)
    examples = build_entries(RAW_DATA)
    unseen = build_entries(UNSEEN_STRESS_TEST)

    dataset = {
        "version": "2.0",
        "intents": INTENTS,
        "slots": SLOTS,
        "examples": examples,
    }

    out_path = os.path.join(base_dir, "dataset.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(dataset, f, ensure_ascii=False, indent=2)

    unseen_path = os.path.join(base_dir, "unseen_test.json")
    with open(unseen_path, "w", encoding="utf-8") as f:
        json.dump({"intents": INTENTS, "slots": SLOTS, "examples": unseen}, f, ensure_ascii=False, indent=2)

    print(f"[Tamamlandı] {len(examples)} eğitim/CV örneği -> dataset.json")
    print(f"[Tamamlandı] {len(unseen)} görülmemiş stres testi örneği -> unseen_test.json")

    intent_counts = Counter(ex["intent"] for ex in examples)
    print("\n[Niyet Dağılımı (14 Niyet)]")
    for it in INTENTS:
        print(f"  - {it:24s}: {intent_counts[it]} örnek")

    slot_counts = Counter(s for ex in examples for s in ex["slots"] if s != "O")
    print("\n[Varlık / BIO Slot Dağılımı (6 Kategori)]")
    for sl, cnt in sorted(slot_counts.items()):
        print(f"  - {sl:14s}: {cnt} etiket")


if __name__ == "__main__":
    build_and_save()
