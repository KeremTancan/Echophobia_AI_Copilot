import os
from chat import EchophobiaChatbot

def run_tests():
    bot = EchophobiaChatbot()
    
    test_queries = [
        # Günlük / Doğal Selamlaşma & Vedalaşma
        "selam naber",
        "eyvallah görüşürüz",
        
        # Günlük / Devrik Kazanma Oranı Soruları
        "kim kazanıyor genelde",
        "bizim kaçanlar hiç kazanabilmiş mi ya",
        "avcı tarafı kaç maç aldı",
        "avcı mı çok kazanıyor runner mı",
        "galibiyet dağılımı nasıl",
        
        # Günlük / Doğal Süre Soruları
        "oyunlar ne kadar sürüyor",
        "millet oyunda kaç dakika dayanıyor",
        "kaç dakikada bitiyor bu oyunlar",
        "ortalama maç süresi kaç dk",
        
        # Günlük / Argo Düşürme & Kurtarma Soruları
        "avcı milleti biçmiş mi çok mu düşürmüş",
        "kaç kişi nakavt oldu",
        "arkadaşını yerden kaldıran oldu mu hiç",
        "birbirlerini kurtarabiliyorlar mı",
        
        # Oyun Tasarımı & Dengeleme Soruları
        "bizim çocuklar çok mu eziliyor ne diyosun",
        "canavar tek atıyor nerf şart mı",
        "kaçanları güçlendirmeli miyiz sence",
        "oyun çok mu tek taraflı",
        "durum vahim mi bi rapor dök",
        
        # Harita Soruları
        "construction haritasında durum nasıl",
        
        # Alakasız / Belirsiz Cümle (Fallback testi)
        "akşama ne yemek yiyelim sence"
    ]
    
    print("\n" + "="*70)
    print("      ECHOPHOBIA AI COPILOT - DOĞAL DİL ANLAMA DEĞERLENDİRMESİ")
    print("="*70)
    
    for q in test_queries:
        intent, conf, slots = bot.predict(q)
        response = bot.respond(q)
        # Sadece ilk 2 satırını özet olarak gösterelim
        first_line = response.strip().split("\n")[0]
        print(f"\n[Soru] : '{q}'")
        print(f"[Niyet]: {intent} (Güven: %{conf*100:.1f}) | Slotlar: {slots}")
        print(f"[Yanıt]: {first_line}")

if __name__ == "__main__":
    run_tests()
