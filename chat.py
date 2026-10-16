import os
import json
import torch
from model import SlotGatedJointModel
from cloud_data_loader import get_telemetry_stats
from nlp_utils import preprocess_text

class EchophobiaChatbot:
    def __init__(self, checkpoint_path=None):
        if checkpoint_path is None:
            checkpoint_path = os.path.join(os.path.dirname(__file__), "checkpoint.pt")
            
        print("[Yükleniyor] PyTorch Slot-Gated NLU modeli yükleniyor...")
        ckpt = torch.load(checkpoint_path, map_location=torch.device("cpu"))
        
        self.word2idx = ckpt["word2idx"]
        self.idx2intent = ckpt["idx2intent"]
        self.idx2slot = ckpt["idx2slot"]
        config = ckpt["config"]
        
        self.model = SlotGatedJointModel(
            vocab_size=config["vocab_size"],
            embedding_dim=config["embedding_dim"],
            hidden_dim=config["hidden_dim"],
            num_intents=config["num_intents"],
            num_slots=config["num_slots"],
            dropout_p=0.0
        )
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval()
        
        # Telemetri Motoru (Canlı Bulut Senkronizasyonu)
        print("[Telemetri] Google Drive bulut senkronizasyonu yapılıyor...")
        self.stats = get_telemetry_stats(auto_sync=True)
        
        # Diyalog Durumu ve Bağlam Hafızası (Dialogue State Tracking)
        self.context = {
            "last_role": None,
            "last_map": None
        }
        if self.stats:
            print(f"[Hazır] Echophobia AI Copilot aktif! (Canlı Veri: {self.stats['total_matches']} benzersiz maç / {self.stats['total_raw_files']} dosya)\n")
        else:
            print("[Hazır] Echophobia AI Copilot aktif!\n")
            
    def sync_live_data(self):
        """Kullanıcı sohbet esnasında '/guncelle' yazdığında Drive'ı anlık tarar."""
        print("[Senkronizasyon] Google Drive'daki yeni maçlar taranıyor...")
        self.stats = get_telemetry_stats(auto_sync=True)
        if self.stats:
            return (f"Bulut verisi güncellendi! Sistem şu an {self.stats['total_matches']} benzersiz karşılaşma "
                    f"({self.stats['total_raw_files']} ham dosya) üzerinden analiz yapıyor.")
        return "Güncelleme sırasında bir hata oluştu."

    def predict(self, text):
        words = preprocess_text(text)
        if not words:
            return "greeting", 1.0, {}
            
        # Alan (Domain) ve İletişim Anahtar Kelimeleri (Out-of-Domain filtrelemesi)
        DOMAIN_ANCHORS = {
            # Roller & Karakterler
            "avcı", "hunter", "kaçan", "runner", "survivor", "canavar", "katil", "karakter", "oyuncu", "taraf", "rol", "eleman", "çocuk",
            # Eylemler & Metrikler
            "kazan", "galip", "galibiyet", "win", "zafer", "skor", "oran", "yüzde", "maç", "oyun",
            "süre", "dakika", "dk", "zaman", "vakit", "çabuk", "hızlı", "kısa", "uzun", "dayan", "tur",
            "düşür", "down", "nakavt", "seril", "avla", "biç", "öldür", "ölüm",
            "kurtar", "revive", "kaldır", "yardım", "rez", "takım",
            "denge", "nerf", "buff", "güçlü", "güçsüz", "bozuk", "adalet", "tavsiye", "öneri", "meta", "rapor", "ezil", "tek", "düzelt",
            "construction", "harita", "map", "arena",
            # Selamlama & Kapanış
            "merhaba", "selam", "naber", "nasılsın", "günaydın", "akşamlar", "asistan", "bot", "hazır", "burada", "kolay", "bak",
            "görüşürüz", "eyvallah", "sağol", "sağolasın", "teşekkür", "bay", "hoşça", "kapat", "çıkış", "sağ"
        }
        
        has_anchor = any(w in DOMAIN_ANCHORS for w in words)
        if not has_anchor:
            return "unknown", 0.0, {}

        input_ids = [self.word2idx.get(w, self.word2idx.get("<UNK>", 1)) for w in words]
        input_tensor = torch.tensor([input_ids], dtype=torch.long)
        
        with torch.no_grad():
            intent_logits, slot_logits = self.model(input_tensor)
            probs = torch.softmax(intent_logits, dim=-1)
            intent_idx = torch.argmax(probs, dim=-1).item()
            confidence = probs[0, intent_idx].item()
            intent = self.idx2intent[intent_idx]
            
            slot_preds = slot_logits[0].argmax(dim=-1).tolist()
            detected_slots = {}
            for w, sl_id in zip(words, slot_preds):
                tag = self.idx2slot[sl_id]
                if tag != "O":
                    detected_slots[tag] = w
                    
        return intent, confidence, detected_slots

    def respond(self, user_query):
        # Özel komut kontrolü
        if user_query.strip().lower() in ["/guncelle", "/sync", "güncelle", "senkronize et"]:
            return self.sync_live_data()

        intent, conf, slots = self.predict(user_query)
        
        # Düşük Güven Eşiği (Fallback & Yönlendirme)
        if conf < 0.40:
            return (
                "Cümlenizi tam anlayamadım; aşağıdaki başlıklardan birini serbest ve doğal bir dille sorabilirsiniz:\n"
                "• Kazanma Oranları (Örn: 'avcılar ne alemde?', 'kaçanlar kazanabiliyor mu?')\n"
                "• Maç Süreleri (Örn: 'oyunlar kaç dakika sürüyor?', 'maçlar hızlı mı bitiyor?')\n"
                "• Düşürme ve Kurtarma (Örn: 'kaç kişi yere serildi?', 'arkadaşını kurtaran var mı?')\n"
                "• Dengeleme Tavsiyesi (Örn: 'avcıya nerf şart mı?', 'bizim elemanlar çok mu eziliyor?')"
            )

        # Bağlam Güncelleme ve Hafıza Takibi
        role = slots.get("B-ROLE")
        # Eğer kullanıcı "kim", "hangi taraf", "genel" gibi genel bir soru sormuşsa hafızadaki rolü sıfırla
        q_lower = user_query.lower()
        is_general_query = any(w in q_lower for w in ["kim", "hangi", "genel", "taraflar", "her iki", "skor", "dağılım"])
        
        if role:
            self.context["last_role"] = role
        elif not is_general_query and self.context["last_role"]:
            role = self.context["last_role"]
        else:
            role = None
            
        map_name = slots.get("B-MAP")
        if map_name:
            self.context["last_map"] = map_name
            
        if not self.stats:
            return "Telemetri verilerine şu an erişilemiyor. Lütfen internet bağlantınızı kontrol edin."

        st = self.stats
        
        # 1. Kazanma Oranı Sorgusu
        if intent == "query_winrate":
            # İki tarafı birden kıyaslıyorsa veya rol belirtilmediyse
            both_mentioned = ("avcı" in q_lower or "hunter" in q_lower) and ("runner" in q_lower or "kaçan" in q_lower)
            if both_mentioned or not role:
                return (f"İncelenen {st['total_matches']} benzersiz maçta genel galibiyet dağılımı:\n"
                        f"• Hunter: %{st['hunter_win_rate']} ({st['hunter_wins']} maç)\n"
                        f"• Runner: %{st['runner_win_rate']} ({st['runner_wins']} maç)")
            elif "runner" in role or "kaçan" in role:
                return (f"Son {st['total_matches']} benzersiz karşılaşmanın verilerine göre Runner kazanma oranı "
                        f"%{st['runner_win_rate']} ({st['runner_wins']} galibiyet).")
            elif "hunter" in role or "avcı" in role:
                return (f"Son {st['total_matches']} benzersiz karşılaşmanın verilerine göre Hunter kazanma oranı "
                        f"%{st['hunter_win_rate']} ({st['hunter_wins']} galibiyet).")

        # 2. Maç Süresi Sorgusu
        elif intent == "query_duration":
            return (f"Maçlar ortalama {st['avg_duration_min']} dakika sürüyor. "
                    f"Toplam {st['total_matches']} benzersiz maç üzerinden hesaplanmıştır.")

        # 3. Düşürülme (Downed) Sorgusu
        elif intent == "query_downed":
            avg_downed = st['downed_events'] / st['total_matches'] if st['total_matches'] > 0 else 0
            return (f"Karşılaşmalarda toplam {st['downed_events']} kez Runner düşürüldü. "
                    f"Maç başına ortalama {avg_downed:.1f} düşürme gerçekleşiyor.")

        # 4. Kurtarma (Rescue) Sorgusu
        elif intent == "query_rescue":
            avg_rescue = st['rescues'] / st['total_matches'] if st['total_matches'] > 0 else 0
            return (f"Takım arkadaşları toplam {st['rescues']} başarılı kurtarma operasyonu gerçekleştirdi. "
                    f"Maç başına ortalama {avg_rescue:.1f} kurtarma düşmektedir.")

        # 5. Dengeleme Tavsiyesi
        elif intent == "balance_advice":
            h_rate = st['hunter_win_rate']
            if h_rate > 60.0:
                return (f"[DIKKAT - DENGESIZLIK TESPIT EDILDI]\n"
                        f"Hunter kazanma orani %{h_rate} ile ideal denge bandinin (%50-%55) oldukca uzerinde.\n"
                        f"Onerilen Oyun Tasarimi Duzeltmeleri:\n"
                        f"1. Hunter Pounce saldirisinin bekleme suresini (Cooldown) 1.5 - 2.0 saniye artirin.\n"
                        f"2. Runner stamina tukenme hizini %10 azaltin veya yenilenme hizini artirin.\n"
                        f"3. Sunak minigame tamamlanma suresini 1 saniye kisaltmayi degerlendirin.")
            elif h_rate < 40.0:
                return (f"Hunter kazanma orani %{h_rate} ile cok zayif kalmis. Hunter hareket hizini artirip Runner kacis avantajlarini torpulemeniz onerilir.")
            else:
                return f"Oyun genel olarak dengeli gorunuyor. Hunter kazanma orani: %{h_rate}."

        # 6. Harita Sorgusu
        elif intent == "query_map":
            maps = st.get("maps_data", {})
            msg = "Harita bazlı maç dağılımı:\n"
            for m_name, m_info in maps.items():
                msg += f"• {m_name}: Toplam {m_info['total']} maç (Hunter: {m_info['hunter_wins']}, Runner: {m_info['runner_wins']})\n"
            return msg.strip()

        # 7. Selamlama
        elif intent == "greeting":
            return "Merhaba! Ben Echophobia Oyun Dengeleme Asistanınızım. Maç istatistikleri, kazanma oranları veya dengeleme önerileri hakkında sorularınızı yanıtlayabilirim."

        # 8. Kapanış
        elif intent == "farewell":
            return "İyi çalışmalar! Oyun tasarımında başarılar dilerim."

        return "Bu sorunun niyetini tam çıkaramadım. Kazanma oranları, maç süreleri veya denge tavsiyesi sorabilirsiniz."

def run_cli():
    print("="*60)
    print("     ECHOPHOBIA AI BALANCE COPILOT - CANLI SOHBET")
    print("="*60)
    bot = EchophobiaChatbot()
    print("İpucu: Canlı verileri yeniden çekmek için '/guncelle', çıkmak için 'çıkış' yazabilirsiniz.\n")
    
    while True:
        try:
            query = input("\nGeliştirici: ").strip()
            if not query:
                continue
            if query.lower() in ["çıkış", "exit", "quit", "q"]:
                print("Asistan: Oturum sonlandırıldı. İyi çalışmalar!")
                break
                
            response = bot.respond(query)
            print(f"Asistan: {response}")
        except (KeyboardInterrupt, EOFError):
            print("\nAsistan: Oturum sonlandırıldı.")
            break

if __name__ == "__main__":
    run_cli()
