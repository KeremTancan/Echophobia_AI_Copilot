import os
import json
import torch
from model import JointIntentAndSlotModel
from cloud_data_loader import get_telemetry_stats

class EchophobiaChatbot:
    def __init__(self, checkpoint_path=None):
        if checkpoint_path is None:
            checkpoint_path = os.path.join(os.path.dirname(__file__), "checkpoint.pt")
            
        print("[Yükleniyor] PyTorch modeli ve ağırlıkları yükleniyor...")
        ckpt = torch.load(checkpoint_path, map_location=torch.device("cpu"))
        
        self.word2idx = ckpt["word2idx"]
        self.idx2intent = ckpt["idx2intent"]
        self.idx2slot = ckpt["idx2slot"]
        config = ckpt["config"]
        
        self.model = JointIntentAndSlotModel(
            vocab_size=config["vocab_size"],
            embedding_dim=config["embedding_dim"],
            hidden_dim=config["hidden_dim"],
            num_intents=config["num_intents"],
            num_slots=config["num_slots"],
            dropout_p=0.0
        )
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval()
        
        # Telemetri Motoru
        print("[Telemetri] Canlı oyun istatistikleri hazırlanıyor...")
        self.stats = get_telemetry_stats()
        
        # Diyalog Durumu ve Bağlam Hafızası (Dialogue State Tracking)
        self.context = {
            "last_role": None,
            "last_map": None
        }
        print("[Hazır] Echophobia AI Balance Copilot aktif!\n")
        
    def predict(self, text):
        words = text.strip().lower().split()
        if not words:
            return "greeting", 1.0, {}
            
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
        intent, conf, slots = self.predict(user_query)
        
        # Bağlam Güncelleme ve Hafıza Takibi
        role = slots.get("B-ROLE")
        if role:
            self.context["last_role"] = role
        elif self.context["last_role"]:
            role = self.context["last_role"]
            
        map_name = slots.get("B-MAP")
        if map_name:
            self.context["last_map"] = map_name
            
        if not self.stats:
            return "Telemetri verilerine şu an erişilemiyor. Lütfen internet bağlantınızı kontrol edin."

        st = self.stats
        
        # 1. Kazanma Oranı Sorgusu
        if intent == "query_winrate":
            if role and ("runner" in role or "kaçan" in role):
                return (f"Son {st['total_matches']} benzersiz karşılaşmanın verilerine göre Runner kazanma oranı "
                        f"%{st['runner_win_rate']} ({st['runner_wins']} galibiyet).")
            elif role and ("hunter" in role or "avcı" in role):
                return (f"Son {st['total_matches']} benzersiz karşılaşmanın verilerine göre Hunter kazanma oranı "
                        f"%{st['hunter_win_rate']} ({st['hunter_wins']} galibiyet).")
            else:
                return (f"İncelenen {st['total_matches']} benzersiz maçta genel galibiyet dağılımı:\n"
                        f"• Hunter: %{st['hunter_win_rate']} ({st['hunter_wins']} maç)\n"
                        f"• Runner: %{st['runner_win_rate']} ({st['runner_wins']} maç)")

        # 2. Maç Süresi Sorgusu
        elif intent == "query_duration":
            return (f"Maçlar ortalama {st['avg_duration_min']} dakika sürüyor. "
                    f"Toplam {st['total_matches']} maç üzerinden hesaplanmıştır.")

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
    print("İpucu: 'çıkış' yazarak oturumu sonlandırabilirsiniz.\n")
    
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
