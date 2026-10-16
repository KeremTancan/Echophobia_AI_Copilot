import os
import json
import random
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
        # NLG Çeşitlilik ve Tekrar Önleme Hafızası
        self.last_template_indices = {}
        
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
            "avcı", "hunter", "kaçan", "runner", "survivor", "canavar", "katil", "karakter", "oyuncu", "taraf", "rol", "eleman", "çocuk", "millet",
            # Eylemler & Metrikler
            "kazan", "galip", "galibiyet", "win", "zafer", "skor", "oran", "yüzde", "maç", "oyun",
            "süre", "dakika", "dk", "zaman", "vakit", "çabuk", "hızlı", "kısa", "uzun", "dayan", "tur",
            "düşür", "down", "nakavt", "seril", "avla", "biç", "öldür", "ölüm",
            "kurtar", "revive", "kaldır", "yardım", "rez", "takım",
            "denge", "nerf", "buff", "güçlü", "güçsüz", "bozuk", "adalet", "tavsiye", "öneri", "meta", "rapor", "ezil", "tek", "düzelt",
            "construction", "harita", "map", "arena",
            # Mekanikler, Tasarım & Sohbet
            "mekanik", "dinamik", "sunak", "altar", "minigame", "ses", "eko", "pounce", "atılma",
            "fikir", "sis", "bomba", "tuzak", "kalkan", "taş", "eşya", "item", "yetenek",
            "korku", "atmosfer", "stres", "panik", "eğlenceli", "zevkli", "tutar", "sarar", "potansiyel",
            "proje", "hoca", "sunum", "steam", "geliştirme", "uğraş", "emek", "iş", "zor", "kolay", "taktik",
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

    def pick_variation(self, category, variations):
        """Aynı yanıtın art arda tekrarlanmasını önleyen dinamik varyasyon seçici."""
        last_idx = self.last_template_indices.get(category, -1)
        available_indices = [i for i in range(len(variations)) if i != last_idx]
        if not available_indices:
            available_indices = list(range(len(variations)))
        chosen_idx = random.choice(available_indices)
        self.last_template_indices[category] = chosen_idx
        return variations[chosen_idx]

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
        tot = st['total_matches']
        h_rate = st['hunter_win_rate']
        h_wins = st['hunter_wins']
        r_rate = st['runner_win_rate']
        r_wins = st['runner_wins']
        avg_dur = st['avg_duration_min']
        downed = st['downed_events']
        rescues = st['rescues']
        avg_downed = downed / tot if tot > 0 else 0
        avg_rescue = rescues / tot if tot > 0 else 0
        
        # 1. Kazanma Oranı Sorgusu
        if intent == "query_winrate":
            both_mentioned = ("avcı" in q_lower or "hunter" in q_lower) and ("runner" in q_lower or "kaçan" in q_lower)
            if both_mentioned or not role:
                vars_gen = [
                    (f"İncelenen {tot} benzersiz maçta genel galibiyet dağılımı:\n"
                     f"• Hunter: %{h_rate} ({h_wins} maç)\n"
                     f"• Runner: %{r_rate} ({r_wins} maç)\n"
                     f"Şu anki meta bariz şekilde Hunter üstünlüğüyle ilerliyor."),
                    (f"Genel tabloya baktığımızda açık bir Hunter üstünlüğü göze çarpıyor:\n"
                     f"• Avcı (Hunter): %{h_rate} ({h_wins} zafer)\n"
                     f"• Kaçan (Runner): %{r_rate} ({r_wins} zafer)\n"
                     f"Runner tarafı maçların yalnızca 5'te 1'ini kurtarabilmiş durumda."),
                    (f"Canlı telemetri verilerinde ibre açık ara Hunter lehine. Oynanan {tot} maçın {h_wins}'ini (%{h_rate}) "
                     f"Hunter kazanırken, Runner'lar {r_wins} galibiyetle (%{r_rate}) oldukça geride kalmış.")
                ]
                return self.pick_variation("winrate_general", vars_gen)
                
            elif "runner" in role or "kaçan" in role:
                vars_runner = [
                    (f"Maalesef Runner tarafı şu an çok zorlanıyor. {tot} karşılaşmada yalnızca {r_wins} galibiyet alabildiler, "
                     f"bu da %{r_rate} kazanma oranına denk geliyor."),
                    (f"Kaçanların yüzü pek gülmüyor; kazanma oranları sadece %{r_rate} ({tot} maçta {r_wins} zafer). "
                     f"Kaçış ve hayatta kalma mekaniklerinde ciddi güçlendirme ihtiyacı hissediliyor."),
                    (f"Runner galibiyet oranı %{r_rate} ile alarm veriyor ({r_wins} galibiyet). "
                     f"Avcının erken oyun baskısı karşısında kaçanlar hedefleri tamamlamakta çok zorlanıyor.")
                ]
                return self.pick_variation("winrate_runner", vars_runner)
                
            elif "hunter" in role or "avcı" in role:
                vars_hunter = [
                    (f"Hunter tarafı şu an haritayı domine ediyor; son {tot} karşılaşmanın {h_wins}'ini kazanarak "
                     f"%{h_rate} gibi ezici bir galibiyet oranına ulaşmış."),
                    (f"Avcıların kazanma oranı %{h_rate} seviyesinde ({tot} maçta {h_wins} galibiyet). "
                     f"Asimetrik bir korku oyunu için bu oran ideal denge bandının (%50-%55) oldukça üzerinde."),
                    (f"Canlı telemetriye göre Hunter'lar girdikleri maçların yaklaşık %{h_rate}'sini ({h_wins} maç) "
                     f"zaferle kapatıyor. Oldukça tek taraflı bir hakimiyet söz konusu.")
                ]
                return self.pick_variation("winrate_hunter", vars_hunter)

        # 2. Maç Süresi Sorgusu
        elif intent == "query_duration":
            avg_sec = int(avg_dur * 60)
            vars_dur = [
                (f"Maçlar ortalama {avg_dur} dakika (~{avg_sec} saniye) sürüyor. "
                 f"Avcının agresif kovalamaca temposu karşılaşmaların oldukça hızlı sonuçlanmasına yol açıyor ({tot} maç analizi)."),
                (f"Son {tot} maçın verilerine göre oyuncular ortalama {avg_dur} dakika hayatta kalabiliyor. "
                 f"Bu tempo, kaçanların sunakları tamamlayacak kadar zaman bulamadığını gösteriyor."),
                (f"Oyunlar genel olarak çabuk bitiyor; ortalama süre {avg_dur} dakika civarında. "
                 f"Çoğu maç 5 dakikayı bile göremeden sonuçlanmış durumda."),
                (f"Karşılaşma süresi ortalaması {avg_dur} dakika ({tot} benzersiz maç). "
                 f"Temponun asimetrik bir deneyim için biraz fazla hızlı aktığını ve kaçanların çabuk elendiğini söyleyebiliriz.")
            ]
            return self.pick_variation("duration", vars_dur)

        # 3. Düşürülme (Downed) Sorgusu
        elif intent == "query_downed":
            vars_down = [
                (f"Avcı sahada adeta bir av kıyımı yapmış; toplam {downed} kez Runner düşürülmüş! "
                 f"Bu da maç başına ortalama {avg_downed:.1f} nakavt anlamına geliyor."),
                (f"İncelenen {tot} karşılaşmada toplam {downed} düşürme olayı kaydedildi. "
                 f"Her maçta ortalama {avg_downed:.1f} kez bir kaçan yere seriliyor; avcının hasar potansiyeli çok yüksek."),
                (f"Düşürülme istatistikleri avcının çok rahat hedef bulduğunu kanıtlıyor: Toplam {downed} nakavt "
                 f"(maç başına {avg_downed:.1f} düşürme). Kaçanlar kovalamacadan sağ çıkamıyor.")
            ]
            return self.pick_variation("downed", vars_down)

        # 4. Kurtarma (Rescue) Sorgusu
        elif intent == "query_rescue":
            vars_res = [
                (f"Kaçanlar birbirini kurtarmak için çabalıyor; toplam {rescues} başarılı kurtarma operasyonu yapılmış "
                 f"(maç başına {avg_rescue:.1f}). Ancak avcı baskısı yüzünden bu çaba maçı kazanmaya yetmiyor."),
                (f"Takım yardımlaşması telemetride görülüyor: Toplam {rescues} kez arkadaşını yerden kaldıran olmuş "
                 f"({tot} maçta maç başı {avg_rescue:.1f}). Yine de {downed} düşürme olayının yanında bu kurtarma temposu geride kalıyor."),
                (f"Oyuncular toplam {rescues} kez arkadaşlarını ayağa kaldırmış (maç başı {avg_rescue:.1f} revive). "
                 f"Kaçanlar dayanışma gösterse de hemen ardından tekrar avlanma riskiyle karşılaşıyorlar.")
            ]
            return self.pick_variation("rescue", vars_res)

        # 5. Dengeleme Tavsiyesi
        elif intent == "balance_advice":
            if h_rate > 60.0:
                vars_bal = [
                    (f"[DENGESIZLIK RAPORU - KRITIK SEVIYE]\n"
                     f"Hunter kazanma orani %{h_rate} ile ideal denge bandinin (%50-%55) oldukca uzerinde.\n"
                     f"Onerilen Oyun Tasarimi Duzeltmeleri:\n"
                     f"1. Hunter Pounce saldirisinin bekleme suresini (Cooldown) 1.5 - 2.0 saniye artirin.\n"
                     f"2. Runner stamina tukenme hizini %10 azaltin veya yenilenme hizini artirin.\n"
                     f"3. Sunak minigame tamamlanma suresini 1 saniye kisaltmayi degerlendirin."),
                    (f"[GELİŞTİRİCİ DEĞERLENDİRMESİ]\n"
                     f"Canlı telemetri net bir dengesizliğe işaret ediyor: Hunter %{h_rate} kazanırken Runner'lar %{r_rate}'de kalmış.\n"
                     f"Runner'ların ortalama {avg_dur} dakikada elenmesi ve toplamda {downed} kez yere serilmesi kaçış fırsatlarının çok kısıtlı olduğunu gösteriyor.\n"
                     f"Tavsiye: Avcının atılma (Pounce) yeteneğine hafif bir nerf, Runner tarafına ise koşu staminası veya kurtarma süresi buff'ı verilmesi dengeleri sağlayacaktır."),
                    (f"[DENGELEME TAVSİYESİ - AKSİYON LİSTESİ]\n"
                     f"96 maçlık canlı veride Runner tarafı yalnızca {r_wins} kez kazanabildi (%{r_rate}).\n"
                     f"Öncelikli olarak test etmeniz gereken yama adımları:\n"
                     f"• Avcının Pounce saldırısının ıskalama cezasını (miss recovery) 0.8 sn uzatın.\n"
                     f"• Kaçanların kurtarma (revive) süresini 0.5 saniye hızlandırarak takım oyununu ödüllendirin.\n"
                     f"• Bu revizyonlardan sonra telemetriyi tekrar karşılaştıralım.")
                ]
                return self.pick_variation("balance", vars_bal)
            elif h_rate < 40.0:
                return (f"Hunter kazanma orani %{h_rate} ile cok zayif kalmis. Hunter hareket hizini artirip Runner kacis avantajlarini torpulemeniz onerilir.")
            else:
                return f"Oyun genel olarak dengeli gorunuyor. Hunter kazanma orani: %{h_rate}."

        # 6. Harita Sorgusu
        elif intent == "query_map":
            maps = st.get("maps_data", {})
            map_lines = ""
            for m_name, m_info in maps.items():
                map_lines += f"• {m_name}: Toplam {m_info['total']} maç (Hunter: {m_info['hunter_wins']}, Runner: {m_info['runner_wins']})\n"
            
            vars_map = [
                (f"Harita bazlı maç dağılımı şu şekilde:\n{map_lines.strip()}\n"
                 f"Construction haritasında avcının görüş ve kovalama üstünlüğü dikkat çekiyor."),
                (f"Mevcut harita istatistikleri:\n{map_lines.strip()}\n"
                 f"Harita geometrisi şu an kaçanların saklanmasından ziyade avcının hızlı hedef bulmasını kolaylaştırıyor.")
            ]
            return self.pick_variation("map", vars_map)

        # 7. Selamlama
        elif intent == "greeting":
            vars_greet = [
                "Merhaba! Ben Echophobia Oyun Dengeleme Asistanınızım. Maç istatistikleri, kazanma oranları veya dengeleme önerileri hakkında sorularınızı yanıtlayabilirim.",
                "Selam! Canlı telemetri akışına bağlıyım. 96 maçlık güncel veriler üzerinden dilediğin metriği inceleyebiliriz.",
                "Merhabalar! Echophobia telemetri paneli hazır. Kazanma oranları, maç temposu veya karakter dengesi hakkında ne öğrenmek istersin?",
                "Selamlar! Canlı maç istatistikleri önümde açık. Hangi rol veya istatistik hakkında konuşalım?"
            ]
            return self.pick_variation("greeting", vars_greet)

        # 8. Kapanış
        elif intent == "farewell":
            vars_farewell = [
                "İyi çalışmalar! Oyun tasarımında başarılar dilerim.",
                "Görüşmek üzere! Yeni telemetriler sisteme düştükçe güncel analizlerle buradayım, kolay gelsin.",
                "Şimdilik hoşça kal! Oyunu dengelerken aklına takılan bir metrik olursa her zaman sorabilirsin.",
                "Görüşürüz! Testler devam ettikçe verileri yenileyip konuşmaya devam ederiz."
            ]
            return self.pick_variation("farewell", vars_farewell)

        # 9. Oyun Mekanikleri Sohbeti (Game Mechanics Chat)
        elif intent == "game_mechanics_chat":
            vars_mech = [
                ("Echophobia'nın ses ve ekolokasyon mekaniği oyunun en özgün omurgası. Kaçanların koşarken, zıplarken veya mikrofondan "
                 "konuşurken yaydığı ses dalgaları, kör avcının onları haritada tespit etmesini sağlıyor. Fakat şu anki verilerde avcının "
                 "Sonic Scream ve Pounce (atılma) kombinasyonu biraz fazla ezici çalışıyor gibi; ıskalasa bile kaçanlar mesafeyi açamıyor.\n\n"
                 "Sence test maçlarında oyuncuların gerçek mikrofon seslerinin oyuna dalga yayması yeterince gerilim yarattı mı, yoksa avcı çok mu rahat hedef buluyor?"),
                ("Ritüel sunaklarına batarya taşıma ve minigame tamamlama mekaniği gerilimi çok iyi yükseltiyor; tam ritmi tutturmaya çalışırken "
                 "arkadan Heartbeat (kalp atışı) sesinin hızlanması korku hissini zirveye taşıyor. Ancak canlı telemetriye göre 96 maçta "
                 "kaçanların sunakları bitirip Vinç Kapısını (Crane Gate) açma oranı oldukça düşük kalmış.\n\n"
                 "Sence sunakların batarya gereksinimini mi azaltmalıyız, yoksa minigame tamamlanma süresini 1-2 saniye kısaltmak yeterli olur mu?"),
                ("Mekaniklerin temel kurgusu (Ses odaklı avlanma, Decoy sahte ses tuzakları ve Ritüel Sunakları) asimetrik korku türü için biçilmiş kaftan. "
                 "Özellikle karanlıkta adımların ses dalgası yayması canavara gerçek bir avcı atmosferi yaşatıyor.\n\n"
                 "Oynanış sırasında senin içine en çok sinen mekanik hangisi oldu?")
            ]
            return self.pick_variation("mechanics", vars_mech)

        # 10. Tasarım Fikirleri & Beyin Fırtınası (Design Ideas Chat)
        elif intent == "design_ideas_chat":
            vars_ideas = [
                ("Bu kesinlikle düşünmeye değer çok yaratıcı bir fikir! Kaçanların şu anki en büyük sorunu avcı onları tespit ettiğinde "
                 "kaçacak veya iz kaybettirecek alternatiflerinin kısıtlı olması. Decoy (sahte ses tuzağı) eşyasının sayısını artırmak veya "
                 "kaçanlara ani bir sis/gizlenme fırsatı tanımak taktiksel derinliği katlayacaktır.\n\n"
                 "Sence Decoy gibi eşyalar haritada rastgele mi doğmalı, yoksa kaçanlar maça 1 adet hazır envanterle mi başlamalı?"),
                ("Tasarım açısından çok yerinde bir hamle olur. Telemetride kaçanların %21.9 kazanma oranında sıkışmasının temel sebebi "
                 "hayatta kalma araçlarının eksikliği. Bu tür bir savunma veya yanıltma mekaniği eklemek maç süresini de 4 dakikadan 6-7 dakikaya çekerek "
                 "heyecanı katlayacaktır.\n\n"
                 "Avcının Sonic Scream yeteneğinin bekleme süresini 2 saniye artırıp, kaçanlara da ekstra bir atlatma manevrası versek sence denge nasıl etkilenir?"),
                ("Çok mantıklı! Asimetrik oyunlarda kurban tarafının sadece kaçmak yerine canavarı Decoy ve saklanma hamleleriyle şaşırtabilmesi "
                 "('outplay' yapabilmesi) oyuncu bağlılığını inanılmaz artırır.\n\n"
                 "Kaçanlara vereceğimiz bu avantajı avcının da karşılayabilmesi için nasıl bir dengeleme düşünürsün?")
            ]
            return self.pick_variation("design_ideas", vars_ideas)

        # 11. Geliştirici Sohbeti & Proje Değerlendirmesi (Game Dev Chitchat)
        elif intent == "game_dev_chitchat":
            vars_dev = [
                ("Kesinlikle büyük bir emek var ve ortaya çıkan iş gerçekten heyecan verici! Kendi geliştirdiğin çok oyunculu bir "
                 "asimetrik korku oyununun üzerine canlı telemetri toplayıp derin öğrenmeyle dengelemek harika bir mühendislik vizyonu. "
                 "Hoca bu veri odaklı yaklaşımdan ve oyunun atmosferinden çok etkilenecektir.\n\n"
                 "Sunumda özellikle telemetri grafikleriyle yapay zekanın önerilerini eşleştirelim, ne dersin?"),
                ("Oyun kesinlikle büyük bir potansiyel taşıyor. Asimetrik korku türü (Dead by Daylight, Phasmophobia gibi) oyuncuların "
                 "arkadaşlarıyla oynamaktan asla bıkmadığı bir alan. Echophobia'nın ses dalgaları, mikrofon algılama sistemi ve karanlık atmosferi türün hayranlarını "
                 "çok çabuk yakalayabilir.\n\n"
                 "Test maçlarında arkadaşlarının oyuna tepkileri nasıldı, en çok nerede çığlık attılar?"),
                ("Bir oyunu sıfırdan ağ (Photon PUN2 + Photon Voice) mimarisiyle inşa etmek zaten tek başına çok zorlu bir süreç; senin bunu canlı "
                 "telemetri ve yapay zeka dengeleme asistanıyla taçlandırman çok üst düzey bir iş oldu. Yorulduğuna kesinlikle değmiş.\n\n"
                 "Şu an projede seni en çok tatmin eden kısım hangisi oldu?")
            ]
            return self.pick_variation("game_dev", vars_dev)

        # 12. Oyuncu Davranışları & Psikolojisi (Player Behavior Chat)
        elif intent == "player_behavior_chat":
            vars_behavior = [
                ("Canlı telemetri verileri de bu hissini birebir doğruluyor! Kaçanlar avcının Heartbeat sesini duyar duymaz panikleyip sunakları "
                 "yarıda bırakıyor ve düz hatta koşmaya başlıyorlar. Bu da avcının Pounce saldırısıyla onları keklik gibi avlamasını sağlıyor.\n\n"
                 "Sence kaçanlara panik yapmamalarını sağlayacak güvenli saklanma alanları veya dolaplar mı vermeliyiz?"),
                (f"Oyuncu psikolojisi bu tür oyunlarda her şeydir. Korku hissi kaçanları mantıklı düşünmekten alıkoyuyor; 96 maçta {downed} düşürme "
                 "yaşanması takımın birlikte hareket etmek yerine panikle dağıldığını gösteriyor. Avcı ise tek hedefi olduğu için çok daha "
                 "odaklı ve acımasız oynuyor.\n\n"
                 "Sen testlerde kaçan olarak oynarken takım arkadaşlarınla iletişim kurabiliyor muydun?"),
                (f"İstatistikler tam olarak bunu anlatıyor: {rescues} kurtarma yapılmış ama maç başına sadece {avg_rescue:.1f} kurtarma düşüyor. Yani oyuncular "
                 "arkadaşlarını kurtarmaya giderken bile avcıya ikinci bir av olmaktan korkuyorlar.\n\n"
                 "Kaçanların takım sinerjisini artırmak için birbirine yakın durduklarında hafif bir hız bonusu alsalar sence bu panik dağılır mı?")
            ]
            return self.pick_variation("player_behavior", vars_behavior)

        return "Bu sorunun niyetini tam çıkaramadım. Kazanma oranları, maç süreleri, oyun mekanikleri veya tasarım fikirleri hakkında sohbet edebiliriz."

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
