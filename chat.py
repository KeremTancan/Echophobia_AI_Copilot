"""
Echophobia AI Balance Copilot — v3.2 (Hibrit NLU + Telemetri Aracı + RAG + Yerel LLM + Çıktı Doğrulama)
---------------------------------------------------------------------------------------------------------
Hands-On Large Language Models Ders Müfredatı ile Tam Uyumlu Boru Hattı:
  1. HybridNLUEngine   : PyTorch Transformer Block + BPE + Representation Embeddings (14 Niyet, 13 BIO Slot)
  2. Telemetry Tool    : Soruya özel deterministik Python veri aracı (3B modelin 35 sayı arasında kaybolmasını önler)
  3. LocalRAGEngine    : Statik oyun mekanikleri + canlı telemetri üzerinde Anlamsal Arama (Top-2)
  4. LocalQuantizedLLM : Yerel Ollama (qwen2.5:3b / 7b) + Kayan Pencereli Hafıza
  5. Output Verifier   : Bölüm 6 (Output Verification) — 3B model sayı uydurursa yakalar ve kesin veriyi korur
"""

import re
import random
from cloud_data_loader import get_telemetry_stats
from hybrid_nlu import HybridNLUEngine
from rag_engine import LocalRAGEngine
from local_llm import LocalQuantizedLLM
from visual_builder import build_visual, render_visual_cli


class EchophobiaChatbot:
    def __init__(self, auto_sync=True, llm_model=None):
        print("[1/4] Hibrit NLU motoru yükleniyor (Transformer Block + BPE + Representation)...")
        self.nlu = HybridNLUEngine()

        print("[2/4] Canlı telemetri verileri analiz ediliyor...")
        self.stats = get_telemetry_stats(auto_sync=auto_sync)

        print("[3/4] Yerel RAG anlamsal arama indeksi oluşturuluyor...")
        self.rag = LocalRAGEngine().build_index(self.stats)

        print("[4/4] Yerel Quantized LLM (Ollama) bağlantısı kontrol ediliyor...")
        self.llm = LocalQuantizedLLM(model_name=llm_model)

        self.context = {
            "last_role": None,
            "last_map": None,
            "last_intent": None,
            "last_query": None,
            "last_tool_payload": None,
        }
        self.last_template_indices = {}
        self.debug_mode = False

        if self.stats:
            print(
                f"[Hazır] Canlı Telemetri: {self.stats['total_matches']} benzersiz maç "
                f"({self.stats['total_raw_files']} ham dosya)"
            )
        if self.llm.available:
            print(f"[Üretken Mod] Yerel Quantized LLM aktif -> {self.llm.model_name} (Ollama) + Output Verification\n")
        else:
            print(
                "[Bilgi] Yerel Ollama bulunamadı -> RAG + Hibrit NLU Akıllı Sentez Modu aktif.\n"
            )

    def sync_live_data(self):
        """Google Drive'daki yeni maçları anlık tarar ve RAG indeksini günceller."""
        print("[Senkronizasyon] Google Drive taranıyor...")
        self.stats = get_telemetry_stats(auto_sync=True)
        if self.stats:
            self.rag.build_index(self.stats)
            return (
                f"Bulut verisi ve RAG bilgi bankası güncellendi! Sistem şu an {self.stats['total_matches']} "
                f"benzersiz maç ({self.stats['total_raw_files']} ham dosya) üzerinden analiz yapıyor."
            )
        return "Güncelleme sırasında telemetri verisine erişilemedi."

    def _is_explanatory_or_conceptual(self, q_lower):
        """
        Kullanıcı sadece tek bir sayı değil, 'neden/nasıl/farkı ne/X mi Y mi/açıkla'
        şeklinde açıklama, yorum veya kavram ayrımı istiyorsa True döner.
        Bu tür sorular her zaman Yerel LLM + Hafıza + RAG'e yönlendirilir.
        """
        explanatory_cues = [
            "nasıl oldu", "nasıl kazan", "neden ", "niye ", "açıkla", "ne demek",
            "farkı ne", "farkları ne", "o iş", "yani ", "emin misin", "yorumla",
            "anlat", "sence", "nasıl oluyor", "mı yoksa", "mi yoksa",
        ]
        if any(cue in q_lower for cue in explanatory_cues):
            return True
        # "X mı Y mı" / "X mi Y mi" kavram karşılaştırma soruları
        if re.search(r"\b(mı|mi|mu|mü)\b.+\b(mı|mi|mu|mü)\b", q_lower):
            return True
        return False

    def _is_conversational_followup(self, q_lower):
        """Aktif sohbette önceki tura referans veren kısa takip sorularını tanır."""
        if not self.llm.history:
            return False
        followup_cues = ["nasıl oldu", "o iş", "neden", "niye", "peki", "yani", "nasıl kazan", "o zaman", "bunun sebebi", "detay"]
        return any(c in q_lower for c in followup_cues) or len(q_lower.split()) <= 4

    def _detect_style_followup(self, q_lower):
        """Kullanıcı sadece 'kısa cevap ver' veya 'uzun anlat' dediyse bunu algılar."""
        words = q_lower.split()
        if len(words) <= 5:
            if any(w in q_lower for w in ["kısa", "özet", "tek cümle", "kısaca"]):
                return "short"
            if any(w in q_lower for w in ["uzun", "detaylı", "ayrıntılı", "açıkla"]):
                return "long"
        return None

    def _run_telemetry_tool(self, user_query, nlu):
        """
        Hands-On LLMs Bölüm 7 (Tool Calling / Focused Data Grounding):
        Sorunun tam olarak hangi metriği istediğini deterministik Python ile hesaplar ve
        sadece o soruya ait net gerçek kartını + izin verilen/zorunlu sayıları döner.
        """
        st = self.stats
        if not st:
            return {
                "is_numeric_query": False,
                "fact_card": "Telemetri verisi şu an yüklü değil.",
                "verified_answer": "Telemetri verilerine şu an erişilemiyor.",
                "allowed_numbers": [],
                "required_numbers": [],
                "need_rag": True,
            }

        io = st["items_objectives"]
        eg = st["early_game"]
        q = user_query.lower()
        intent = nlu["intent"]
        dist = io.get("altar_delivery_distribution", {})
        r_matches = io.get("runner_logged_matches", 0)

        # ------------------------------------------------------------------
        # 1. Spesifik X/5 Batarya / Tüm Bataryalar / Son Kaçma Evresi Sorgusu
        # ------------------------------------------------------------------
        frac_match = re.search(r"\b([0-5])\s*/\s*5\b", q)
        is_all_5 = any(p in q for p in ["tüm batarya", "bütün batarya", "hepsi takıl", "son kaçma evre", "kapı açıl"])
        if frac_match or (is_all_5 and ("batarya" in q or "kaçma" in q or "kapı" in q)):
            k = int(frac_match.group(1)) if frac_match else 5
            cnt = dist.get(k, 0)
            pct = round((cnt / r_matches) * 100.0, 1) if r_matches else 0.0

            if k == 5:
                verified = (
                    f"Runner logu bulunan {r_matches} maçtan tam {cnt} tanesinde (%{pct}) 5/5 batarya tesliminin "
                    f"tamamı birebir kaydedilmiştir. Genel {st['total_matches']} maçta ise Runner'lar toplam "
                    f"{st['runner_wins']} maç (%{st['runner_win_rate']}) kazanmıştır.\n"
                    f"22 Runner galibiyetinin teknik kırılımı (MinigameComplete yalnızca yapan oyuncunun loguna yazıldığı için): "
                    f"3 maçta tüm teslimler kaydedilmiş (5/5), 6 maçta yalnızca Hunter logu yüklü (logda 0 teslim görünür), "
                    f"12 maçta sadece 1-2 Runner logu yüklü (kalan bataryaları diğer Runner'lar/Botlar takmış), "
                    f"1 maçta (27.4 sn) ise Hunter erken çıktığı için Runner'lar hükmen kazanmıştır."
                )
                return {
                    "is_numeric_query": True,
                    "fact_card": verified,
                    "verified_answer": verified,
                    "allowed_numbers": [r_matches, cnt, pct, st["total_matches"], st["runner_wins"], st["runner_win_rate"], 5],
                    "required_numbers": [cnt],
                    "need_rag": False,
                }
            else:
                verified = (
                    f"Runner logu bulunan {r_matches} maçtan tam {cnt} tanesinde (%{pct}) sunağa tam olarak "
                    f"{k}/5 batarya takılmıştır."
                )
                return {
                    "is_numeric_query": True,
                    "fact_card": verified,
                    "verified_answer": verified,
                    "allowed_numbers": [r_matches, cnt, pct, k, 5],
                    "required_numbers": [cnt, pct],
                    "need_rag": False,
                }

        # ------------------------------------------------------------------
        # 2. Batarya Bulma/Toplama vs Sunağa Takma Karşılaştırması
        # ------------------------------------------------------------------
        if "batarya" in q and any(w in q for w in ["takma", "sunak", "fark", "bulma", "alma", "oran"]):
            verified = (
                f"Sunağa takma oranı daha düşüktür. Runner loglu {r_matches} maçın {io['matches_with_battery_pickup']} "
                f"tanesinde (%{io['matches_with_battery_pickup_pct']}) en az 1 batarya yerden toplanmış (toplam {io['battery_pickups']} batarya), "
                f"ancak yalnızca {io['matches_with_altar_delivery']} maçta (%{io['matches_with_altar_delivery_pct']}) sunağa takılabilmiştir "
                f"(toplam {io['minigame_completes']} teslim, yani toplanan bataryaların %{io['battery_to_altar_conversion_pct']}'ı sunağa ulaşabilmiş). "
                f"Sunağa ulaşıp minigame başlatıldığında ise tamamlama oranı %{io['minigame_completion_rate']} ({io['minigame_completes']}/{io['minigame_starts']}). "
                f"Asıl kayıp bataryayı bulup sunağa sağ salim taşıma aşamasındadır."
            )
            return {
                "is_numeric_query": True,
                "fact_card": verified,
                "verified_answer": verified,
                "allowed_numbers": [
                    r_matches, io["matches_with_battery_pickup"], io["matches_with_battery_pickup_pct"],
                    io["battery_pickups"], io["matches_with_altar_delivery"], io["matches_with_altar_delivery_pct"],
                    io["minigame_completes"], io["battery_to_altar_conversion_pct"],
                    io["minigame_completion_rate"], io["minigame_starts"],
                ],
                "required_numbers": [io["battery_pickups"], io["minigame_completes"]],
                "need_rag": False,
            }

        # ------------------------------------------------------------------
        # 3. Hunter Yakalama / Düşürülme Sayısı (query_downed veya "yakalama")
        # ------------------------------------------------------------------
        if intent == "query_downed" or any(w in q for w in ["yakalama sayısı", "kaç yakala", "kaç kişi düşür", "kaç düşür"]):
            verified = (
                f"Analiz edilen {st['total_matches']} benzersiz maçta Hunter toplam {st['downed_events']} kez "
                f"Runner düşürdü/yakaladı (maç başına ortalama {st['avg_downed_per_match']} düşürme). "
                f"İlk düşürülme ortalama {eg['avg_first_downed_sec']}. saniyede gerçekleşiyor."
            )
            return {
                "is_numeric_query": True,
                "fact_card": verified,
                "verified_answer": verified,
                "allowed_numbers": [st["total_matches"], st["downed_events"], st["avg_downed_per_match"], eg["avg_first_downed_sec"]],
                "required_numbers": [st["downed_events"]],
                "need_rag": False,
            }

        # ------------------------------------------------------------------
        # 4. Kazanma Oranları (query_winrate)
        # ------------------------------------------------------------------
        if intent == "query_winrate":
            verified = (
                f"Analiz edilen {st['total_matches']} benzersiz maçta ({st['total_raw_files']} ham dosya) "
                f"Hunter kazanma oranı %{st['hunter_win_rate']} ({st['hunter_wins']} maç), "
                f"Runner kazanma oranı ise %{st['runner_win_rate']} ({st['runner_wins']} maç)."
            )
            return {
                "is_numeric_query": True,
                "fact_card": verified,
                "verified_answer": verified,
                "allowed_numbers": [st["total_matches"], st["total_raw_files"], st["hunter_win_rate"], st["hunter_wins"], st["runner_win_rate"], st["runner_wins"]],
                "required_numbers": [st["hunter_win_rate"]],
                "need_rag": False,
            }

        # ------------------------------------------------------------------
        # 5. Maç Süresi (query_duration)
        # ------------------------------------------------------------------
        if intent == "query_duration":
            verified = (
                f"Maçlar ortalama {st['avg_duration_min']} dakika (medyan {st['median_duration_min']} dk) sürüyor. "
                f"Hunter kazandığında ortalama {st['hunter_win_avg_dur_min']} dk, Runner kazandığında ise "
                f"{st['runner_win_avg_dur_min']} dk sürüyor."
            )
            return {
                "is_numeric_query": True,
                "fact_card": verified,
                "verified_answer": verified,
                "allowed_numbers": [st["total_matches"], st["avg_duration_min"], st["median_duration_min"], st["hunter_win_avg_dur_min"], st["runner_win_avg_dur_min"]],
                "required_numbers": [st["avg_duration_min"]],
                "need_rag": False,
            }

        # ------------------------------------------------------------------
        # 6. Kurtarma / Revive (query_rescue)
        # ------------------------------------------------------------------
        if intent == "query_rescue":
            verified = (
                f"Toplam {st['rescues']} kurtarma olayı kaydedildi (maç başına {st['avg_rescues_per_match']}). "
                f"Başlatılan {st['rescue_starts']} kurtarma girişiminin yalnızca {st['rescue_completes']} adedi "
                f"tamamlanabildi (%{st['rescue_completion_rate']} başarı — neredeyse yarısı Avcı tarafından kesiliyor)."
            )
            return {
                "is_numeric_query": True,
                "fact_card": verified,
                "verified_answer": verified,
                "allowed_numbers": [st["total_matches"], st["rescues"], st["avg_rescues_per_match"], st["rescue_starts"], st["rescue_completes"], st["rescue_completion_rate"]],
                "required_numbers": [st["rescue_completion_rate"]],
                "need_rag": False,
            }

        # ------------------------------------------------------------------
        # 7. Ölüm Bölgeleri / Hotspots (query_hotspots)
        # ------------------------------------------------------------------
        if intent == "query_hotspots":
            clusters = st["hotspots"]["clusters"]
            lines = ", ".join(
                f"#{c['rank']} {c['zone_label']} ({c['count']} ölüm / %{c['share_pct']})"
                for c in clusters
            )
            verified = f"Construction haritasındaki {st['downed_events']} düşürülmenin 4 K-Means ölüm bölgesi: {lines}."
            nums = [st["downed_events"]]
            for c in clusters:
                nums.extend([c["rank"], c["count"], c["share_pct"], abs(c["center_x"]), abs(c["center_z"])])
            return {
                "is_numeric_query": True,
                "fact_card": verified,
                "verified_answer": verified,
                "allowed_numbers": nums,
                "required_numbers": [clusters[0]["count"]] if clusters else [],
                "need_rag": False,
            }

        # ------------------------------------------------------------------
        # 8. Eşya & Görev Özeti (query_items_objectives)
        # ------------------------------------------------------------------
        if intent == "query_items_objectives":
            verified = (
                f"{st['total_matches']} maçta ({r_matches} Runner loglu): {io['battery_pickups']} Batarya toplama, "
                f"{io['minigame_completes']} Sunak teslimi (%{io['minigame_completion_rate']} minigame tamamlama, "
                f"%{io['minigame_step_accuracy']} adım isabeti), {io['decoy_pickups']} Decoy toplama ({io['decoy_throws']} fırlatma) "
                f"ve {io['vault_count']} Vault (engelden atlama) kaydedildi."
            )
            return {
                "is_numeric_query": True,
                "fact_card": verified,
                "verified_answer": verified,
                "allowed_numbers": [
                    st["total_matches"], r_matches, io["battery_pickups"], io["minigame_completes"],
                    io["minigame_starts"], io["minigame_completion_rate"], io["minigame_step_accuracy"],
                    io["decoy_pickups"], io["decoy_throws"], io["vault_count"],
                ],
                "required_numbers": [io["battery_pickups"]],
                "need_rag": False,
            }

        # ------------------------------------------------------------------
        # 9. Harita Bilgisi (query_map veya "harita" / "nerede geç")
        # ------------------------------------------------------------------
        if intent == "query_map" or any(w in q for w in ["harita", "nerede geç", "map"]):
            top_hs = st["hotspots"]["clusters"][0]
            verified = (
                f"Oyunun haritası 'Construction' (Şantiye) haritasıdır (Bodrum, Zemin Kat ve Üst Kat/İskele). "
                f"Tüm {st['total_matches']} benzersiz maç bu haritada oynandı (Hunter: {st['hunter_wins']}, Runner: {st['runner_wins']}). "
                f"Ölümlerin %{top_hs['share_pct']}'i {top_hs['zone_label']} bölgesinde yoğunlaşıyor."
            )
            return {
                "is_numeric_query": True,
                "fact_card": verified,
                "verified_answer": verified,
                "allowed_numbers": [st["total_matches"], st["hunter_wins"], st["runner_wins"], top_hs["share_pct"], top_hs["count"]],
                "required_numbers": [],
                "need_rag": True,
            }

        # ------------------------------------------------------------------
        # 10. Denge Tavsiyesi & Serbest Tasarım Sohbeti
        # ------------------------------------------------------------------
        top_hs = st["hotspots"]["clusters"][0]
        if st["hunter_win_rate"] > 60.0:
            diag = (
                f"DENGE TEŞHİSİ: Hunter (%{st['hunter_win_rate']}) AŞIRI GÜÇLÜ (ideal band %50-%55) -> "
                f"Hunter'ı ZAYIFLATMAK (Pounce/Sonic Scream cooldown artır), Runner'ı (%{st['runner_win_rate']}) "
                f"GÜÇLENDİRMEK (stamina yenilenmesi, revive hızı, ek kaçış/Decoy) gerekir!"
            )
        elif st["hunter_win_rate"] < 40.0:
            diag = (
                f"DENGE TEŞHİSİ: Hunter (%{st['hunter_win_rate']}) ZAYIF -> Hunter'ı güçlendirmek, Runner'ı zayıflatmak gerekir."
            )
        else:
            diag = f"DENGE TEŞHİSİ: Oyun dengeli (Hunter %{st['hunter_win_rate']})."

        compact_summary = (
            f"{diag}\n"
            f"Canlı {st['total_matches']} maç özeti: Hunter %{st['hunter_win_rate']} ({st['hunter_wins']} maç), "
            f"Runner %{st['runner_win_rate']} ({st['runner_wins']} maç), ort. süre {st['avg_duration_min']} dk, "
            f"toplam {st['downed_events']} düşürme, kurtarma tamamlama %{st['rescue_completion_rate']} ({st['rescue_completes']}/{st['rescue_starts']}), "
            f"en yoğun ölüm bölgesi {top_hs['zone_label']} (%{top_hs['share_pct']})."
        )
        return {
            "is_numeric_query": False,
            "fact_card": compact_summary,
            "verified_answer": compact_summary,
            "allowed_numbers": [],
            "required_numbers": [],
            "need_rag": True,
        }

    def respond_with_trace(self, user_query):
        """
        Tam boru hattını çalıştırır ve (yanıt_metni, şeffaf_izleme_sözlüğü) döner.
        """
        q_clean = user_query.strip()
        q_lower = q_clean.lower()

        if q_lower in ["/guncelle", "/sync", "güncelle", "senkronize et"]:
            return self.sync_live_data(), {"command": "sync"}

        # Stil takip komutu kontrolü ("kısa cevap ver" / "uzun yanıt ver")
        style_mod = self._detect_style_followup(q_lower)
        is_explanatory = self._is_explanatory_or_conceptual(q_lower)
        is_followup = self._is_conversational_followup(q_lower)

        if style_mod and self.context.get("last_tool_payload"):
            tool_payload = self.context["last_tool_payload"]
            nlu = {"intent": self.context.get("last_intent") or "followup", "confidence": 1.0, "entities": {}, "semantic_sim": 1.0, "top_attended_tokens": []}
            effective_query = f"Önceki soruyu ({self.context['last_query']}) {'çok kısa 1-2 cümleyle' if style_mod == 'short' else 'detaylı şekilde'} yanıtla."
            style_hint = style_mod
        else:
            nlu = self.nlu.analyze(q_clean)
            tool_payload = self._run_telemetry_tool(q_clean, nlu)
            effective_query = q_clean
            style_hint = "normal"
            self.context["last_intent"] = nlu["intent"]
            self.context["last_query"] = q_clean
            self.context["last_tool_payload"] = tool_payload

        # Açıklayıcı veya takip sorularında RAG her zaman devrede olsun
        need_rag = tool_payload["need_rag"] or is_explanatory or is_followup
        rag_chunks = []
        if need_rag:
            rag_query = effective_query
            if is_followup and self.context.get("last_query") and self.context["last_query"] != q_clean:
                rag_query = f"{self.context['last_query']} {effective_query}"
            rag_chunks = self.rag.retrieve(
                rag_query, intent_hint=nlu["intent"], entities=nlu.get("entities"), top_k=2
            )
            top_rag_score = rag_chunks[0]["score"] if rag_chunks else 0.0
            has_domain_word = any(
                w in q_lower
                for w in ["oyun", "echophobia", "maç", "avcı", "hunter", "kaçan", "runner", "denge", "harita", "sunak", "batarya", "proje", "mekanik", "vault", "decoy"]
            )
            # Aktif sohbet takip sorusuysa OOD engeline takılma!
            if (
                not is_followup
                and not is_explanatory
                and nlu["intent"] not in ("greeting", "farewell", "unknown", "followup")
                and len(nlu.get("entities", {})) == 0
                and not has_domain_word
                and top_rag_score < 0.075
                and not tool_payload["is_numeric_query"]
            ):
                nlu["intent"] = "unknown"

        # Kapsam Dışı hızlı yanıt (aktif takip sorularını engelleme)
        if nlu["intent"] == "unknown" and not is_followup and not is_explanatory:
            answer = (
                "Bu soru Echophobia oyun verilerinin dışında görünüyor. "
                "Kazanma oranları, batarya/sunak istatistikleri, ölüm bölgeleri (hotspots) veya oyun tasarımı hakkında konuşabiliriz."
            )
            return answer, {"nlu": nlu, "rag_chunks": [], "engine": "OOD Guard", "verified": True, "memory_turns": len(self.llm.history) // 2}

        # YÖNLENDİRME STRATEJİSİ:
        # 1) Saf sayısal sorgu (açıklama/kavram karşılaştırması DEĞİLSE ve 'uzun' istenmediyse):
        #    %100 kesin Python Telemetri Aracı yanıtını ver VE hafızaya kaydet (takip sorusu için!).
        # 2) Açıklama, 'neden/nasıl', kavram sorusu ('vault X mı Y mı'), takip sorusu ('nasıl oldu o iş'):
        #    Yerel Quantized LLM (qwen2.5:3b) + RAG + Sohbet Hafızası ile doğal yanıt üret!
        if tool_payload["is_numeric_query"] and style_hint != "long" and not is_explanatory:
            answer = tool_payload["verified_answer"]
            if style_hint == "short":
                answer = answer.split(". ")[0].strip().rstrip(".") + "."
            verified = True
            engine_used = "Deterministic Telemetry Tool (Exact Verified Numbers)"
            self.llm.add_turn(q_clean, answer)
        else:
            # Açıklayıcı/kavramsal sorularda strict sayı reddi yerine doğal açıklamaya izin ver
            use_strict_check = tool_payload["is_numeric_query"] and not is_explanatory and not is_followup
            llm_answer, verified = self.llm.generate(
                effective_query,
                focused_fact=tool_payload["fact_card"],
                rag_chunks=rag_chunks,
                style_hint=style_hint,
                allowed_numbers=tool_payload["allowed_numbers"] if use_strict_check else [],
                required_numbers=tool_payload["required_numbers"] if use_strict_check else [],
                use_history=True,
            )

            if llm_answer and (verified or not use_strict_check):
                answer = llm_answer
                engine_used = f"Local LLM ({self.llm.model_name}) + RAG + Memory"
            elif llm_answer and not verified:
                answer = tool_payload["verified_answer"]
                engine_used = "Output Verifier Guard (LLM halüsinasyonu engellendi)"
            else:
                answer = tool_payload["verified_answer"]
                engine_used = "Deterministic Telemetry Tool + RAG (Ollama kapalı)"

            self.llm.add_turn(q_clean, answer)

        visual = build_visual(q_clean, nlu, self.stats)

        trace = {
            "nlu": nlu,
            "rag_chunks": [{"title": c["title"], "score": c["score"]} for c in rag_chunks],
            "engine": engine_used,
            "verified": verified,
            "memory_turns": len(self.llm.history) // 2,
            "visual": visual,
        }
        return answer, trace

    def respond(self, user_query):
        answer, _ = self.respond_with_trace(user_query)
        return answer


def run_cli():
    print("=" * 72)
    print("  ECHOPHOBIA AI BALANCE COPILOT v3.2 (Transformer + Tool + RAG + Verifier)")
    print("=" * 72)
    bot = EchophobiaChatbot(auto_sync=True)
    print("Komutlar: '/guncelle' (Drive) | '/debug' (NLU+RAG+Verifier) | '/temizle' | 'çıkış'\n")

    while True:
        try:
            query = input("\nGeliştirici: ").strip()
            if not query:
                continue
            low = query.lower()
            if low in ["çıkış", "exit", "quit", "q"]:
                print("Asistan: Oturum sonlandırıldı. İyi çalışmalar!")
                break
            if low == "/debug":
                bot.debug_mode = not bot.debug_mode
                print(f"[Sistem] Debug / XAI görünümü: {'AÇIK' if bot.debug_mode else 'KAPALI'}")
                continue
            if low == "/temizle":
                bot.llm.clear_memory()
                bot.context = {"last_role": None, "last_map": None, "last_intent": None, "last_query": None, "last_tool_payload": None}
                print("[Sistem] Konuşma hafızası temizlendi.")
                continue
            if low == "/durum":
                bot.llm.refresh_status()
                print(
                    f"[Durum] Ollama: {'AKTİF (' + str(bot.llm.model_name) + ')' if bot.llm.available else 'KAPALI'} | "
                    f"Hafıza: {len(bot.llm.history)//2} tur | "
                    f"Canlı Maç: {bot.stats['total_matches'] if bot.stats else 0}"
                )
                continue

            response, trace = bot.respond_with_trace(query)
            if bot.debug_mode and "nlu" in trace:
                nlu = trace["nlu"]
                print(f"  [NLU] Niyet: {nlu['intent']} (%{nlu['confidence']*100:.1f}) | Slotlar: {nlu.get('entities', {})}")
                print(f"  [RAG] {[(c['title'][:36], c['score']) for c in trace['rag_chunks']]}")
                print(f"  [Motor] {trace['engine']}")

            print(f"Asistan: {response}")
            if trace.get("visual"):
                print(render_visual_cli(trace["visual"]))
        except (KeyboardInterrupt, EOFError):
            print("\nAsistan: Oturum sonlandırıldı.")
            break


if __name__ == "__main__":
    run_cli()
