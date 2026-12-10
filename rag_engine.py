"""
Echophobia AI Copilot — Yerel Anlamsal Arama & RAG Motoru (Retrieval-Augmented Generation)
------------------------------------------------------------------------------------------
Hands-On Large Language Models (Bölüm 8: Semantic Search & RAG) paralelinde,
dış API veya bulut vektör veritabanı gerektirmeden tamamen yerel çalışan
anlamsal bilgi getirme (Retrieval) motoru.

İçerik Kaynakları:
  1. Statik Oyun Tasarımı & Kod Tabanı Bilgi Parçaları (Chunks):
     - Echophobia mekanikleri (Ekolokasyon, Pounce, Sonic Scream, Heartbeat, Decoy,
       Batarya, Ritüel Sunakları, Echo Resonance Minigame, Vinç Kapısı, Mikrofon Ses Dalgaları)
     - Literatür temelleri (Gagné 2011, Machairidis 2021, McCready 2023, Sharma 2024, GDPR 2024)
  2. Dinamik Canlı Telemetri Parçaları:
     - cloud_data_loader.py'den gelen güncel 102+ maç istatistikleri, 4 K-Means ölüm bölgesi,
       Random Forest özellik önemi ve eşya/minigame verileri anlık chunk'lara dönüştürülür.
"""

import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from nlp_utils import clean_words


STATIC_KNOWLEDGE_CHUNKS = [
    {
        "id": "mech_hunter_core",
        "title": "Hunter (Avcı) Kör Görüş, Ekolokasyon ve Yetenekleri",
        "tags": "avcı hunter canavar kör ekolokasyon pounce sonic scream çığlık ses dalgası yetenek",
        "content": (
            "Echophobia 1v3 asimetrik korku oyunudur. Hunter (Avcı) karanlık/kısıtlı görüşe sahiptir ve "
            "temel olarak ekolokasyon (ses dalgaları) ile avlanır. İki ana yeteneği vardır: "
            "1) Pounce (Atılma Saldırısı): Ani ileri fırlama yaparak yakın mesafedeki kaçanı yere indirir (Downed). "
            "2) Sonic Scream ([F] tuşu): Çığlık atarak çevredeki ses/eko dalgalarını tetikler ve kaçanların yerini açığa çıkarır. "
            "Ayrıca Hunter yaklaştıkça kaçanlarda Heartbeat (kalp atışı) gerilim sistemi hızlanır."
        ),
    },
    {
        "id": "mech_runner_core",
        "title": "Runner (Kaçan) Hayatta Kalma, Stamina, Vault ve Mikrofon Mekaniği",
        "tags": "kaçan runner survivor stamina dayanıklılık vault atlama mikrofon ses photon voice kurtarma revive",
        "content": (
            "3 Runner (Kaçan) oyuncusu haritada sessizce hareket ederek hayatta kalmaya çalışır. "
            "Koşma (Shift) stamina harcar ve güçlü ses dalgası yayar. Engellerin üzerinden atlama (Vault) "
            "kaçış manevrası sağlar. Photon Voice entegrasyonu sayesinde oyuncuların gerçek mikrofon sesleri "
            "de oyun içinde ses dalgası oluşturup Avcı'ya konum bildirir. Yere düşen (Downed) bir kaçan "
            "takım arkadaşları tarafından yerden kaldırılabilir (Revive); kurtarılamazsa Echo (hayalet) durumuna geçer."
        ),
    },
    {
        "id": "mech_items_objectives",
        "title": "Eşyalar (Decoy, Batarya), 5/5 Sunak Görevi ve Son Kaçma Evresi (Vinç Kapısı / Asansör)",
        "tags": "decoy sahte ses batarya pil 5/5 sunak altar ritüel minigame echo resonance vinç kapısı crane gate asansör son kaçma evresi çıkış vault",
        "content": (
            "Kaçanların kazanma koşulu, haritadaki Bataryaları (Battery) toplayıp Ritüel Sunağına (Ritual Altar) "
            "takmak ve Echo Resonance Minigame'ini tamamlamaktır. Son kaçma evresine geçmek için toplam 5 batarya (5/5) "
            "sunağa teslim edilmelidir. 5/5 tamamlandığında Vinç Kapısı (Crane Gate) / Asansör açılır ve kaçanlar dışarı "
            "çıkarak maçı kazanır. Decoy (Sahte Ses Tuzağı) fırlatılarak Avcı'yı şaşırtır. "
            "Önemli ayrım: Vault bir eşya veya sunak değildir; engellerin/çitlerin üzerinden atlama hareketidir."
        ),
    },
    {
        "id": "mech_construction_map",
        "title": "Harita Adı: Construction (Şantiye) ve Çok Katlı Geometri",
        "tags": "construction şantiye inşaat harita map isim adı nedir nerede geçiyor geçmektedir mekan yer ortam kat bodrum zemin üst iskele darboğaz",
        "content": (
            "Echophobia oyununun haritasının adı 'Construction' (Şantiye / İnşaat Sahası) haritasıdır. "
            "Çok katlı karanlık bir şantiye ortamında geçer: Alt Kat/Bodrum (Y < -1m), Zemin Kat (-1m..3.5m) ve "
            "Üst Kat/İskele (Y > 3.5m). X koordinatı -82m ile -13m, Z koordinatı 6m ile 72m arasındadır."
        ),
    },
    {
        "id": "balance_theory",
        "title": "Asimetrik Korku Oyunlarında İdeal Denge Bandı ve Dengeleme Kaldıraçları",
        "tags": "denge dengesizlik nerf buff ideal oran 50 55 cooldown stamina pounce tasarım öneri",
        "content": (
            "Asimetrik 1v3 korku oyunlarında (Dead by Daylight, Phasmophobia vb.) sağlıklı rekabet için "
            "Avcı (Hunter) kazanma oranının %50-%55 bandında olması hedeflenir. Avcı %60'ın üzerine çıktığında "
            "en etkili dengeleme kaldıraçları: Pounce bekleme süresini (cooldown) veya ıskalama toparlanma süresini "
            "(miss recovery) artırmak, Sonic Scream bekleme süresini uzatmak, Runner stamina yenilenmesini hızlandırmak, "
            "kurtarma (revive) süresini kısaltmak veya kaçanlara başlangıç Decoy/sis/kalkan gibi karşı-hamle araçları vermektir."
        ),
    },
    {
        "id": "game_overview_vision",
        "title": "Echophobia Genel Vizyonu, Korku Atmosferi ve Geliştirme Süreci",
        "tags": "echophobia oyun korku gerilim atmosfer potansiyel tutar sarar steam bağımsız proje geliştirici deneyim",
        "content": (
            "Echophobia, bağımsız olarak Unity ve Photon PUN2 + Photon Voice altyapısıyla geliştirilen "
            "1v3 çok oyunculu asimetrik bir korku oyunudur. Karanlık şantiye atmosferi, ses dalgalarıyla "
            "avlanan kör canavar konsepti ve gerçek mikrofon seslerinin canavarı çekmesi oyuna Dead by Daylight "
            "ve Phasmophobia çizgisinde yüksek bir rekabetçi korku potansiyeli ve Steam'de dikkat çekici bir kimlik kazandırır."
        ),
    },
    {
        "id": "lit_academic_foundations",
        "title": "Projenin Literatür ve Ders Temelleri (NAACL 2018, Transformer, RAG, Telemetry, GDPR)",
        "tags": "literatür makale bilimsel transformer bilstm rag bpe gagne machairidis mccready sharma gdpr gizlilik hoca sunum",
        "content": (
            "Echophobia AI Copilot projesi hem Derin Öğrenme literatürüne hem oyun analitiği literatürüne dayanır: "
            "- NLU: NAACL 2018 Slot-Gated Bi-LSTM (baseline) ile sıfırdan PyTorch Transformer Block + BPE Tokenizer ve "
            "Representation Embeddings modelleri kıyaslanmıştır (14 niyet, 13 BIO slot). "
            "- Mekânsal Telemetri: Gagné et al. (2011) ve Balance & Flow Maps yaklaşımıyla K-Means ölüm ısı haritaları çıkarılır. "
            "- Erken Oyun Tahmini: Machairidis (2021) yaklaşımıyla Random Forest özellik önemi hesaplanır. "
            "- Veri Gizliliği: Xynogalas & Leiser (2024) GDPR ilkeleri doğrultusunda istemci telemetrisi yalnızca kullanıcı açık "
            "rızası (EnableAITelemetry == 1) ile anonim olarak toplanır."
        ),
    },
]


class LocalRAGEngine:
    def __init__(self):
        self.chunks = []
        self.char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
        self.word_vec = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True)
        self.chunk_matrix = None

    def _build_dynamic_telemetry_chunks(self, stats):
        if not stats:
            return []

        io = stats.get("items_objectives", {})
        eg = stats.get("early_game", {})
        clusters = stats.get("hotspots", {}).get("clusters", [])

        hotspot_desc = "; ".join(
            f"#{c['rank']} {c['zone_label']} (X={c['center_x']}, Z={c['center_z']}, Y={c['center_y']}): {c['count']} ölüm (%{c['share_pct']})"
            for c in clusters
        )
        top_feats = ", ".join(
            f"{k}: %{v}" for k, v in list(eg.get("feature_importances", {}).items())[:5]
        )

        return [
            {
                "id": "live_winrate_duration",
                "title": "Canlı Telemetri — Kazanma Oranları ve Maç Süreleri",
                "tags": "canlı veri kazanma oranı galibiyet hunter runner süre dakika kaç maç",
                "content": (
                    f"Canlı Google Drive telemetrisinde {stats['total_raw_files']} ham oyuncu dosyası "
                    f"{stats['total_matches']} benzersiz karşılaşmaya tekilleştirilmiştir. "
                    f"Hunter kazanma oranı %{stats['hunter_win_rate']} ({stats['hunter_wins']} maç), "
                    f"Runner kazanma oranı %{stats['runner_win_rate']} ({stats['runner_wins']} maç). "
                    f"Ortalama maç süresi {stats['avg_duration_min']} dakika (medyan {stats['median_duration_min']} dk). "
                    f"Hunter kazandığında maçlar ortalama {stats['hunter_win_avg_dur_min']} dk, "
                    f"Runner kazandığında {stats['runner_win_avg_dur_min']} dk sürmektedir."
                ),
            },
            {
                "id": "live_combat_rescue",
                "title": "Canlı Telemetri — Düşürülme (Downed) ve Kurtarma (Rescue) İstatistikleri",
                "tags": "düşürülme downed nakavt kurtarma revive rescue girişim başarı takım yardımlaşma",
                "content": (
                    f"Toplam {stats['downed_events']} tekilleştirilmiş Runner düşürülme olayı gerçekleşti "
                    f"(maç başına ortalama {stats['avg_downed_per_match']} düşürme). "
                    f"Toplam {stats['rescues']} kurtarma kümesi (maç başı {stats['avg_rescues_per_match']}) kaydedildi. "
                    f"Kritik bulgu: {stats['rescue_starts']} kurtarma girişiminin yalnızca {stats['rescue_completes']} tanesi "
                    f"başarıyla tamamlandı (kurtarma tamamlama oranı %{stats['rescue_completion_rate']}) — girişimlerin neredeyse yarısı Avcı tarafından kesiliyor."
                ),
            },
            {
                "id": "live_items_minigame",
                "title": "Canlı Telemetri — Batarya Toplama vs Sunağa Takma, 5/5 Kaçış Evresi, Decoy ve Vault",
                "tags": "decoy batarya pil 5/5 son kaçma evresi geçiş oranı vault atlama sunak altar minigame adım başarı eşya görev",
                "content": (
                    f"Runner logu bulunan {io.get('runner_logged_matches', 0)} maçın {io.get('matches_with_battery_pickup', 0)} tanesinde "
                    f"(%{io.get('matches_with_battery_pickup_pct', 0)}) en az 1 batarya yerden toplanmıştır (toplam {io.get('battery_pickups', 0)} adet batarya toplama, "
                    f"{io.get('battery_drops', 0)} adet yere bırakma). "
                    f"Ancak yalnızca {io.get('matches_with_altar_delivery', 0)} maçta (%{io.get('matches_with_altar_delivery_pct', 0)}) en az 1 batarya sunağa takılabilmiştir "
                    f"(toplam {io.get('minigame_completes', 0)} adet sunak teslimi). Yani toplanan {io.get('battery_pickups', 0)} bataryanın "
                    f"yalnızca %{io.get('battery_to_altar_conversion_pct', 0)}'ı sunağa takılabilmiştir; asıl kayıp bataryayı bulup sunağa taşıma aşamasındadır. "
                    f"Sunağa ulaşıp minigame başlatıldığında ise {io.get('minigame_starts', 0)} denemenin {io.get('minigame_completes', 0)} adedi tamamlanmıştır "
                    f"(minigame tamamlama oranı %{io.get('minigame_completion_rate', 0)}, adım başarısı %{io.get('minigame_step_accuracy', 0)}). "
                    f"5/5 batarya teslimi ve 22 Runner galibiyetinin teknik açıklaması: Oyunda kazanmak için 5/5 batarya gerekir. "
                    f"Ancak MinigameComplete (batarya takma) olayı yalnızca o minigame'i yapan Runner'ın kendi bilgisayarındaki log dosyasına yazılır. "
                    f"22 Runner galibiyetinin kırılımı şöyledir: 3 maçta takımdaki Runner'ların hepsinin logu yüklendiği için 5/5 teslimin tamamı kaydedildi; "
                    f"6 maçta yalnızca Hunter'ın logu yüklendiği için (Hunter dosyası Runner minigame'ini kaydetmez) logda 0 teslim görünür; "
                    f"12 maçta sadece 1-2 Runner'ın logu yüklendiği için (kalan bataryaları diğer takım arkadaşları veya Bot Runner'lar taktı) logda 1-4 teslim görünür; "
                    f"1 maçta ise (27.4 sn) Avcı erken çıktığı için Runner'lar hükmen kazandı. "
                    f"Ayrıca toplam {io.get('decoy_pickups', 0)} adet Decoy toplanıp {io.get('decoy_throws', 0)} kez fırlatılmış, "
                    f"ve {io.get('vault_count', 0)} kez Vault (engelden atlama — batarya veya sunakla hiçbir ilgisi yoktur) yapılmıştır."
                ),
            },
            {
                "id": "live_spatial_hotspots",
                "title": "Canlı Telemetri — K-Means Ölüm Bölgeleri (Spatial Hotspots / Isı Haritası)",
                "tags": "ölüm bölgesi hotspot ısı haritası koordinat nerede ölüyor darboğaz construction şantiye",
                "content": (
                    f"Construction haritasındaki {stats['downed_events']} ölüm koordinatı K-Means ile 4 mekânsal bölgeye ayrıldı: "
                    f"{hotspot_desc}. En yoğun darboğaz olan #1 numaralı bölge tek başına tüm ölümlerin yaklaşık üçte birini oluşturmaktadır."
                ),
            },
            {
                "id": "live_early_game_rf",
                "title": "Canlı Telemetri — Erken Oyun Etkisi ve Random Forest Maç Tahmini",
                "tags": "erken oyun 60 saniye snowball random forest özellik önemi tahmin neden kazanıyor",
                "content": (
                    f"Ortalama ilk düşürülme süresi {eg.get('avg_first_downed_sec', 0)} saniyedir. "
                    f"İlk 60 saniyede düşürülme gerçekleşen {eg.get('early_downed_match_count', 0)} maçta Hunter kazanma oranı "
                    f"%{eg.get('early_downed_hunter_wr', 0)} (olmayanlarda %{eg.get('late_or_no_downed_hunter_wr', 0)}). "
                    f"En az 1 sunak teslimi yapılan {eg.get('with_altar_match_count', 0)} maçta Runner kazanma oranı "
                    f"%{eg.get('no_altar_runner_wr', 0)}'ten %{eg.get('with_altar_runner_wr', 0)}'ye yükselmektedir. "
                    f"Machairidis (2021) yöntemiyle kurulan Random Forest modeli maç sonucunu 5-katlı çapraz doğrulamada "
                    f"%{eg.get('rf_cv_accuracy', 0)} doğrulukla tahmin etmektedir. En belirleyici faktörler: {top_feats}."
                ),
            },
        ]

    def build_index(self, stats=None):
        """Statik oyun bilgisi + güncel canlı telemetri parçalarını vektör indeksine yükler."""
        self.chunks = list(STATIC_KNOWLEDGE_CHUNKS) + self._build_dynamic_telemetry_chunks(stats)
        corpus = [
            " ".join(clean_words(f"{c['title']} {c['tags']} {c['content']}"))
            for c in self.chunks
        ]
        x_char = self.char_vec.fit_transform(corpus)
        x_word = self.word_vec.fit_transform(corpus)
        self.chunk_matrix = normalize(hstack([x_char, x_word]).tocsr())
        return self

    def retrieve(self, query, intent_hint=None, entities=None, top_k=3):
        """
        Kullanıcı sorgusu + NLU ipuçlarıyla en alakalı Top-K bilgi parçasını
        Kosinüs Benzerliği ile getirir (Semantic Search).
        """
        if self.chunk_matrix is None or not self.chunks:
            return []

        # Sorguyu çıkarılan varlıklar ve niyet ipucuyla hafifçe zenginleştir (Query Expansion)
        boost_terms = []
        if entities:
            for vals in entities.values():
                boost_terms.extend(vals)
        if intent_hint == "query_hotspots":
            boost_terms.extend(["ölüm bölgesi", "hotspot", "ısı haritası"])
        elif intent_hint == "query_items_objectives":
            boost_terms.extend(["decoy", "batarya", "sunak", "minigame", "vault"])
        elif intent_hint == "balance_advice":
            boost_terms.extend(["denge", "kazanma oranı", "erken oyun", "random forest"])

        enriched_query = " ".join(clean_words(query + " " + " ".join(boost_terms)))
        q_vec = normalize(hstack([
            self.char_vec.transform([enriched_query]),
            self.word_vec.transform([enriched_query]),
        ]).tocsr())

        scores = (self.chunk_matrix @ q_vec.T).toarray().squeeze(-1)
        top_indices = np.argsort(scores)[::-1][:top_k]

        results = []
        for idx in top_indices:
            c = self.chunks[int(idx)]
            results.append({
                "id": c["id"],
                "title": c["title"],
                "content": c["content"],
                "score": round(float(scores[int(idx)]), 3),
            })
        return results
