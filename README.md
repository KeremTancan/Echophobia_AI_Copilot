# Echophobia AI Balance Copilot

**Echophobia** (1 Avcı vs. 3 Kaçan yapısındaki çok oyunculu korku oyunu) için geliştirilen yerel oyun dengeleme ve canlı telemetri analiz asistanı.

Bu proje, OpenAI veya Gemini gibi harici bulut dil modeli API'lerine bağlanmadan tamamen yerel bilgisayarda çalışır. Oyun istemcilerinin Google Drive'a yüklediği maç loglarını çeker, aynı maçtan gelen oyuncu kayıtlarını tekilleştirir, K-Means ve Random Forest ile analiz eder; geliştiricinin doğal Türkçe sorularına hem yazılı dengeleme yorumu hem de mobil uygulamada çizilebilen grafik/tablo çıktıları üretir.

- **Proje Sonuç Raporu (TÜBİTAK 2209-A Formatı):** [ECHOPHOBIA_DERIN_OGRENME_SONUC_RAPORU.pdf](ECHOPHOBIA_DERIN_OGRENME_SONUC_RAPORU.pdf)
- **Mobil Geliştirici Uygulaması (React Native / Expo):** [KeremTancan/Echophobia_DevApp](https://github.com/KeremTancan/Echophobia_DevApp)
- **Unity Oyun Deposu:** [KeremTancan/CodeName_Echo](https://github.com/KeremTancan/CodeName_Echo)

---

## Sistem Akışı

```mermaid
flowchart LR
    A["Echophobia_DevApp (Mobil) / Terminal"] --> B["Yerel REST API (api_server.py)"]
    B --> C["Hibrit NLU (Transformer + BPE + Rep. Model)"]
    C --> D["Telemetri Aracı (Drive -> 102 Maç, K-Means, RF)"]
    C --> E["Yerel RAG (Oyun Mekanikleri + Canlı Özet)"]
    D --> F["Görsel Üretici (bar_chart / table / metric_cards)"]
    D --> G["Ollama qwen2.5:7b + Sohbet Geçmişi + Output Verifier"]
    E --> G
    G --> B
    F --> B
```

### Temel Parçalar

1. **Ortak NLU Modelleri (`model.py`, `bpe_tokenizer.py`, `representation_model.py`):**
   - **NAACL 2018 Slot-Gated Bi-LSTM:** Literatür temeli (Goo vd., 2018), kelime düzeyinde 226.651 parametre.
   - **Sıfırdan PyTorch Transformer Block + BPE:** 4 başlıklı Multi-Head Self-Attention, sinüzoidal konum kodlaması, 2 katmanlı Pre-LN + GELU FFN ve sıfırdan yazılmış 480 alt-kelimelik BPE tokenleştirici (379.675 parametre).
   - **Representation Model:** Karakter (`char_wb` 3-5 n-gram) ve kelime TF-IDF + 128 boyutlu SVD gömmeleri ile niyet sınıflandırma, BIO etiketleme ve kapsam dışı (OOD) sorgu tespiti.
2. **Canlı Telemetri Analizi (`cloud_data_loader.py`, `telemetry_analytics.py`):**
   - Google Drive klasöründen canlı JSON çekme ve önbellekleme (`cloud_cache.json`).
   - Aynı maçtaki 1 Hunter + 3 Runner dosyalarını zaman damgası ve süreye göre birleştirme (**154 ham dosya -> 102 benzersiz maç**).
   - K-Means ile 2B harita ölüm yoğunluk bölgeleri (hotspots) ve Random Forest ile maç sonucu özellik önemi analizi (5-Fold CV: **%84,4**).
3. **Yerel RAG, Tool-First ve Çıktı Doğrulama (`rag_engine.py`, `local_llm.py`, `chat.py`):**
   - Sayısal sorularda önce kesin Python telemetri aracı çalışır.
   - Açık uçlu mekanik/tasarım sorularında yerel Ollama (`qwen2.5:7b` veya `qwen2.5:3b`) son sohbet geçmişi ve Top-2 RAG belgeleriyle yanıt üretir; sayısal çelişki varsa `Output Verifier` kesin araç verisini korur.
4. **Mobil API ve Native Grafikler (`api_server.py`, `visual_builder.py`):**
   - Sabit PNG göndermek yerine `bar_chart`, `table` veya `metric_cards` JSON şeması döner; `Echophobia_DevApp` sohbet ekranında doğrudan native bileşen olarak çizilir.

---

## NLU Model Karşılaştırması

466 cümlelik Türkçe veri seti (14 niyet, 6 varlık sınıfı / 13 BIO slot, %80/%20 katmanlı ayrım) ve eğitimde hiç yer almayan 24 soruluk bağımsız stres testi sonuçları:

| Model | Parametre | Val Acc | Val Macro-F1 | Entity Slot-F1 | Joint Frame | Unseen Stres Acc | Unseen Frame | Süre (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Bi-LSTM (NAACL 2018)** (Kelime düzeyi) | 226.651 | **%85,11** | **%83,85** | **%94,12** | **%78,72** | %66,67 | %54,17 | **0,28** |
| **2. Transformer Block + BPE** (Sıfırdan PyTorch) | 379.675 | %84,04 | %81,58 | %89,16 | %70,21 | %83,33 | %54,17 | 0,81 |
| **3. Representation Model** (Char/Word TF-IDF + SVD) | Linear+SVD | **%85,11** | %83,05 | %93,90 | %77,66 | **%100,00** | **%70,83** | 34,23 |

Küçük veri setinde Bi-LSTM doğrulama setinde iyi performans vermesine rağmen Türkçe çekim ekleri ve yeni kalıplar içeren görülmemiş sorularda `<UNK>` kaybı yüzünden %66,67'ye düşmüştür. Canlı sistemde bu nedenle BPE destekli Transformer (%45) ve Representation (%55) modelleri hibrit kullanılmaktadır.

![3 Model Karşılaştırması](results/model_comparison.png)
![Transformer Self-Attention Haritası](results/self_attention_heatmap.png)

---

## Canlı Telemetri Özeti (102 Benzersiz Maç)

- **Kazanma Oranı:** Hunter **%78,4** (80 maç), Runner **%21,6** (22 maç)
- **Maç Süresi:** Ortalama **4,12 dk** (Medyan 4,24 dk; Hunter zaferi 4,00 dk, Runner zaferi 4,53 dk)
- **Düşürülme ve Kurtarma:** 263 düşürülme (2,58/maç, ilk düşürme ortalama 100,2 sn), 83 kurtarma girişiminden 42 başarı (**%50,6**)
- **Batarya ve Sunak:** 84 Runner loglu maçta 147 batarya toplama, 97 sunak teslimi (%66,0 dönüşüm, minigame tamamlama **%80,8**)
- **Ölüm Bölgeleri (K-Means):** `#1 Güney-Doğu (Zemin Kat)` tek başına 81 ölüm (**%30,8**) ile haritadaki en yoğun darboğazdır.
- **Random Forest (5-Fold Acc: %84,4):** Maç sonucunu en çok etkileyen değişkenler Toplam Düşürülme (%37,1), Maç Süresi (%19,9), İlk Düşürülme Süresi (%14,4) ve Sunak Teslimi (%9,7).

![Construction Haritası Ölüm Isı Haritası ve K-Means Bölgeleri](results/telemetry_heatmap_hotspots.png)
![Erken Oyun Dinamikleri ve Random Forest Özellik Önemi](results/telemetry_early_game_snowball.png)

---

## Kurulum ve Çalıştırma

### 1. Python Paketleri
```powershell
git clone https://github.com/KeremTancan/Echophobia_AI_Copilot.git
cd Echophobia_AI_Copilot
pip install -r requirements.txt
```

### 2. Yerel Dil Modeli (Ollama)
Üretken sohbet katmanı için [Ollama](https://ollama.com) kurup aşağıdaki modeli indirin (Ollama kapalıysa sistem kural/araç tabanlı modda yine çalışmaya devam eder):
```powershell
ollama pull qwen2.5:7b
# Daha hafif bir seçenek için: ollama pull qwen2.5:3b
```

### 3. Sık Kullanılan Komutlar
```powershell
# Mobil uygulama (Echophobia_DevApp) için yerel REST API sunucusunu başlat (port 8000)
py api_server.py

# Terminalden canlı sohbet (/debug, /guncelle, /temizle komutlarını destekler)
py chat.py

# Veri setini yeniden üret ve 3 model karşılaştırmasını çalıştır
py build_dataset.py
py benchmark_models.py

# Telemetri grafiklerini ve özet JSON dosyasını güncelle
py telemetry_analytics.py

# API uç noktalarını otomatik test et
py test_api.py
```

---

## REST API Uç Noktaları (`api_server.py`)

| Metod | Yol | Açıklama |
| :---: | :--- | :--- |
| `GET` | `/api/health` | Sunucu durumu, aktif Ollama modeli, NLU durumu ve analiz edilen maç sayısı |
| `GET` | `/api/stats` | Canlı telemetri istatistikleri (`?coords=1` ile ham 3B koordinatlar) |
| `POST` | `/api/chat` | `{"message": "..."}` alır; `reply`, `visual` ve `meta` (XAI) alanlarını döner |
| `POST` | `/api/sync` | Google Drive'dan güncel oturumları indirip RAG indeksini yeniler |
| `POST` | `/api/reset` | Aktif sohbet geçmişini sıfırlar |

Örnek `POST /api/chat` yanıtı:
```json
{
  "reply": "Runner logu bulunan 84 maçtan tam 5 tanesinde (%6.0) sunağa 4/5 batarya takılmıştır.",
  "visual": {
    "type": "bar_chart",
    "title": "Maç Başına Sunak Batarya Teslim Dağılımı",
    "items": [
      { "label": "0/5", "value": 42 },
      { "label": "4/5", "value": 5 },
      { "label": "5/5", "value": 3 }
    ]
  },
  "meta": {
    "intent": "query_items_objectives",
    "confidence": 0.91,
    "mode": "tool_first_verified"
  }
}
```

---

## Dosya Yapısı

| Dosya / Klasör | Açıklama |
| :--- | :--- |
| `nlp_utils.py` | Türkçe duyarlı küçük harf dönüşümü ve metin temizleme |
| `bpe_tokenizer.py` | Sıfırdan BPE alt-kelime tokenleştirici ve BIO etiket hizalama |
| `build_dataset.py` | 14 niyet, 13 BIO slot veri seti (`dataset.json`) ve 24 stres testi (`unseen_test.json`) |
| `model.py` | `SlotGatedJointModel` (Bi-LSTM) ve `TransformerJointNLU` (PyTorch Transformer Block) |
| `representation_model.py` | Alt-kelime TF-IDF + 128D SVD gömme sınıflandırıcısı |
| `benchmark_models.py` | 3 modelin kıyaslanması, ağırlık kaydı ve 4 değerlendirme grafiği |
| `hybrid_nlu.py` | Transformer + Representation birleşik NLU ve Self-Attention XAI çıkarımı |
| `cloud_data_loader.py` | Google Drive senkronizasyonu, maç tekilleştirme, K-Means ve Random Forest |
| `telemetry_analytics.py` | Telemetri grafikleri ve `results/telemetry_summary.json` üretimi |
| `rag_engine.py` | Oyun mekanikleri ve canlı telemetri için yerel anlamsal arama motoru |
| `local_llm.py` | Ollama istemcisi, sohbet hafızası ve sayısal `Output Verification` kontrolü |
| `visual_builder.py` | `bar_chart`, `table` ve `metric_cards` JSON üreticisi |
| `chat.py` | Sohbet motoru ve terminal arayüzü |
| `api_server.py` | Mobil uygulama için yerel çok iş parçacıklı HTTP REST API sunucusu |
| `results/` | Benchmark ve telemetri çıktıları (JSON ve 7 adet PNG grafik) |
| `Literature Reseach/` | Proje literatür taraması PDF makaleleri ve karşılaştırma tablosu |
| `ECHOPHOBIA_DERIN_OGRENME_SONUC_RAPORU.pdf` | TÜBİTAK 2209-A formatında dönem sonu proje sonuç raporu |
