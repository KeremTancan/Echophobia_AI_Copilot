# Echophobia AI Balance Copilot

Unity ile geliştirdiğim 1 Avcı (Hunter) - 3 Kaçan (Runner) yapısındaki asimetrik korku oyunu **Echophobia** için hazırladığım yerel derin öğrenme tabanlı oyun dengeleme ve canlı telemetri analiz asistanı.

Sistem dışarıdan ücretli bulut dil modeli API'si (OpenAI, Gemini vb.) kullanmadan tamamen yerel bilgisayarda çalışır. Google Drive'a akan maç kayıtlarını canlı olarak çeker, çok oyunculu oturumları tekilleştirir ve geliştiricinin doğal Türkçe sorularına sayısal doğruluğu koruyarak yanıt, tablo ve grafik üretir.

- **Proje Sonuç Raporu (TÜBİTAK 2209-A Formatı):** [ECHOPHOBIA_DERIN_OGRENME_SONUC_RAPORU.pdf](ECHOPHOBIA_DERIN_OGRENME_SONUC_RAPORU.pdf)
- **Mobil Geliştirici Uygulaması:** [KeremTancan/Echophobia_DevApp](https://github.com/KeremTancan/Echophobia_DevApp)

---

## Sistem Akışı

```mermaid
flowchart LR
    M["Mobil Uygulama (Echophobia_DevApp) / CLI"] --> API["Yerel REST API (api_server.py)"]
    API --> NLU["Hibrit NLU (Transformer + BPE + Temsil)"]
    NLU --> TOOL["Telemetri Aracı (Drive -> 102 Maç, K-Means, RF)"]
    NLU --> RAG["Yerel RAG (Oyun Mekaniği + Canlı Özet)"]
    TOOL --> VIS["Yapılandırılmış Grafik JSON (bar_chart / table / metric_cards)"]
    TOOL --> LLM["Yerel Ollama LLM (qwen2.5:7b) + Output Verifier"]
    RAG --> LLM
    LLM --> API
    VIS --> API
```

### Neler Var?
- **Sıfırdan PyTorch NLU Modelleri (`model.py`, `bpe_tokenizer.py`):**
  - *Slot-Gated Bi-LSTM (NAACL 2018):* 2 katmanlı çift yönlü LSTM, niyet dikkati ve yuva geçidi (226,6K parametre, kelime düzeyi).
  - *Transformer Bloğu + BPE:* 480 alt-kelimelik sıfırdan BPE tokenizer, Sinusoidal Positional Encoding, 4 başlıklı Multi-Head Self-Attention ve 2 Pre-LayerNorm + GELU FFN bloğu (379,7K parametre).
  - *Alt-Kelime Temsil Modeli (`representation_model.py`):* Karakter (`char_wb` 3-5) ve kelime (1-2) TF-IDF + 128 boyutlu SVD gömmeleri, kapsam dışı (OOD) sorgu kontrolü.
- **Canlı Telemetri ve Analitik (`cloud_data_loader.py`, `telemetry_analytics.py`):**
  - Google Drive canlı senkronizasyonu ve çok oyunculu maç/olay tekilleştirme (**154 ham dosya -> 102 benzersiz maç**).
  - K-Means ile 2B mekânsal ölüm bölgeleri (hotspots) ve ısı haritası.
  - Random Forest ile maç sonucu tahmini (5-katlı çapraz doğrulama: **%84,4**).
- **Yerel RAG, Tool-First ve Output Verification (`rag_engine.py`, `local_llm.py`, `chat.py`):**
  - Kesin sayısal sorgular doğrudan deterministik Python telemetri aracından gelir; açık uçlu sohbet ve tasarım sorularında yerel Ollama (`qwen2.5:7b`) sohbet hafızasıyla yanıt üretir ve sayısal tutarlılık denetlenir.
- **Mobil REST API ve Etkileşimli Görseller (`api_server.py`, `visual_builder.py`):**
  - `Echophobia_DevApp` sohbet ekranına PNG yerine doğrudan çizilebilir `bar_chart`, `table` ve `metric_cards` JSON verisi ile XAI (dikkat ve niyet güveni) bilgisi döner.

---

## NLU Model Karşılaştırması

14 niyet, 6 varlık sınıfı (13 BIO etiketi), 466 katmanlı Türkçe örnek (%80 eğitim / %20 doğrulama) ve eğitimde hiç yer almayan 24 günlük Türkçe stres cümlesi üzerindeki sonuçlar:

| Model Mimarisi | Parametre | Val Acc | Val Macro-F1 | Entity Slot-F1 | Joint Frame | Unseen Stres Acc | Süre (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1. Bi-LSTM (NAACL 2018, kelime düzeyi) | 226.651 | **%85,11** | **%83,85** | **%94,12** | **%78,72** | %66,67 | **0,28** |
| 2. Transformer Block + BPE (Sıfırdan PyTorch) | 379.675 | %84,04 | %81,58 | %89,16 | %70,21 | %83,33 (+16,7) | 0,81 |
| 3. Representation Embeddings (Char/Word + SVD) | Linear+SVD | **%85,11** | %83,05 | %93,90 | %77,66 | **%100,00** | 34,23 |

![3 Model Karşılaştırması](results/model_comparison.png)

![Transformer Self-Attention Haritası](results/self_attention_heatmap.png)

---

## Canlı Telemetri Özeti (102 Benzersiz Maç)

- **Kazanma Oranı:** Hunter **%78,4** (80 maç), Runner **%21,6** (22 maç).
- **Ortalama Maç Süresi:** **4,12 dk** (Hunter zaferi: 4,00 dk, Runner zaferi: 4,53 dk).
- **Düşürülme ve Kurtarma:** 263 düşürülme (maç başı 2,58; ilk düşürme ort. 100,2 sn), 83 kurtarma girişiminden 42 başarı (**%50,6**).
- **Batarya ve Sunak:** 84 Runner loglu maçın %70,2'sinde (59 maç, 147 adet) batarya toplandı; %50,0'ında (42 maç, 97 adet) sunağa takıldı (%66,0 dönüşüm, %80,8 minigame tamamlama).
- **Ölüm Bölgeleri (K-Means):** `#1 Güney-Doğu (Zemin Kat)` 81 ölüm (**%30,8**) ile ana darboğaz.
- **Random Forest Maç Tahmini:** 5-Fold doğruluk **%84,4** (en belirleyici özellikler: Toplam Düşürülme %37,1, Maç Süresi %19,9, İlk Düşürülme %14,4, Sunak Teslimi %9,7).

![Mekânsal Ölüm Isı Haritası](results/telemetry_heatmap_hotspots.png)

![Erken Oyun ve Random Forest Analizi](results/telemetry_early_game_snowball.png)

---

## Kurulum ve Çalıştırma

### 1. Python Paketleri
```powershell
pip install -r requirements.txt
```

### 2. Yerel Dil Modeli (Ollama)
Üretken sohbet modu için [Ollama](https://ollama.com) kurup aşağıdaki modellerden birini indirin:
```powershell
ollama pull qwen2.5:7b
# Daha düşük RAM veya hızlı test için:
# ollama pull qwen2.5:3b
```

### 3. Çalıştırma
```powershell
# Mobil uygulama (Echophobia_DevApp) için yerel REST API sunucusunu başlat
py api_server.py

# Terminalden canlı sohbet (/debug, /guncelle, /temizle)
py chat.py

# Veri kümesini üretip 3 modelin kıyaslamasını ve grafikleri yeniden çalıştır
py build_dataset.py
py benchmark_models.py

# Telemetri analiz grafiklerini güncelle
py telemetry_analytics.py

# API ve görsel JSON şema testlerini çalıştır
py test_api.py
```

---

## REST API Uç Noktaları (`api_server.py`)

| Metod | Yol | Açıklama |
| :---: | :--- | :--- |
| `GET` | `/api/health` | Sunucu durumu, aktif Ollama modeli, NLU bilgisi ve canlı maç sayısı |
| `GET` | `/api/stats` | Canlı telemetri özeti (`?coords=1` ile ham 3B koordinatlar dahil) |
| `POST` | `/api/chat` | `{"message": "..."}` alır; `reply`, `visual` ve `meta` (XAI) döner |
| `POST` | `/api/sync` | Google Drive'dan yeni maç oturumlarını çeker ve RAG indeksini yeniler |
| `POST` | `/api/reset` | Sohbet hafızasını sıfırlar |

---

## Dosya Yapısı

| Dosya | Açıklama |
| :--- | :--- |
| `nlp_utils.py` | Türkçe metin normalizasyonu ve kelime kök eşleme |
| `bpe_tokenizer.py` | Sıfırdan Byte-Pair Encoding (BPE) alt-kelime tokenizer ve BIO hizalama |
| `build_dataset.py` | 14 niyet, 13 BIO slot veri kümesi (`dataset.json`) ve 24 stres testi (`unseen_test.json`) |
| `model.py` | `SlotGatedJointModel` (Bi-LSTM, NAACL 2018) ve `TransformerJointNLU` (PyTorch Transformer Block) |
| `representation_model.py` | Alt-kelime TF-IDF + 128D SVD gömme sınıflandırıcısı |
| `benchmark_models.py` | Üç modelin aynı bölünmede kıyaslanması ve 4 NLU grafiğinin üretimi |
| `hybrid_nlu.py` | Transformer + Temsil birleşik NLU ve Self-Attention XAI motoru |
| `cloud_data_loader.py` | Google Drive canlı senkronizasyon, tekilleştirme, K-Means hotspots ve Random Forest |
| `telemetry_analytics.py` | 3 telemetri grafiği ve `telemetry_summary.json` üretimi |
| `rag_engine.py` | Oyun mekanikleri ve canlı telemetri için yerel RAG arama motoru |
| `local_llm.py` | Yerel Ollama istemcisi, sohbet hafızası ve Output Verification |
| `visual_builder.py` | `bar_chart`, `table`, `metric_cards` JSON üreticisi ve terminal çizeri |
| `chat.py` | Uçtan uca sohbet motoru ve terminal arayüzü |
| `api_server.py` | Mobil uygulama için yerel çok iş parçacıklı REST API |
| `results/` | Eğitim eğrileri, karışıklık matrisi, Self-Attention ve telemetri grafikleri |
| `Literature Reseach/` | Akademik PDF kaynakları ve `LITERATUR_KARSILASTIRMA_TABLOSU.xlsx` |
| `ECHOPHOBIA_DERIN_OGRENME_SONUC_RAPORU.pdf` | TÜBİTAK 2209-A formatında dönem sonu proje sonuç raporu |
