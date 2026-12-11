# Echophobia AI Balance Copilot

**Derin Öğrenme Tabanlı Oyun Dengeleme, Canlı Telemetri Analizi ve Yerel RAG/LLM Asistanı**

Echophobia (1v3 asimetrik çok oyunculu korku oyunu) için **hiçbir dış/ücretli bulut LLM API'si (OpenAI, Gemini vb.) kullanmadan**, tamamen yerel çalışan **PyTorch Transformer Block + BPE Subword Tokenizer + Representation Embeddings + Yerel RAG + Ollama Quantized LLM** mimarisiyle geliştirilmiş görev-odaklı oyun tasarımı asistanıdır.

---

## Sistem Mimarisi

```mermaid
flowchart LR
    M["Mobil Uygulama (Echophobia_DevApp) / CLI"] --> API["Yerel REST API (api_server.py)"]
    API --> NLU["Hibrit NLU (Transformer Block + BPE + Representation)"]
    NLU --> TOOL["Telemetri Aracı (Drive -> 102 Maç + K-Means + RF)"]
    NLU --> RAG["Yerel RAG Motoru (Oyun Mekaniği + Canlı Veri)"]
    TOOL --> VIS["Structured UI (bar_chart / table / metric_cards)"]
    TOOL --> LLM["Yerel Quantized LLM + Hafıza + Output Verifier"]
    RAG --> LLM
    LLM --> API
    VIS --> API
```

### Temel Bileşenler & Ders/Literatür Uyumu
- **Sıfırdan PyTorch NLU Mimarileri (`model.py`, `bpe_tokenizer.py`):**
  - *Baseline (NAACL 2018 — Goo et al.):* `SlotGatedJointModel` (2 Katmanlı Bi-LSTM + Intent Attention + Slot Gate).
  - *Modern Mimari (Hands-On LLMs Bölüm 2 & 3):* `TransformerJointNLU` (Sinusoidal Positional Encoding + 4 Başlıklı Multi-Head Self-Attention + Pre-LayerNorm + GELU FFN + BPE Alt-Kelime Tokenizer).
  - *Temsil Modeli (Hands-On LLMs Bölüm 4):* `RepresentationNLUModel` (`char_wb` 3–5 n-gram + 128D SVD Dense Embeddings + Kosinüs Benzerliği).
- **Canlı Bulut Telemetri & Analitik (`cloud_data_loader.py`, `telemetry_analytics.py`):**
  - Google Drive canlı senkronizasyonu ve çok oyunculu maç/olay tekilleştirme (**154 ham dosya $\rightarrow$ 102 benzersiz maç**).
  - **K-Means Mekânsal Ölüm Bölgeleri / Isı Haritası** (*Gagné et al., 2011; Balance & Flow Maps*).
  - **Random Forest Erken Oyun & Maç Sonucu Tahmini** (*Machairidis, 2021* — 5-Fold CV Doğruluğu: **%84.4**).
  - **GDPR / Veri Gizliliği** (*Xynogalas & Leiser, 2024* — yalnızca açık rıza `EnableAITelemetry == 1` ile anonim toplama).
- **Yerel RAG, Tool Calling & Output Verification (`rag_engine.py`, `local_llm.py`, `chat.py`):**
  - **Tool-First** yönlendirme ve **Output Verification** ile sayısal halüsinasyon engelleme.
  - Yerel Ollama (`qwen2.5:7b` / `qwen2.5:3b`) üzerinde 4-bit nicemlenmiş (Quantized) üretim ve kayan pencereli sohbet hafızası.
- **Mobil Uygulama REST API & Etkileşimli Görseller (`api_server.py`, `visual_builder.py`):**
  - React Native / Expo (`Echophobia_DevApp`) sohbet ekranına PNG yerine doğrudan çizilebilir `bar_chart`, `table` ve `metric_cards` JSON verisi ile XAI (*Explainable AI*) izleme verisi döner.

---

## 3-Model NLU Karşılaştırma Sonuçları

14 Niyet, 13 BIO Slot (6 anlamsal varlık sınıfı: `ROLE`, `MAP`, `ABILITY`, `ITEM`, `OBJECTIVE`, `METRIC`), 466 örnek (%80/%20 katmanlı bölünme) ve eğitimde **hiç görülmemiş 24 doğal Türkçe stres testi** üzerinde:

| Model Mimarisi | Parametre | Val Acc | Val Macro-F1 | Entity Slot-F1 | Joint Frame Acc | **Unseen Stres Acc** | Hız (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Bi-LSTM (NAACL 2018)** *(Word-level)* | 226.6K | **%85.11** | **%83.85** | **%94.12** | **%78.72** | %66.67 | **0.28** |
| **2. Transformer Block + BPE** *(Sıfırdan PyTorch)* | 379.7K | %84.04 | %81.58 | %89.16 | %70.21 | %83.33 *(+16.7)* | 0.81 |
| **3. Representation Embeddings** *(Subword/Char)* | Linear+SVD | **%85.11** | %83.05 | %93.90 | %77.66 | **%100.00** | 34.23 |

![3 Model Karşılaştırması](results/model_comparison.png)
![Transformer Self-Attention Haritası](results/self_attention_heatmap.png)

---

## Canlı Telemetri Bulguları (102 Benzersiz Maç)

- **Kazanma Oranı:** Hunter **%78.4** (80 maç) vs Runner **%21.6** (22 maç) — ideal asimetrik denge bandının (%50–%55) üzerinde.
- **Ortalama Maç Süresi:** **4.12 dk** (Hunter zaferi: 4.00 dk, Runner zaferi: 4.53 dk).
- **Düşürülme & Kurtarma:** 263 düşürülme (maç başı 2.58), ortalama ilk düşürülme **100.2 sn**; 83 kurtarma girişiminin yalnızca 42'si tamamlandı (**%50.6**).
- **Batarya & Sunak:** 84 Runner loglu maçın **%70.2**'sinde (59 maç, 147 adet) batarya bulunmuş, **%50.0**'ında (42 maç, 97 adet) sunağa takılabilmiştir (**%66.0** dönüşüm; minigame tamamlama **%80.8**).
- **Ölüm Bölgeleri (K-Means Hotspots):** `#1 Güney-Doğu (Zemin Kat)` tek başına **81 ölüm (%30.8)** ile ana darboğazdır.
- **Random Forest Maç Tahmini:** 5-Fold Doğruluk **%84.4** (En etkili özellikler: Toplam Düşürülme `%37.1`, Maç Süresi `%19.9`, İlk Düşürülme Süresi `%14.4`, Sunak Teslimi `%9.7`).

![Mekânsal Ölüm Isı Haritası](results/telemetry_heatmap_hotspots.png)
![Erken Oyun ve Random Forest Analizi](results/telemetry_early_game_snowball.png)

---

## Kurulum ve Çalıştırma

### 1. Python Bağımlılıkları
```powershell
pip install -r requirements.txt
```

### 2. Yerel Quantized LLM (Ollama — İsteğe Bağlı Üretken Mod)
[Ollama](https://ollama.com) kurulduktan sonra önerilen Türkçe destekli 4-bit sıkıştırılmış modeli indirin:
```powershell
ollama pull qwen2.5:7b
# (Daha düşük RAM/hızlı test için: ollama pull qwen2.5:3b)
```

### 3. Çalıştırma Komutları
```powershell
# 1) Mobil uygulama (Echophobia_DevApp) için yerel REST API sunucusunu başlat
py api_server.py

# 2) Terminal üzerinden grafik/tablo destekli canlı sohbet (/debug, /guncelle, /temizle)
py chat.py

# 3) Veri setini yeniden oluştur ve 3-model akademik benchmark + grafikleri çalıştır
py build_dataset.py
py benchmark_models.py

# 4) Telemetri ısı haritası ve Random Forest grafiklerini güncelle
py telemetry_analytics.py

# 5) Otomatik API & şema testlerini çalıştır
py test_api.py
```

---

## Mobil REST API Uç Noktaları (`api_server.py`)

| Metod | Uç Nokta | Açıklama |
| :---: | :--- | :--- |
| `GET` | `/api/health` | Sunucu durumu, aktif Ollama modeli, NLU mimarisi ve canlı maç sayısı |
| `GET` | `/api/stats` | Canlı telemetri özeti (`?coords=1` ile ham 3B koordinatlar dahil) |
| `POST` | `/api/chat` | `{"message": "..."}` alır; `reply`, `visual` (`bar_chart`/`table`/`metric_cards`) ve `meta` (XAI) döner |
| `POST` | `/api/sync` | Google Drive'dan yeni maç oturumlarını çeker ve RAG indeksini yeniler |
| `POST` | `/api/reset` | Sohbet hafızasını (Conversation Memory) sıfırlar |

---

## Proje Dosya Yapısı

| Dosya | Görev |
| :--- | :--- |
| `nlp_utils.py` | Türkçe metin normalizasyonu ve alan kök eşleme |
| `bpe_tokenizer.py` | Sıfırdan Byte-Pair Encoding (BPE) alt-kelime tokenizer + BIO hizalama |
| `build_dataset.py` | 14 niyet, 13 BIO slot veri seti (`dataset.json`) ve 24 görülmemiş stres testi (`unseen_test.json`) |
| `model.py` | `SlotGatedJointModel` (Bi-LSTM, NAACL 2018) ve `TransformerJointNLU` (PyTorch Transformer Block) |
| `representation_model.py` | Alt-kelime TF-IDF + 128D SVD yoğun gömme sınıflandırıcısı |
| `benchmark_models.py` | 3 modelin kıyaslanması, ağırlık kaydı ve 4 akademik grafik üretimi |
| `hybrid_nlu.py` | Transformer + Representation birleşik NLU ve Self-Attention XAI motoru |
| `cloud_data_loader.py` | Google Drive canlı senkronizasyon, tekilleştirme, K-Means hotspots ve Random Forest |
| `telemetry_analytics.py` | 3 telemetri analitik grafiği ve `telemetry_summary.json` üretimi |
| `rag_engine.py` | Oyun mekanikleri + canlı telemetri yerel RAG anlamsal arama motoru |
| `local_llm.py` | Yerel Ollama Quantized LLM istemcisi, hafıza ve Output Verification |
| `visual_builder.py` | `bar_chart`, `table`, `metric_cards` JSON üreticisi ve terminal çizeri |
| `chat.py` | Uçtan uca sohbet motoru ve interaktif CLI |
| `api_server.py` | Mobil uygulama (`Echophobia_DevApp`) için yerel çok iş parçacıklı REST API |
| `Literature Reseach/` | 13 akademik PDF makale ve `LITERATUR_KARSILASTIRMA_TABLOSU.xlsx` |
