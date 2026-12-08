"""
Temsil Tabanlı Metin Gömme Modeli (Representation Model — Text Embeddings)
--------------------------------------------------------------------------
Hands-On Large Language Models (Bölüm 2: Text Embeddings & Bölüm 4: Text Classification
with Representation Models) paralelinde geliştirilmiştir.

Neden Bu Model?
- Kapalı kelime sözlüğü (<UNK>) sorununu aşmak için Karakter-Alt-Kelime (char_wb 3-5 n-gram)
  + Kelime (1-2 n-gram) birleşik temsilini kullanır.
- Türkçe eklemeli yapıda eğitimde hiç görülmemiş çekimleri (örn. 'nerfliyelim', 'avcılarımız',
  'revivelanmış') alt-parça benzerliği üzerinden doğru anlam vektörüne haritalar.
- Yoğun (Dense) L2-normalize metin vektörleri (SVD Semantic Embeddings) üzerinden:
    1. Niyet Sınıflandırması (Intent Classification)
    2. Bağlam Pencereli BIO Varlık Etiketleme (Context-Window Slot Tagging)
    3. Kosinüs Benzerliği ile Kapsam Dışı (OOD) Sorgu Tespiti (Semantic Similarity)
"""

import pickle
import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
from sklearn.linear_model import LogisticRegression
from nlp_utils import clean_words


class RepresentationNLUModel:
    def __init__(self, embed_dim=128):
        self.embed_dim = embed_dim

        # 1. Cümle Temsili (Char Subword + Word TF-IDF)
        self.char_vec = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            min_df=1,
            sublinear_tf=True,
        )
        self.word_vec = TfidfVectorizer(
            analyzer="word",
            ngram_range=(1, 2),
            min_df=1,
            sublinear_tf=True,
        )
        self.svd = TruncatedSVD(n_components=embed_dim, random_state=42)
        self.intent_clf = LogisticRegression(C=6.0, max_iter=1000, class_weight="balanced")

        # 2. Token-Düzeyi Bağlam Pencereli Slot Etiketleyici (BIO Tagging)
        self.slot_char_vec = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(2, 4),
            min_df=1,
        )
        self.slot_ctx_vec = TfidfVectorizer(
            analyzer="word",
            token_pattern=r"[^\s]+",
            min_df=1,
        )
        self.slot_clf = LogisticRegression(C=8.0, max_iter=1000)

        # Semantik Arama / OOD için eğitim gömme matrisi
        self.train_embeddings = None
        self.train_texts = None
        self.train_intents = None

    def _build_text_features(self, texts, fit=False):
        cleaned = [" ".join(clean_words(t)) for t in texts]
        if fit:
            x_char = self.char_vec.fit_transform(cleaned)
            x_word = self.word_vec.fit_transform(cleaned)
        else:
            x_char = self.char_vec.transform(cleaned)
            x_word = self.word_vec.transform(cleaned)
        return hstack([x_char, x_word]).tocsr()

    def _extract_token_context_strings(self, words_list):
        """Her kelime için [kendisi] ve [önceki/sonraki bağlam] özelliklerini üretir."""
        tok_surfaces = []
        tok_contexts = []
        for words in words_list:
            n = len(words)
            for i, w in enumerate(words):
                prev_w = words[i - 1] if i > 0 else "<BOS>"
                next_w = words[i + 1] if i < n - 1 else "<EOS>"
                tok_surfaces.append(w)
                tok_contexts.append(f"W={w} P={prev_w} N={next_w} PW={prev_w}_{w} WN={w}_{next_w}")
        return tok_surfaces, tok_contexts

    def fit(self, examples):
        """
        examples: [{"text": ..., "words": [...], "intent": ..., "slots": [...]}, ...]
        """
        texts = [ex["text"] for ex in examples]
        intents = [ex["intent"] for ex in examples]
        words_list = [ex["words"] for ex in examples]
        flat_slots = [s for ex in examples for s in ex["slots"]]

        # 1. Cümle düzeyinde TF-IDF + Yoğun Anlamsal Gömme (Dense Embeddings)
        x_sparse = self._build_text_features(texts, fit=True)
        n_comp = min(self.embed_dim, x_sparse.shape[0] - 1, x_sparse.shape[1] - 1)
        self.svd = TruncatedSVD(n_components=max(16, n_comp), random_state=42)
        dense_emb = normalize(self.svd.fit_transform(x_sparse))

        self.train_embeddings = dense_emb
        self.train_texts = texts
        self.train_intents = intents

        # Niyet sınıflandırmasını hem seyrek alt-kelime hem yoğun gömme üzerinden eğit
        self.intent_clf.fit(x_sparse, intents)

        # 2. Token düzeyinde BIO Slot sınıflandırıcısı
        tok_surfaces, tok_contexts = self._extract_token_context_strings(words_list)
        xs_char = self.slot_char_vec.fit_transform(tok_surfaces)
        xs_ctx = self.slot_ctx_vec.fit_transform(tok_contexts)
        xs_all = hstack([xs_char, xs_ctx]).tocsr()
        self.slot_clf.fit(xs_all, flat_slots)
        return self

    def encode_dense(self, texts):
        """Metinleri L2-normalize yoğun vektörlere (Text Embeddings) dönüştürür."""
        x_sparse = self._build_text_features(texts, fit=False)
        return normalize(self.svd.transform(x_sparse))

    def semantic_similarity(self, text):
        """
        Girilen cümlenin eğitim uzayındaki en yakın örnekle Kosinüs Benzerliğini (0..1)
        ve en yakın eğitim cümlesini döner (Semantic Search / OOD Tespiti).
        """
        q_emb = self.encode_dense([text])  # (1, D)
        sims = (self.train_embeddings @ q_emb.T).squeeze(-1)
        best_idx = int(np.argmax(sims))
        return float(sims[best_idx]), self.train_texts[best_idx], self.train_intents[best_idx]

    def predict_one(self, text):
        """Tek bir metin için niyet, güven skoru, BIO slotları ve semantik benzerlik döner."""
        words = clean_words(text)
        if not words:
            return "greeting", 1.0, [], 1.0

        x_sparse = self._build_text_features([text], fit=False)
        probs = self.intent_clf.predict_proba(x_sparse)[0]
        best_i = int(np.argmax(probs))
        pred_intent = self.intent_clf.classes_[best_i]
        confidence = float(probs[best_i])

        tok_surfaces, tok_contexts = self._extract_token_context_strings([words])
        xs_char = self.slot_char_vec.transform(tok_surfaces)
        xs_ctx = self.slot_ctx_vec.transform(tok_contexts)
        pred_slots = self.slot_clf.predict(hstack([xs_char, xs_ctx]).tocsr()).tolist()

        sim_score, _, _ = self.semantic_similarity(text)
        return pred_intent, confidence, pred_slots, sim_score

    def predict_batch(self, examples):
        pred_intents = []
        pred_slots_list = []
        for ex in examples:
            intent, _, slots, _ = self.predict_one(ex["text"])
            pred_intents.append(intent)
            pred_slots_list.append(slots)
        return pred_intents, pred_slots_list

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path):
        with open(path, "rb") as f:
            return pickle.load(f)
