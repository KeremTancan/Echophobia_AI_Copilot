"""
Echophobia AI Copilot — Hibrit NLU Motoru (Hybrid NLU Engine)
-------------------------------------------------------------
Hands-On Large Language Models (Bölüm 2, 3, 4) doğrultusunda iki güçlü
mimarinin ensemble (birleşik) karar mekanizmasını çalıştırır:

  1. Sıfırdan PyTorch Transformer Block + BPE Subword Tokenizer (checkpoint_transformer.pt)
     - Bağlamsal Multi-Head Self-Attention + Slot-Gated BIO etiketleme
     - Açıklanabilir Yapay Zeka (XAI): En yüksek dikkat alan alt-kelimeleri raporlar.
  2. Representation Embeddings Model (checkpoint_representation.pkl)
     - Karakter alt-kelime (3-5 n-gram) + SVD yoğun vektör temsili
     - Görülmemiş Türkçe çekim eklerinde yüksek genelleme (%100 Unseen Stress Test)
     - Kosinüs Benzerliği (Cosine Similarity) ile Kapsam Dışı (OOD) sorgu tespiti.
"""

import os
import json
import torch
from model import TransformerJointNLU
from bpe_tokenizer import SimpleBPETokenizer
from representation_model import RepresentationNLUModel
from nlp_utils import clean_words

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


class HybridNLUEngine:
    def __init__(
        self,
        transformer_ckpt=None,
        representation_ckpt=None,
        w_transformer=0.45,
        w_representation=0.55,
    ):
        self.w_trans = w_transformer
        self.w_rep = w_representation

        if transformer_ckpt is None:
            transformer_ckpt = os.path.join(BASE_DIR, "checkpoint_transformer.pt")
        if representation_ckpt is None:
            representation_ckpt = os.path.join(BASE_DIR, "checkpoint_representation.pkl")

        # 1. Transformer Block + BPE Yükle
        ckpt = torch.load(transformer_ckpt, map_location=torch.device("cpu"))
        self.bpe = SimpleBPETokenizer.from_dict(ckpt["bpe_tokenizer"])
        self.intent2idx = ckpt["intent2idx"]
        self.idx2intent = {int(k): v for k, v in ckpt["idx2intent"].items()}
        self.idx2slot = {int(k): v for k, v in ckpt["idx2slot"].items()}
        cfg = ckpt["config"]

        self.transformer = TransformerJointNLU(
            vocab_size=cfg["vocab_size"],
            d_model=cfg["d_model"],
            num_heads=cfg["num_heads"],
            num_layers=cfg["num_layers"],
            d_ff=cfg["d_ff"],
            num_intents=cfg["num_intents"],
            num_slots=cfg["num_slots"],
            max_len=cfg["max_len"],
            dropout_p=0.0,
        )
        self.transformer.load_state_dict(ckpt["model_state_dict"])
        self.transformer.eval()

        # 2. Representation Embeddings Modeli Yükle (Platform/sklearn farkı varsa dataset.json'dan 0.3 sn'de yeniden eğit)
        self.rep_model = None
        if os.path.exists(representation_ckpt):
            try:
                self.rep_model = RepresentationNLUModel.load(representation_ckpt)
            except Exception as exc:
                print(f"[Bilgi] Representation önbelleği farklı ortamda oluşturulduğu için yeniden eğitiliyor ({exc})...")

        if self.rep_model is None:
            ds_path = os.path.join(BASE_DIR, "dataset.json")
            with open(ds_path, "r", encoding="utf-8") as f:
                ds_examples = json.load(f)["examples"]
            self.rep_model = RepresentationNLUModel(embed_dim=128).fit(ds_examples)
            try:
                self.rep_model.save(representation_ckpt)
            except Exception:
                pass

    def _extract_entities_from_bio(self, words, bio_tags):
        """
        BIO etiket dizisini (örn. B-ABILITY, I-ABILITY) yapılandırılmış varlık sözlüğüne çevirir.
        Çıktı örneği: {'ROLE': ['avcının'], 'ABILITY': ['sonic scream', 'pounce'], 'MAP': ['construction']}
        """
        entities = {}
        cur_type = None
        cur_tokens = []

        for w, tag in zip(words, bio_tags):
            if tag.startswith("B-"):
                if cur_type:
                    entities.setdefault(cur_type, []).append(" ".join(cur_tokens))
                cur_type = tag[2:]
                cur_tokens = [w]
            elif tag.startswith("I-") and cur_type == tag[2:]:
                cur_tokens.append(w)
            else:
                if cur_type:
                    entities.setdefault(cur_type, []).append(" ".join(cur_tokens))
                    cur_type = None
                    cur_tokens = []

        if cur_type:
            entities.setdefault(cur_type, []).append(" ".join(cur_tokens))

        # Tekrarları temizle
        return {k: list(dict.fromkeys(v)) for k, v in entities.items()}

    def analyze(self, text):
        """
        Cümleyi hem Transformer Block hem de Representation Model ile analiz eder.
        Dönen sözlük:
          - intent: En olası niyet (veya kapsam dışıysa 'unknown')
          - confidence: Birleşik (ensemble) güven skoru (0..1)
          - entities: 6 kategorili yapılandırılmış varlık sözlüğü
          - bio_tags: Kelime düzeyinde BIO etiketleri
          - semantic_sim: Eğitim uzayındaki en yakın cümleye kosinüs benzerliği
          - top_attended_tokens: Transformer'ın en çok dikkat ettiği alt-kelimeler
          - model_votes: İki modelin bireysel tahminleri (şeffaflık / debug için)
        """
        words = clean_words(text)
        if not words:
            return {
                "intent": "greeting",
                "confidence": 1.0,
                "entities": {},
                "bio_tags": [],
                "semantic_sim": 1.0,
                "top_attended_tokens": [],
                "model_votes": {},
            }

        # --- 1. Transformer Block + BPE Analizi ---
        enc = self.bpe.encode_with_alignment(text, max_len=36)
        real_len = int(sum(enc["attention_mask"]))
        inp = torch.tensor([enc["input_ids"]], dtype=torch.long)
        msk = torch.tensor([enc["attention_mask"]], dtype=torch.float)

        with torch.no_grad():
            i_logits, s_logits, attns = self.transformer(inp, attention_mask=msk, return_attention=True)
            t_probs = torch.softmax(i_logits, dim=-1)[0].cpu().numpy()

            raw_s_preds = s_logits[0].argmax(dim=-1).tolist()
            t_word_bio = ["O"] * len(words)
            seen_w = set()
            for tok_pos, w_idx in enumerate(enc["word_ids"]):
                if 0 <= w_idx < len(words) and w_idx not in seen_w:
                    t_word_bio[w_idx] = self.idx2slot[int(raw_s_preds[tok_pos])]
                    seen_w.add(w_idx)

            # <CLS> token'ının son Transformer bloğunda en çok dikkat ettiği alt-kelimeler
            cls_attn = attns[-1][0, :, 0, :real_len].mean(dim=0).cpu().numpy()
            tok_weights = [
                (enc["tokens"][i].replace("</w>", ""), round(float(cls_attn[i]), 3))
                for i in range(1, real_len)
            ]
            tok_weights.sort(key=lambda x: x[1], reverse=True)
            top_attended = tok_weights[:4]

        t_best_idx = int(t_probs.argmax())
        t_intent = self.idx2intent[t_best_idx]
        t_conf = float(t_probs[t_best_idx])

        # --- 2. Representation Embeddings Analizi ---
        r_intent, r_conf, r_word_bio, sem_sim = self.rep_model.predict_one(text)
        x_sparse = self.rep_model._build_text_features([text], fit=False)
        r_probs_raw = self.rep_model.intent_clf.predict_proba(x_sparse)[0]
        r_classes = list(self.rep_model.intent_clf.classes_)

        # --- 3. Ensemble Olasılık Birleştirme ---
        fused_probs = {}
        for idx, intent_name in self.idx2intent.items():
            p_t = float(t_probs[idx])
            p_r = float(r_probs_raw[r_classes.index(intent_name)]) if intent_name in r_classes else 0.0
            fused_probs[intent_name] = self.w_trans * p_t + self.w_rep * p_r

        best_intent = max(fused_probs, key=fused_probs.get)
        best_conf = float(fused_probs[best_intent])

        # BIO Slot Birleştirme: Representation yüksek Slot-F1'e sahip, Transformer boş kalanları tamamlar
        merged_bio = []
        for tb, rb in zip(t_word_bio, r_word_bio):
            if rb != "O":
                merged_bio.append(rb)
            else:
                merged_bio.append(tb)

        entities = self._extract_entities_from_bio(words, merged_bio)

        # Kapsam Dışı (OOD) Kontrolü: Semantik Kosinüs Benzerliği + Varlık Varlığı
        if best_intent in ("greeting", "farewell") and len(words) >= 3 and sem_sim < 0.45:
            is_ood = True
        else:
            is_ood = (sem_sim < 0.30 and len(entities) == 0 and best_conf < 0.60) or (
                sem_sim < 0.22 and len(entities) == 0
            )
        final_intent = "unknown" if is_ood else best_intent

        return {
            "intent": final_intent,
            "confidence": round(best_conf, 3),
            "entities": entities,
            "bio_tags": list(zip(words, merged_bio)),
            "semantic_sim": round(sem_sim, 3),
            "top_attended_tokens": top_attended,
            "model_votes": {
                "transformer_bpe": (t_intent, round(t_conf, 3)),
                "representation_emb": (r_intent, round(r_conf, 3)),
            },
        }
