"""
Echophobia AI Copilot — 3 Model Akademik Karşılaştırma & Değerlendirme (Benchmark)
----------------------------------------------------------------------------------
Aynı veri seti (14 Niyet, 13 BIO Slot, 466 örnek) ve eğitimde hiç görülmemiş
24 doğal Türkçe stres testi cümlesi üzerinde 3 mimariyi bilimsel olarak kıyaslar:

  1. Model 1 (Literatür Baseline — NAACL 2018):
     SlotGatedJointModel (2 Katmanlı Bi-LSTM + Intent Attention + Slot Gate)
  2. Model 2 (Ders Müfredatı — Hands-On LLMs Bölüm 2 & 3):
     TransformerJointNLU (Sıfırdan PyTorch Transformer Block + BPE Subword Tokenizer)
  3. Model 3 (Ders Müfredatı — Hands-On LLMs Bölüm 2 & 4):
     RepresentationNLUModel (Char/Subword TF-IDF + SVD Dense Embeddings + Linear Head)

Üretilen Çıktılar (results/ klasörü):
  - benchmark_summary.json           : Tüm sayısal metrikler (Accuracy, F1, Joint Frame Acc, Latency)
  - model_comparison.png             : 3 modelin metrik bazlı karşılaştırma grafiği
  - training_curves.png              : Bi-LSTM vs Transformer Eğitim Kaybı ve Doğrulama Eğrileri
  - confusion_matrix_transformer.png : 14 Niyet Karışıklık Matrisi (Confusion Matrix)
  - self_attention_heatmap.png       : Transformer Öz-Dikkat (Self-Attention) Isı Haritası
"""

import os
import json
import time
import copy
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from model import SlotGatedJointModel, TransformerJointNLU
from bpe_tokenizer import SimpleBPETokenizer
from representation_model import RepresentationNLUModel

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


# =====================================================================
# VERİ SETİ SINIFLARI (WORD-LEVEL BI-LSTM & BPE SUBWORD TRANSFORMER)
# =====================================================================
class WordNLUDataset(Dataset):
    def __init__(self, examples, word2idx, intent2idx, slot2idx, max_len=20):
        self.samples = []
        for ex in examples:
            tokens = ex["stems"][:max_len]
            slots = ex["slots"][:max_len]
            ids = [word2idx.get(w, 1) for w in tokens]
            s_ids = [slot2idx[s] for s in slots]

            pad_len = max_len - len(ids)
            mask = [1] * len(ids) + [0] * pad_len
            ids += [0] * pad_len
            s_ids += [-100] * pad_len

            self.samples.append((
                torch.tensor(ids, dtype=torch.long),
                torch.tensor(mask, dtype=torch.float),
                torch.tensor(intent2idx[ex["intent"]], dtype=torch.long),
                torch.tensor(s_ids, dtype=torch.long),
                len(tokens),
            ))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


class SubwordBPEDataset(Dataset):
    def __init__(self, examples, bpe_tokenizer, intent2idx, slot2idx, max_len=36):
        self.samples = []
        self.meta = []
        for ex in examples:
            enc = bpe_tokenizer.encode_with_alignment(
                ex["text"], word_slots=ex["slots"], slot2idx=slot2idx, max_len=max_len
            )
            self.samples.append((
                torch.tensor(enc["input_ids"], dtype=torch.long),
                torch.tensor(enc["attention_mask"], dtype=torch.float),
                torch.tensor(intent2idx[ex["intent"]], dtype=torch.long),
                torch.tensor(enc["slot_ids"], dtype=torch.long),
            ))
            self.meta.append(enc)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


# =====================================================================
# METRİK HESAPLAMA (IS16 & NAACL18 STANDARTLARI)
# =====================================================================
def compute_nlu_metrics(true_intents, pred_intents, true_slots_list, pred_slots_list, non_o_labels):
    intent_acc = accuracy_score(true_intents, pred_intents)
    intent_f1 = f1_score(true_intents, pred_intents, average="macro", zero_division=0)

    flat_true_slots = []
    flat_pred_slots = []
    joint_correct = 0

    for ti, pi, ts, ps in zip(true_intents, pred_intents, true_slots_list, pred_slots_list):
        min_len = min(len(ts), len(ps))
        ts_c = ts[:min_len]
        ps_c = ps[:min_len]
        flat_true_slots.extend(ts_c)
        flat_pred_slots.extend(ps_c)
        if ti == pi and ts_c == ps_c and len(ts) == len(ps):
            joint_correct += 1

    # Sadece gerçek varlık etiketleri (O hariç) üzerinden Micro-F1
    slot_f1_entity = f1_score(
        flat_true_slots, flat_pred_slots, labels=non_o_labels, average="micro", zero_division=0
    )
    joint_frame_acc = joint_correct / len(true_intents) if true_intents else 0.0

    return {
        "intent_acc": round(intent_acc * 100, 2),
        "intent_macro_f1": round(intent_f1 * 100, 2),
        "slot_entity_f1": round(slot_f1_entity * 100, 2),
        "joint_frame_acc": round(joint_frame_acc * 100, 2),
    }


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# =====================================================================
# EĞİTİM VE TAHMİN FONKSİYONLARI
# =====================================================================
def evaluate_bilstm(model, examples, word2idx, idx2intent, idx2slot, max_len=20):
    model.eval()
    ids_batch, mask_batch = [], []
    for ex in examples:
        tokens = ex["stems"][:max_len]
        ids = [word2idx.get(w, 1) for w in tokens]
        pad = max_len - len(ids)
        ids_batch.append(ids + [0] * pad)
        mask_batch.append([1.0] * len(ids) + [0.0] * pad)

    inp = torch.tensor(ids_batch, dtype=torch.long)
    msk = torch.tensor(mask_batch, dtype=torch.float)
    t0 = time.perf_counter()
    with torch.no_grad():
        i_logits, s_logits = model(inp, attention_mask=msk)
    elapsed_ms = (time.perf_counter() - t0) * 1000 / max(1, len(examples))

    pred_intents = [idx2intent[int(x)] for x in i_logits.argmax(dim=-1).tolist()]
    raw_slots = s_logits.argmax(dim=-1).tolist()
    pred_slots_list = [
        [idx2slot[int(x)] for x in raw_slots[idx][:len(ex["slots"])]]
        for idx, ex in enumerate(examples)
    ]
    return pred_intents, pred_slots_list, round(elapsed_ms, 3)


def train_bilstm(train_exs, val_exs, intents, slots, epochs=45):
    intent2idx = {it: i for i, it in enumerate(intents)}
    idx2intent = {i: it for i, it in enumerate(intents)}
    slot2idx = {sl: i for i, sl in enumerate(slots)}
    idx2slot = {i: sl for i, sl in enumerate(slots)}

    word2idx = {"<PAD>": 0, "<UNK>": 1}
    for ex in train_exs:
        for w in ex["stems"]:
            if w not in word2idx:
                word2idx[w] = len(word2idx)

    train_ds = WordNLUDataset(train_exs, word2idx, intent2idx, slot2idx)
    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True)

    model = SlotGatedJointModel(
        vocab_size=len(word2idx),
        embedding_dim=64,
        hidden_dim=64,
        num_intents=len(intents),
        num_slots=len(slots),
        dropout_p=0.25,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    crit_intent = nn.CrossEntropyLoss()
    crit_slot = nn.CrossEntropyLoss(ignore_index=-100)

    history = {"loss": [], "val_acc": []}
    best_score = -1.0
    best_state = None
    non_o = [s for s in slots if s != "O"]

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for ids, mask, y_i, y_s, _ in train_loader:
            optimizer.zero_grad()
            i_log, s_log = model(ids, attention_mask=mask)
            loss = crit_intent(i_log, y_i) + 1.2 * crit_slot(s_log.view(-1, len(slots)), y_s.view(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()

        pi, ps, _ = evaluate_bilstm(model, val_exs, word2idx, idx2intent, idx2slot)
        m = compute_nlu_metrics([e["intent"] for e in val_exs], pi, [e["slots"] for e in val_exs], ps, non_o)
        history["loss"].append(total_loss / len(train_loader))
        history["val_acc"].append(m["intent_acc"])

        combined = m["intent_macro_f1"] + 0.5 * m["slot_entity_f1"]
        if combined >= best_score:
            best_score = combined
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    return model, word2idx, history


def evaluate_transformer(model, examples, bpe_tokenizer, idx2intent, idx2slot, max_len=36):
    model.eval()
    encs = [bpe_tokenizer.encode_with_alignment(ex["text"], max_len=max_len) for ex in examples]
    inp = torch.tensor([e["input_ids"] for e in encs], dtype=torch.long)
    msk = torch.tensor([e["attention_mask"] for e in encs], dtype=torch.float)

    t0 = time.perf_counter()
    with torch.no_grad():
        i_logits, s_logits = model(inp, attention_mask=msk)
    elapsed_ms = (time.perf_counter() - t0) * 1000 / max(1, len(examples))

    pred_intents = [idx2intent[int(x)] for x in i_logits.argmax(dim=-1).tolist()]
    raw_slots_batch = s_logits.argmax(dim=-1).tolist()
    pred_slots_list = []
    for idx, (ex, enc) in enumerate(zip(examples, encs)):
        raw_s_preds = raw_slots_batch[idx]
        word_preds = ["O"] * len(ex["words"])
        seen_w = set()
        for tok_pos, w_idx in enumerate(enc["word_ids"]):
            if 0 <= w_idx < len(word_preds) and w_idx not in seen_w:
                word_preds[w_idx] = idx2slot[int(raw_s_preds[tok_pos])]
                seen_w.add(w_idx)
        pred_slots_list.append(word_preds)
    return pred_intents, pred_slots_list, round(elapsed_ms, 3)


def train_transformer(train_exs, val_exs, intents, slots, epochs=55):
    intent2idx = {it: i for i, it in enumerate(intents)}
    idx2intent = {i: it for i, it in enumerate(intents)}
    slot2idx = {sl: i for i, sl in enumerate(slots)}
    idx2slot = {i: sl for i, sl in enumerate(slots)}

    bpe = SimpleBPETokenizer(vocab_size=480).fit([e["text"] for e in train_exs])
    train_ds = SubwordBPEDataset(train_exs, bpe, intent2idx, slot2idx, max_len=36)
    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True)

    model = TransformerJointNLU(
        vocab_size=bpe.vocab_size,
        d_model=128,
        num_heads=4,
        num_layers=2,
        d_ff=256,
        num_intents=len(intents),
        num_slots=len(slots),
        max_len=48,
        dropout_p=0.2,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-4)
    crit_intent = nn.CrossEntropyLoss(label_smoothing=0.05)
    crit_slot = nn.CrossEntropyLoss(ignore_index=-100)

    history = {"loss": [], "val_acc": []}
    best_score = -1.0
    best_state = None
    non_o = [s for s in slots if s != "O"]

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for ids, mask, y_i, y_s in train_loader:
            optimizer.zero_grad()
            i_log, s_log = model(ids, attention_mask=mask)
            loss = crit_intent(i_log, y_i) + 1.4 * crit_slot(s_log.view(-1, len(slots)), y_s.view(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()
        scheduler.step()

        pi, ps, _ = evaluate_transformer(model, val_exs, bpe, idx2intent, idx2slot)
        m = compute_nlu_metrics([e["intent"] for e in val_exs], pi, [e["slots"] for e in val_exs], ps, non_o)
        history["loss"].append(total_loss / len(train_loader))
        history["val_acc"].append(m["intent_acc"])

        combined = m["intent_macro_f1"] + 0.5 * m["slot_entity_f1"]
        if combined >= best_score:
            best_score = combined
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    return model, bpe, history


# =====================================================================
# GÖRSELLEŞTİRME (SUNUM VE RAPOR GRAFİKLERİ)
# =====================================================================
def plot_model_comparison(summary):
    models = ["Bi-LSTM\n(NAACL 2018)", "Transformer Block\n(+ BPE Subword)", "Representation Model\n(Subword Embeddings)"]
    keys = ["bilstm_naacl18", "transformer_bpe", "representation_emb"]

    metrics = [
        ("Val Intent Acc", [summary[k]["val"]["intent_acc"] for k in keys]),
        ("Val Intent Macro-F1", [summary[k]["val"]["intent_macro_f1"] for k in keys]),
        ("Val Entity Slot-F1", [summary[k]["val"]["slot_entity_f1"] for k in keys]),
        ("Val Joint Frame Acc", [summary[k]["val"]["joint_frame_acc"] for k in keys]),
        ("Unseen Stress Acc", [summary[k]["unseen"]["intent_acc"] for k in keys]),
    ]

    x = np.arange(len(models))
    width = 0.15
    colors = ["#2E5EAA", "#3E92CC", "#2A9D8F", "#E9C46A", "#E76F51"]

    fig, ax = plt.subplots(figsize=(11, 5.8))
    for i, (label, vals) in enumerate(metrics):
        bars = ax.bar(x + (i - 2) * width, vals, width, label=label, color=colors[i], edgecolor="#222222", linewidth=0.5)
        for b in bars:
            h = b.get_height()
            ax.annotate(f"{h:.1f}", xy=(b.get_x() + b.get_width() / 2, h),
                        xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    ax.set_ylabel("Başarı Skoru (%)", fontsize=11, fontweight="bold")
    ax.set_title("Echophobia NLU — Mimari Karşılaştırması (14 Niyet, 13 BIO Slot)", fontsize=13, fontweight="bold", pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=10, fontweight="bold")
    ax.set_ylim(0, 112)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=5, frameon=False, fontsize=9)

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "model_comparison.png"), dpi=200, bbox_inches="tight")
    plt.close()


def plot_training_curves(hist_bilstm, hist_trans):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5))

    ax1.plot(hist_bilstm["loss"], label="Bi-LSTM (NAACL 2018)", color="#E76F51", linewidth=2)
    ax1.plot(hist_trans["loss"], label="Transformer Block + BPE", color="#2E5EAA", linewidth=2)
    ax1.set_title("Eğitim Kaybı (Multi-Task Loss)", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend()

    ax2.plot(hist_bilstm["val_acc"], label="Bi-LSTM (NAACL 2018)", color="#E76F51", linewidth=2)
    ax2.plot(hist_trans["val_acc"], label="Transformer Block + BPE", color="#2E5EAA", linewidth=2)
    ax2.set_title("Doğrulama Niyet Doğruluğu (%)", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.set_ylim(0, 105)
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "training_curves.png"), dpi=200)
    plt.close()


def plot_confusion_matrix(true_intents, pred_intents, intents):
    cm = confusion_matrix(true_intents, pred_intents, labels=intents)
    fig, ax = plt.subplots(figsize=(9.5, 8))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    short_labels = [it.replace("query_", "q_").replace("_chat", "") for it in intents]
    ax.set_xticks(np.arange(len(intents)))
    ax.set_yticks(np.arange(len(intents)))
    ax.set_xticklabels(short_labels, rotation=45, ha="right", fontsize=8.5)
    ax.set_yticklabels(short_labels, fontsize=8.5)

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if cm[i, j] > 0:
                ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                        color="white" if cm[i, j] > thresh else "black", fontsize=8, fontweight="bold")

    ax.set_xlabel("Tahmin Edilen Niyet", fontsize=10, fontweight="bold")
    ax.set_ylabel("Gerçek Niyet", fontsize=10, fontweight="bold")
    ax.set_title("Transformer Block NLU — Doğrulama Karışıklık Matrisi (14 Niyet)", fontsize=12, fontweight="bold", pad=10)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "confusion_matrix_transformer.png"), dpi=200)
    plt.close()


def plot_self_attention_heatmap(model, bpe_tokenizer, sample_text):
    """Transformer Bloğunun son katmanındaki Multi-Head Self-Attention ağırlıklarını çizer."""
    model.eval()
    enc = bpe_tokenizer.encode_with_alignment(sample_text, max_len=36)
    real_len = int(sum(enc["attention_mask"]))
    tokens = enc["tokens"][:real_len]

    inp = torch.tensor([enc["input_ids"]], dtype=torch.long)
    msk = torch.tensor([enc["attention_mask"]], dtype=torch.float)
    with torch.no_grad():
        _, _, attns = model(inp, attention_mask=msk, return_attention=True)

    # Son Transformer bloğunun 4 başlığı (heads) üzerindeki ortalama dikkat matrisi
    last_attn = attns[-1][0, :, :real_len, :real_len].mean(dim=0).cpu().numpy()

    fig, ax = plt.subplots(figsize=(9, 7.5))
    im = ax.imshow(last_attn, cmap="viridis")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Attention Weight")

    clean_toks = [t.replace("</w>", "") for t in tokens]
    ax.set_xticks(np.arange(real_len))
    ax.set_yticks(np.arange(real_len))
    ax.set_xticklabels(clean_toks, rotation=45, ha="right", fontsize=8.5)
    ax.set_yticklabels(clean_toks, fontsize=8.5)
    ax.set_title(f"Transformer Multi-Head Self-Attention Haritası\n\"{sample_text}\"", fontsize=11, fontweight="bold", pad=10)
    ax.set_xlabel("Key Tokens (BPE Subwords)", fontsize=9.5)
    ax.set_ylabel("Query Tokens (BPE Subwords)", fontsize=9.5)

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "self_attention_heatmap.png"), dpi=200)
    plt.close()


# =====================================================================
# ANA BENCHMARK AKIŞI
# =====================================================================
def main():
    with open(os.path.join(BASE_DIR, "dataset.json"), "r", encoding="utf-8") as f:
        raw = json.load(f)
    with open(os.path.join(BASE_DIR, "unseen_test.json"), "r", encoding="utf-8") as f:
        unseen_raw = json.load(f)

    intents = raw["intents"]
    slots = raw["slots"]
    examples = raw["examples"]
    unseen_exs = unseen_raw["examples"]
    non_o = [s for s in slots if s != "O"]

    intent2idx = {it: i for i, it in enumerate(intents)}
    idx2intent = {i: it for i, it in enumerate(intents)}
    slot2idx = {sl: i for i, sl in enumerate(slots)}
    idx2slot = {i: sl for i, sl in enumerate(slots)}

    # Katmanlı (Stratified) %80 Eğitim / %20 Doğrulama Bölümü
    y_all = [ex["intent"] for ex in examples]
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=SEED)
    train_idx, val_idx = next(splitter.split(examples, y_all))
    train_exs = [examples[i] for i in train_idx]
    val_exs = [examples[i] for i in val_idx]

    print(f"[Veri] Eğitim: {len(train_exs)} | Doğrulama: {len(val_exs)} | Görülmemiş Stres Testi: {len(unseen_exs)}")
    print(f"[Görev] {len(intents)} Niyet | {len(slots)} BIO Slot ({len(non_o)} varlık etiketi)\n")

    # ------------------------------------------------------------------
    # 1. MODEL 1: NAACL 2018 SLOT-GATED BI-LSTM
    # ------------------------------------------------------------------
    print("[1/3] Slot-Gated Bi-LSTM (NAACL 2018) eğitiliyor...")
    bilstm_model, word2idx, hist_bilstm = train_bilstm(train_exs, val_exs, intents, slots, epochs=45)
    b_val_i, b_val_s, b_lat = evaluate_bilstm(bilstm_model, val_exs, word2idx, idx2intent, idx2slot)
    b_uns_i, b_uns_s, _ = evaluate_bilstm(bilstm_model, unseen_exs, word2idx, idx2intent, idx2slot)
    b_val_m = compute_nlu_metrics([e["intent"] for e in val_exs], b_val_i, [e["slots"] for e in val_exs], b_val_s, non_o)
    b_uns_m = compute_nlu_metrics([e["intent"] for e in unseen_exs], b_uns_i, [e["slots"] for e in unseen_exs], b_uns_s, non_o)

    # ------------------------------------------------------------------
    # 2. MODEL 2: SIFIRDAN PYTORCH TRANSFORMER BLOCK + BPE SUBWORD
    # ------------------------------------------------------------------
    print("[2/3] Transformer Block NLU (+ BPE Subword Tokenizer) eğitiliyor...")
    trans_model, bpe_tok, hist_trans = train_transformer(train_exs, val_exs, intents, slots, epochs=55)
    t_val_i, t_val_s, t_lat = evaluate_transformer(trans_model, val_exs, bpe_tok, idx2intent, idx2slot)
    t_uns_i, t_uns_s, _ = evaluate_transformer(trans_model, unseen_exs, bpe_tok, idx2intent, idx2slot)
    t_val_m = compute_nlu_metrics([e["intent"] for e in val_exs], t_val_i, [e["slots"] for e in val_exs], t_val_s, non_o)
    t_uns_m = compute_nlu_metrics([e["intent"] for e in unseen_exs], t_uns_i, [e["slots"] for e in unseen_exs], t_uns_s, non_o)

    # ------------------------------------------------------------------
    # 3. MODEL 3: REPRESENTATION MODEL (SUBWORD EMBEDDINGS)
    # ------------------------------------------------------------------
    print("[3/3] Representation Model (Char/Subword Dense Embeddings) eğitiliyor...")
    rep_model = RepresentationNLUModel(embed_dim=128).fit(train_exs)
    t0 = time.perf_counter()
    r_val_i, r_val_s = rep_model.predict_batch(val_exs)
    r_lat = round((time.perf_counter() - t0) * 1000 / max(1, len(val_exs)), 3)
    r_uns_i, r_uns_s = rep_model.predict_batch(unseen_exs)
    r_val_m = compute_nlu_metrics([e["intent"] for e in val_exs], r_val_i, [e["slots"] for e in val_exs], r_val_s, non_o)
    r_uns_m = compute_nlu_metrics([e["intent"] for e in unseen_exs], r_uns_i, [e["slots"] for e in unseen_exs], r_uns_s, non_o)

    summary = {
        "dataset_info": {
            "train_size": len(train_exs),
            "val_size": len(val_exs),
            "unseen_stress_size": len(unseen_exs),
            "num_intents": len(intents),
            "num_slots": len(slots),
            "bpe_vocab_size": bpe_tok.vocab_size,
            "word_vocab_size": len(word2idx),
        },
        "bilstm_naacl18": {
            "params": count_parameters(bilstm_model),
            "latency_ms": b_lat,
            "val": b_val_m,
            "unseen": b_uns_m,
        },
        "transformer_bpe": {
            "params": count_parameters(trans_model),
            "latency_ms": t_lat,
            "val": t_val_m,
            "unseen": t_uns_m,
        },
        "representation_emb": {
            "params": "Linear+SVD (Dense 128d)",
            "latency_ms": r_lat,
            "val": r_val_m,
            "unseen": r_uns_m,
        },
    }

    with open(os.path.join(RESULTS_DIR, "benchmark_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    # Grafikleri üret
    plot_model_comparison(summary)
    plot_training_curves(hist_bilstm, hist_trans)
    plot_confusion_matrix([e["intent"] for e in val_exs], t_val_i, intents)
    plot_self_attention_heatmap(
        trans_model, bpe_tok, "construction haritasında avcının pounce ve sonic scream yeteneği çok mu güçlü"
    )

    # Üretim (Production) modelleri olarak kaydet
    torch.save({
        "model_state_dict": trans_model.state_dict(),
        "bpe_tokenizer": bpe_tok.to_dict(),
        "intent2idx": intent2idx,
        "idx2intent": idx2intent,
        "slot2idx": slot2idx,
        "idx2slot": idx2slot,
        "config": {
            "vocab_size": bpe_tok.vocab_size,
            "d_model": 128,
            "num_heads": 4,
            "num_layers": 2,
            "d_ff": 256,
            "num_intents": len(intents),
            "num_slots": len(slots),
            "max_len": 48,
            "architecture": "TransformerJointNLU_BPE",
        },
    }, os.path.join(BASE_DIR, "checkpoint_transformer.pt"))

    # Tüm veri setiyle güncellenmiş Representation modelini kaydet (OOD + Ensemble için)
    rep_full = RepresentationNLUModel(embed_dim=128).fit(examples)
    rep_full.save(os.path.join(BASE_DIR, "checkpoint_representation.pkl"))

    print("\n" + "=" * 86)
    print("         ECHOPHOBIA NLU — 3 MODEL KARŞILAŞTIRMA SONUÇLARI (VAL & UNSEEN)")
    print("=" * 86)
    print(f"{'Model':30s} | {'Val Acc':8s} | {'Val F1':8s} | {'Slot F1':8s} | {'Frame':8s} | {'Unseen Acc':10s} | {'ms':6s}")
    print("-" * 86)
    for label, key in [
        ("1. Bi-LSTM (NAACL 2018)", "bilstm_naacl18"),
        ("2. Transformer Block + BPE", "transformer_bpe"),
        ("3. Representation Embeddings", "representation_emb"),
    ]:
        v = summary[key]["val"]
        u = summary[key]["unseen"]
        lat = summary[key]["latency_ms"]
        print(f"{label:30s} | %{v['intent_acc']:6.2f} | %{v['intent_macro_f1']:6.2f} | %{v['slot_entity_f1']:6.2f} | %{v['joint_frame_acc']:6.2f} | %{u['intent_acc']:8.2f} | {lat:5.2f}")
    print("=" * 86)
    print(f"\n[Kayıt] Grafikler ve JSON özeti oluşturuldu -> {RESULTS_DIR}")


if __name__ == "__main__":
    main()
