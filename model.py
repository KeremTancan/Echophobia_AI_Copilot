"""
Echophobia AI Copilot — Derin Öğrenme NLU Mimarileri (Sıfırdan PyTorch)
-----------------------------------------------------------------------
Bu modül iki farklı derin öğrenme paradigmasını tek çatı altında sunar:

1. SlotGatedJointModel (Literatür Temeli — Goo et al., NAACL 2018):
   - Bi-LSTM + Intent Attention + Slot-Gated Attention (g = sigmoid(v^T tanh(h_t + W c_I))).

2. TransformerJointNLU (Ders Müfredatı — Hands-On Large Language Models):
   - Sinusoidal Positional Encoding (Vaswani et al., 2017)
   - Yığılmış Transformer Blokları (Multi-Head Self-Attention + Feed-Forward + Pre-LayerNorm + Residual)
   - Çok Görevli (Multi-Task) Çıkışlar:
       * Intent Classification Head (Masked Attention Pooling + MLP)
       * Slot-Gated BIO Slot Filling Head (Intent Context ile koşullandırılmış varlık etiketleme)
   - Ayrıca görselleştirme ve açıklanabilir yapay zeka (XAI) için öz-dikkat (Self-Attention)
     ağırlıklarını dışarıya döndürür.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# =====================================================================
# MODEL 1: NAACL 2018 SLOT-GATED BI-LSTM (LİTERATÜR BASELINE MODELİ)
# =====================================================================
class SlotGatedJointModel(nn.Module):
    """
    NAACL 2018 (Slot-Gated Modeling for Joint Slot Filling and Intent Prediction)
    makalesine dayanan Çift Başlıklı ve Dikkat Kapılı NLU Modeli.
    """

    def __init__(self, vocab_size, embedding_dim, hidden_dim, num_intents, num_slots, dropout_p=0.3):
        super(SlotGatedJointModel, self).__init__()

        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.dropout = nn.Dropout(dropout_p)

        self.bilstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout_p,
        )

        feature_dim = hidden_dim * 2

        # 1. Intent Attention Mekanizması
        self.intent_attn_fc = nn.Linear(feature_dim, 1, bias=False)

        # 2. Slot Gate Mekanizması (NAACL 2018)
        self.slot_gate_w = nn.Linear(feature_dim, feature_dim, bias=False)
        self.slot_gate_v = nn.Linear(feature_dim, 1, bias=False)

        # Sınıflandırıcı Başlıkları
        self.intent_classifier = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_p),
            nn.Linear(hidden_dim, num_intents),
        )
        self.slot_classifier = nn.Linear(feature_dim, num_slots)

    def forward(self, input_ids, attention_mask=None):
        embedded = self.dropout(self.embedding(input_ids))
        lstm_out, _ = self.bilstm(embedded)

        attn_scores = self.intent_attn_fc(lstm_out)
        if attention_mask is not None:
            mask = attention_mask.unsqueeze(-1)
            attn_scores = attn_scores.masked_fill(mask == 0, -1e9)

        attn_weights = F.softmax(attn_scores, dim=1)
        c_intent = (lstm_out * attn_weights).sum(dim=1)

        intent_logits = self.intent_classifier(c_intent)

        c_intent_expanded = c_intent.unsqueeze(1).expand_as(lstm_out)
        gate_input = torch.tanh(lstm_out + self.slot_gate_w(c_intent_expanded))
        slot_gate = torch.sigmoid(self.slot_gate_v(gate_input))

        gated_slot_feat = lstm_out + (lstm_out * slot_gate)
        slot_logits = self.slot_classifier(gated_slot_feat)

        return intent_logits, slot_logits


# =====================================================================
# MODEL 2: SIFIRDAN PYTORCH TRANSFORMER BLOCK NLU (DERS MÜFREDATI)
# =====================================================================
class SinusoidalPositionalEncoding(nn.Module):
    """
    Transformer mimarisi RNN gibi sıralı değil paralel çalıştığı için
    tokenların cümledeki konum bilgisini sinüs/kosinüs dalgalarıyla vektöre ekler.
    """

    def __init__(self, d_model, max_len=64, dropout_p=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout_p)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer("pe", pe)

    def forward(self, x):
        # x: (B, T, d_model)
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class MultiHeadSelfAttention(nn.Module):
    """
    Çok Başlıklı Öz-Dikkat (Multi-Head Self-Attention) Katmanı:
    Attention(Q, K, V) = softmax((Q K^T) / sqrt(d_k)) V
    Her token'ın cümledeki diğer tüm token'larla anlamsal ilişkisini paralel hesaplar.
    """

    def __init__(self, d_model, num_heads, dropout_p=0.1):
        super().__init__()
        assert d_model % num_heads == 0, "d_model, num_heads sayısına tam bölünmelidir."
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        self.attn_dropout = nn.Dropout(dropout_p)

    def forward(self, x, attention_mask=None):
        batch_size, seq_len, _ = x.size()

        # (B, T, d_model) -> (B, num_heads, T, d_k)
        q = self.w_q(x).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        k = self.w_k(x).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        v = self.w_v(x).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)

        # Ölçeklenmiş Nokta Çarpım Dikkati (Scaled Dot-Product Attention)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_k)  # (B, H, T, T)

        if attention_mask is not None:
            # Padding (0) pozisyonlarını maskele
            key_mask = attention_mask.unsqueeze(1).unsqueeze(2)  # (B, 1, 1, T)
            scores = scores.masked_fill(key_mask == 0, -1e9)

        attn_weights = F.softmax(scores, dim=-1)
        attn_weights_dropped = self.attn_dropout(attn_weights)

        context = torch.matmul(attn_weights_dropped, v)  # (B, H, T, d_k)
        context = context.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)
        output = self.w_o(context)

        return output, attn_weights


class FeedForwardNetwork(nn.Module):
    """Transformer Bloğu içindeki Konum-Bazlı İleri Beslemeli Ağ (FFN + GELU)."""

    def __init__(self, d_model, d_ff, dropout_p=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout_p),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout_p),
        )

    def forward(self, x):
        return self.net(x)


class TransformerBlock(nn.Module):
    """
    Standart Modern Transformer Bloğu (Pre-LayerNorm mimarisi):
      1) x = x + MultiHeadSelfAttention(LayerNorm(x))
      2) x = x + FeedForward(LayerNorm(x))
    """

    def __init__(self, d_model, num_heads, d_ff, dropout_p=0.15):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = MultiHeadSelfAttention(d_model, num_heads, dropout_p=dropout_p)
        self.dropout1 = nn.Dropout(dropout_p)

        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = FeedForwardNetwork(d_model, d_ff, dropout_p=dropout_p)

    def forward(self, x, attention_mask=None):
        attn_out, attn_weights = self.self_attn(self.norm1(x), attention_mask=attention_mask)
        x = x + self.dropout1(attn_out)
        x = x + self.ffn(self.norm2(x))
        return x, attn_weights


class TransformerJointNLU(nn.Module):
    """
    Sıfırdan PyTorch Transformer Encoder + Slot-Gated Çok Görevli NLU Modeli.
    Hem BPE alt-kelime (subword) hem de kelime düzeyinde token dizileriyle çalışır.
    """

    def __init__(
        self,
        vocab_size,
        d_model=128,
        num_heads=4,
        num_layers=2,
        d_ff=256,
        num_intents=14,
        num_slots=13,
        max_len=64,
        dropout_p=0.2,
    ):
        super().__init__()
        self.d_model = d_model

        self.token_embedding = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos_encoding = SinusoidalPositionalEncoding(d_model, max_len=max_len, dropout_p=dropout_p)

        # Yığılmış Transformer Blokları
        self.blocks = nn.ModuleList(
            [TransformerBlock(d_model, num_heads, d_ff, dropout_p=dropout_p) for _ in range(num_layers)]
        )
        self.final_norm = nn.LayerNorm(d_model)

        # Niyet (Intent) Havuzlama: <CLS> + Öğrenilmiş Dikkat Havuzlaması birleşimi
        self.pool_attn = nn.Linear(d_model, 1, bias=False)
        self.intent_classifier = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Dropout(dropout_p),
            nn.Linear(d_model, num_intents),
        )

        # Niyet-Koşullu Yuva Geçidi (Intent-Conditioned Slot Gate)
        self.slot_gate_w = nn.Linear(d_model, d_model, bias=False)
        self.slot_gate_v = nn.Linear(d_model, 1, bias=False)
        self.slot_classifier = nn.Linear(d_model, num_slots)

    def forward(self, input_ids, attention_mask=None, return_attention=False):
        # Embedding ölçekleme (Vaswani et al., 2017)
        x = self.token_embedding(input_ids) * math.sqrt(self.d_model)
        x = self.pos_encoding(x)

        all_attentions = []
        for block in self.blocks:
            x, attn_weights = block(x, attention_mask=attention_mask)
            if return_attention:
                all_attentions.append(attn_weights)

        h = self.final_norm(x)  # (B, T, d_model)

        # 1. Niyet Temsili: <CLS> (h[:, 0]) + Attention Pooling
        pool_scores = self.pool_attn(h)
        if attention_mask is not None:
            pool_scores = pool_scores.masked_fill(attention_mask.unsqueeze(-1) == 0, -1e9)
        pool_weights = F.softmax(pool_scores, dim=1)
        c_pooled = (h * pool_weights).sum(dim=1)  # (B, d_model)
        c_cls = h[:, 0, :]                        # (B, d_model)

        intent_feat = torch.cat([c_cls, c_pooled], dim=-1)
        intent_logits = self.intent_classifier(intent_feat)

        # 2. Yuva Doldurma (Slot Filling) — Intent bağlamıyla kapılanmış özellikler
        c_exp = c_pooled.unsqueeze(1).expand_as(h)
        gate = torch.sigmoid(self.slot_gate_v(torch.tanh(h + self.slot_gate_w(c_exp))))
        h_gated = h + (h * gate)
        slot_logits = self.slot_classifier(h_gated)

        if return_attention:
            return intent_logits, slot_logits, all_attentions
        return intent_logits, slot_logits
