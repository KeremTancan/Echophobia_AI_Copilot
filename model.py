import torch
import torch.nn as nn
import torch.nn.functional as F

class SlotGatedJointModel(nn.Module):
    """
    NAACL 2018 (Slot-Gated Modeling for Joint Slot Filling and Intent Prediction)
    makalesine dayanan Çift Başlıklı ve Dikkat Kapılı NLU Modeli.
    
    1. Embedding: Kelimeleri vektöre dönüştürür.
    2. Bi-LSTM: Çift yönlü bağlam vektörleri üretir (h_1, ..., h_T).
    3. Intent Attention: Tüm dizi üzerinden dikkat ağırlıkları (alpha) ile Intent Context (c_I) üretir.
    4. Slot Gate: h_t ile c_I arasındaki korelasyonu hesaplayarak bir kapı (g_t) oluşturur.
    5. Gated Slot Output: h_t + h_t * g_t üzerinden yuva (slot) tahmini yapar.
    """
    def __init__(self, vocab_size, embedding_dim, hidden_dim, num_intents, num_slots, dropout_p=0.3):
        super(SlotGatedJointModel, self).__init__()
        
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.dropout = nn.Dropout(dropout_p)
        
        # 2 Katmanlı Çift Yönlü LSTM
        self.bilstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout_p if 2 > 1 else 0
        )
        
        feature_dim = hidden_dim * 2  # Bi-LSTM olduğu için 2 * hidden_dim
        
        # 1. Intent Attention Mekanizması
        self.intent_attn_fc = nn.Linear(feature_dim, 1, bias=False)
        
        # 2. Slot Gate Mekanizması (NAACL 2018 Denklem 8)
        # g = sum(v * tanh(h_i + W * c_I))
        self.slot_gate_w = nn.Linear(feature_dim, feature_dim, bias=False)
        self.slot_gate_v = nn.Linear(feature_dim, 1, bias=False)
        
        # Sınıflandırıcı Başlıkları
        self.intent_classifier = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_p),
            nn.Linear(hidden_dim, num_intents)
        )
        
        self.slot_classifier = nn.Linear(feature_dim, num_slots)
        
    def forward(self, input_ids, attention_mask=None):
        # input_ids: (Batch, Seq_Len)
        batch_size, seq_len = input_ids.size()
        
        embedded = self.dropout(self.embedding(input_ids)) # (B, T, Embed_Dim)
        lstm_out, _ = self.bilstm(embedded)                # (B, T, Feature_Dim)
        
        # --- INTENT ATTENTION HESABI ---
        # Her adım için dikkat skoru üret: (B, T, 1)
        attn_scores = self.intent_attn_fc(lstm_out)
        if attention_mask is not None:
            # Maske sıfır olan dolgu (padding) konumlarını çok küçük sayıyla maskele
            mask = attention_mask.unsqueeze(-1)
            attn_scores = attn_scores.masked_fill(mask == 0, -1e9)
            
        attn_weights = F.softmax(attn_scores, dim=1)       # (B, T, 1)
        # Intent Context Vektörü (c_I): Ağırlıklı toplam (B, Feature_Dim)
        c_intent = (lstm_out * attn_weights).sum(dim=1)
        
        # Niyet Sınıflandırması Logits
        intent_logits = self.intent_classifier(c_intent)   # (B, Num_Intents)
        
        # --- SLOT-GATE MEKANİZMASI (NAACL 2018) ---
        # c_I vektörünü dizi uzunluğunca genişlet: (B, T, Feature_Dim)
        c_intent_expanded = c_intent.unsqueeze(1).expand_as(lstm_out)
        
        # g = v^T * tanh(h_t + W * c_I)
        gate_input = torch.tanh(lstm_out + self.slot_gate_w(c_intent_expanded))
        slot_gate = torch.sigmoid(self.slot_gate_v(gate_input)) # (B, T, 1)
        
        # h_gated = h_t + h_t * gate
        gated_slot_feat = lstm_out + (lstm_out * slot_gate)
        slot_logits = self.slot_classifier(gated_slot_feat)     # (B, T, Num_Slots)
        
        return intent_logits, slot_logits
