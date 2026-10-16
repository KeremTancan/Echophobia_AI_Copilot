import torch
import torch.nn as nn

class JointIntentAndSlotModel(nn.Module):
   
    def __init__(self, vocab_size, embedding_dim, hidden_dim, num_intents, num_slots, dropout_p=0.3):
        super(JointIntentAndSlotModel, self).__init__()
        
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.dropout = nn.Dropout(dropout_p)
        
        # Çift Yönlü 2 Katmanlı LSTM
        self.bilstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout_p if 2 > 1 else 0
        )
        
        feature_dim = hidden_dim * 2  # Bidirectional olduğu için x2
        
        # 1. Başlık: Niyet Sınıflandırma Başlığı
        self.intent_classifier = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_p),
            nn.Linear(hidden_dim, num_intents)
        )
        
        # 2. Başlık: Varlık / Slot Doldurma Başlığı (Token düzeyinde)
        self.slot_classifier = nn.Linear(feature_dim, num_slots)
        
    def forward(self, input_ids, attention_mask=None):
        # input_ids: (Batch, Seq_Len)
        embedded = self.dropout(self.embedding(input_ids)) # (Batch, Seq_Len, Embed_Dim)
        
        lstm_out, (h_n, c_n) = self.bilstm(embedded) # lstm_out: (Batch, Seq_Len, Feature_Dim)
        
        # Slot Logits (Her token için sınıflandırma)
        slot_logits = self.slot_classifier(lstm_out) # (Batch, Seq_Len, Num_Slots)
        
        # Intent Temsili için Ortalama Havuzlama (Mean Pooling with Mask)
        if attention_mask is not None:
            mask_expanded = attention_mask.unsqueeze(-1).expand_as(lstm_out)
            masked_out = lstm_out * mask_expanded
            summed = masked_out.sum(dim=1)
            lengths = attention_mask.sum(dim=1, keepdim=True).clamp(min=1)
            pooled = summed / lengths
        else:
            pooled = lstm_out.mean(dim=1)
            
        intent_logits = self.intent_classifier(pooled) # (Batch, Num_Intents)
        
        return intent_logits, slot_logits
