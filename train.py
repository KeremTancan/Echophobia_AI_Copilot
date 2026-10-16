import os
import json
import random
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from model import SlotGatedJointModel
from nlp_utils import preprocess_text

SEED = 42
random.seed(SEED)
torch.manual_seed(SEED)

class NLUDataset(Dataset):
    def __init__(self, examples, word2idx, intent2idx, slot2idx, max_len=15):
        self.data = []
        for ex in examples:
            words = preprocess_text(ex["text"])
            input_ids = [word2idx.get(w, word2idx["<UNK>"]) for w in words]
            slot_ids = [slot2idx.get(s, 0) for s in ex["slots"]]
            intent_id = intent2idx[ex["intent"]]
            
            input_ids = input_ids[:max_len]
            slot_ids = slot_ids[:max_len]
            
            pad_len = max(0, max_len - len(input_ids))
            mask = [1] * len(input_ids) + [0] * pad_len
            input_ids += [word2idx["<PAD>"]] * pad_len
            
            pad_slot = max(0, max_len - len(slot_ids))
            slot_ids += [-100] * pad_slot
            
            input_ids = input_ids[:max_len]
            mask = mask[:max_len]
            slot_ids = slot_ids[:max_len]
            
            self.data.append((
                torch.tensor(input_ids, dtype=torch.long),
                torch.tensor(mask, dtype=torch.float),
                torch.tensor(intent_id, dtype=torch.long),
                torch.tensor(slot_ids, dtype=torch.long)
            ))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]

def train():
    dataset_path = os.path.join(os.path.dirname(__file__), "dataset.json")
    with open(dataset_path, "r", encoding="utf-8") as f:
        raw_data = json.load(f)
        
    intents = raw_data["intents"]
    slots = raw_data["slots"]
    examples = raw_data["examples"]
    
    intent2idx = {it: i for i, it in enumerate(intents)}
    idx2intent = {i: it for i, it in enumerate(intents)}
    slot2idx = {sl: i for i, sl in enumerate(slots)}
    idx2slot = {i: sl for i, sl in enumerate(slots)}
    
    word2idx = {"<PAD>": 0, "<UNK>": 1}
    for ex in examples:
        for w in preprocess_text(ex["text"]):
            if w not in word2idx:
                word2idx[w] = len(word2idx)
                
    print(f"[Veri] Toplam Soru Varyasyonu: {len(examples)}")
    print(f"[Veri] Kelime Sayısı (Vocab): {len(word2idx)}")
    print(f"[Veri] Niyet Sayısı: {len(intents)} | Slot Sayısı: {len(slots)}")
    
    random.shuffle(examples)
    split_idx = int(len(examples) * 0.8)
    train_exs = examples[:split_idx]
    val_exs = examples[split_idx:]
    
    train_dataset = NLUDataset(train_exs, word2idx, intent2idx, slot2idx)
    val_dataset = NLUDataset(val_exs, word2idx, intent2idx, slot2idx)
    
    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False)
    
    embed_dim = 64
    hidden_dim = 64
    epochs = 40
    lr = 0.003
    
    # NAACL 2018 Slot-Gated Modeli
    model = SlotGatedJointModel(
        vocab_size=len(word2idx),
        embedding_dim=embed_dim,
        hidden_dim=hidden_dim,
        num_intents=len(intents),
        num_slots=len(slots),
        dropout_p=0.25
    )
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion_intent = nn.CrossEntropyLoss()
    criterion_slot = nn.CrossEntropyLoss(ignore_index=-100)
    
    print("\n[Eğitim] NAACL 2018 Slot-Gated Attention Modeli Eğitiliyor...")
    
    best_val_acc = 0.0
    best_model_weights = None

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        correct_intent = 0
        total_samples = 0
        
        for input_ids, mask, intent_labels, slot_labels in train_loader:
            optimizer.zero_grad()
            
            intent_logits, slot_logits = model(input_ids, attention_mask=mask)
            
            loss_intent = criterion_intent(intent_logits, intent_labels)
            loss_slot = criterion_slot(slot_logits.view(-1, len(slots)), slot_labels.view(-1))
            
            loss = loss_intent + loss_slot
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            preds = intent_logits.argmax(dim=-1)
            correct_intent += (preds == intent_labels).sum().item()
            total_samples += len(intent_labels)
            
        train_acc = correct_intent / total_samples
        
        # Validation
        model.eval()
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for input_ids, mask, intent_labels, slot_labels in val_loader:
                intent_logits, _ = model(input_ids, attention_mask=mask)
                preds = intent_logits.argmax(dim=-1)
                val_correct += (preds == intent_labels).sum().item()
                val_total += len(intent_labels)
                
        val_acc = val_correct / val_total if val_total > 0 else 0.0
        
        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            best_model_weights = model.state_dict().copy()

        if epoch % 5 == 0 or epoch == epochs:
            print(f"Epoch {epoch:02d}/{epochs:02d} | Kayıp (Loss): {total_loss/len(train_loader):.4f} | Eğitim Doğruluğu: %{train_acc*100:.1f} | Doğrulama Doğruluğu: %{val_acc*100:.1f} (En İyi: %{best_val_acc*100:.1f})")
            
    checkpoint = {
        "model_state_dict": best_model_weights if best_model_weights is not None else model.state_dict(),
        "word2idx": word2idx,
        "intent2idx": intent2idx,
        "idx2intent": idx2intent,
        "slot2idx": slot2idx,
        "idx2slot": idx2slot,
        "config": {
            "vocab_size": len(word2idx),
            "embedding_dim": embed_dim,
            "hidden_dim": hidden_dim,
            "num_intents": len(intents),
            "num_slots": len(slots),
            "architecture": "SlotGatedJointModel_NAACL18"
        }
    }
    ckpt_path = os.path.join(os.path.dirname(__file__), "checkpoint.pt")
    torch.save(checkpoint, ckpt_path)
    print(f"\n[Başarılı] En iyi model (Doğrulama Doğruluğu: %{best_val_acc*100:.1f}) kaydedildi: {ckpt_path}")

if __name__ == "__main__":
    train()
