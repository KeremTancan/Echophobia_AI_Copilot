"""
Byte-Pair Encoding (BPE) Alt-Kelime (Subword) Tokenizer
-------------------------------------------------------
Hands-On Large Language Models (Bölüm 2: Tokens and Embeddings) paralelinde
sıfırdan Python ile uygulanmış alt-kelime tokenizasyon modülü.

Amaç:
- Kelime düzeyindeki kapalı sözlük (<UNK>) problemini çözmek.
- Türkçe gibi eklemeli dillerde daha önce görülmemiş çekimleri (örn. 'avcılarımız',
  'nerfleyelim', 'sunaklarda') anlamlı alt-parçalara bölerek Transformer modeline aktarmak.
- Token düzeyinde BIO Slot etiketlerini alt-kelime (subword) hizalamasına uygun biçimde
  (ilk alt-parçaya gerçek BIO etiketi, devam alt-parçalarına ignore_index=-100) haritalamak.
"""

from collections import Counter
from nlp_utils import clean_words


class SimpleBPETokenizer:
    SPECIAL_TOKENS = ["<PAD>", "<UNK>", "<CLS>", "<SEP>"]

    def __init__(self, vocab_size=450):
        self.target_vocab_size = vocab_size
        self.merges = []  # Sıralı (token_a, token_b) birleştirme kuralları
        self.token2idx = {tok: i for i, tok in enumerate(self.SPECIAL_TOKENS)}
        self.idx2token = {i: tok for i, tok in enumerate(self.SPECIAL_TOKENS)}
        self._word_cache = {}

    def _get_pair_stats(self, word_freqs):
        pairs = Counter()
        for word_tuple, freq in word_freqs.items():
            for i in range(len(word_tuple) - 1):
                pairs[(word_tuple[i], word_tuple[i + 1])] += freq
        return pairs

    def _merge_pair(self, pair, word_freqs):
        new_word_freqs = {}
        a, b = pair
        merged = a + b
        for word_tuple, freq in word_freqs.items():
            new_tuple = []
            i = 0
            while i < len(word_tuple):
                if i < len(word_tuple) - 1 and word_tuple[i] == a and word_tuple[i + 1] == b:
                    new_tuple.append(merged)
                    i += 2
                else:
                    new_tuple.append(word_tuple[i])
                    i += 1
            new_word_freqs[tuple(new_tuple)] = freq
        return new_word_freqs

    def fit(self, texts):
        """Verilen Türkçe metin derlemi üzerinde BPE birleştirme kurallarını öğrenir."""
        raw_word_counts = Counter()
        for text in texts:
            for w in clean_words(text):
                raw_word_counts[w] += 1

        # Her kelimeyi karakterlere ayırıp sonuna kelime-sonu işareti (</w>) ekle
        word_freqs = {}
        alphabet = set()
        for w, freq in raw_word_counts.items():
            chars = tuple(list(w) + ["</w>"])
            word_freqs[chars] = freq
            alphabet.update(chars)

        self.token2idx = {tok: i for i, tok in enumerate(self.SPECIAL_TOKENS)}
        for ch in sorted(alphabet):
            if ch not in self.token2idx:
                self.token2idx[ch] = len(self.token2idx)

        self.merges = []
        while len(self.token2idx) < self.target_vocab_size:
            pairs = self._get_pair_stats(word_freqs)
            if not pairs:
                break
            best_pair, best_freq = pairs.most_common(1)[0]
            if best_freq < 2:
                break
            word_freqs = self._merge_pair(best_pair, word_freqs)
            self.merges.append(best_pair)
            merged_tok = best_pair[0] + best_pair[1]
            if merged_tok not in self.token2idx:
                self.token2idx[merged_tok] = len(self.token2idx)

        self.idx2token = {i: tok for tok, i in self.token2idx.items()}
        self._word_cache = {}
        return self

    def tokenize_word(self, word):
        """Tek bir kelimeyi öğrenilmiş BPE kurallarıyla alt-kelimelere böler (önbellekli)."""
        if not word:
            return []
        if word in self._word_cache:
            return self._word_cache[word]
        symbols = list(word) + ["</w>"]
        for a, b in self.merges:
            i = 0
            new_symbols = []
            while i < len(symbols):
                if i < len(symbols) - 1 and symbols[i] == a and symbols[i + 1] == b:
                    new_symbols.append(a + b)
                    i += 2
                else:
                    new_symbols.append(symbols[i])
                    i += 1
            symbols = new_symbols
            if len(symbols) == 1:
                break
        self._word_cache[word] = symbols
        return symbols

    def encode_with_alignment(self, text, word_slots=None, slot2idx=None, max_len=32):
        """
        Cümleyi BPE alt-kelime ID'lerine dönüştürür.
        Eğer kelime düzeyinde BIO slotları verildiyse, her kelimenin ilk alt-parçasına
        gerçek slot ID'sini, devam parçalarına -100 (ignore_index) atar.
        """
        words = clean_words(text)
        unk_id = self.token2idx["<UNK>"]
        pad_id = self.token2idx["<PAD>"]
        cls_id = self.token2idx["<CLS>"]

        input_ids = [cls_id]
        subword_tokens = ["<CLS>"]
        word_ids = [-1]  # Hangi alt-kelimenin hangi orijinal kelimeye ait olduğunu izler
        aligned_slots = [-100]

        for w_idx, w in enumerate(words):
            subwords = self.tokenize_word(w)
            slot_id = slot2idx.get(word_slots[w_idx], 0) if (word_slots is not None and slot2idx is not None and w_idx < len(word_slots)) else -100
            for s_idx, sw in enumerate(subwords):
                if len(input_ids) >= max_len:
                    break
                input_ids.append(self.token2idx.get(sw, unk_id))
                subword_tokens.append(sw)
                word_ids.append(w_idx)
                # Sadece kelimenin ilk alt-parçası BIO slot etiketi taşır
                aligned_slots.append(slot_id if s_idx == 0 else -100)

        seq_len = len(input_ids)
        pad_len = max(0, max_len - seq_len)
        attention_mask = [1] * seq_len + [0] * pad_len
        input_ids = input_ids + [pad_id] * pad_len
        aligned_slots = aligned_slots + [-100] * pad_len

        return {
            "input_ids": input_ids[:max_len],
            "attention_mask": attention_mask[:max_len],
            "slot_ids": aligned_slots[:max_len],
            "tokens": subword_tokens[:max_len],
            "words": words,
            "word_ids": word_ids[:max_len],
        }

    def to_dict(self):
        return {
            "target_vocab_size": self.target_vocab_size,
            "merges": self.merges,
            "token2idx": self.token2idx,
        }

    @classmethod
    def from_dict(cls, data):
        obj = cls(vocab_size=data["target_vocab_size"])
        obj.merges = [tuple(m) for m in data["merges"]]
        obj.token2idx = data["token2idx"]
        obj.idx2token = {int(i): tok for tok, i in obj.token2idx.items()}
        return obj

    @property
    def vocab_size(self):
        return len(self.token2idx)
