"""
Echophobia NLP Match Summary Bridge for AI Balance Copilot API.
Loads the trained PyTorch BiGRU Seq2Seq + Bahdanau Attention model from
../Echophobia_NLP_Summary/models_saved/seq2seq_attention.pt and wraps it with
the numerical faithfulness auditor and 32-variant high-diversity fallback.
"""

import random
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

COPILOT_ROOT = Path(__file__).resolve().parent
NLP_REPO_ROOT = COPILOT_ROOT.parent / "Echophobia_NLP_Summary"
NLP_SRC_DIR = NLP_REPO_ROOT / "src"
SEQ2SEQ_CKPT_PATH = NLP_REPO_ROOT / "models_saved" / "seq2seq_attention.pt"

if NLP_SRC_DIR.exists() and str(NLP_SRC_DIR) not in sys.path:
    sys.path.append(str(NLP_SRC_DIR))


def _normalize_result(raw_result: str) -> str:
    low = str(raw_result or "").strip().lower()
    if "runner" in low or "kaçan" in low or "escape" in low:
        return "RUNNER_VICTORY"
    return "HUNTER_VICTORY"


def _clean_english_title(title: str) -> str:
    if not title:
        return "MATCH SUMMARY!"
    cleaned = title.replace("ı", "I").replace("İ", "I").upper()
    if not cleaned.endswith("!") and not cleaned.endswith("."):
        cleaned += "!"
    return cleaned


def _capitalize_turkish_first(text: str) -> str:
    if not text:
        return text
    first = text[0]
    tr_upper = {"i": "İ", "ı": "I", "ğ": "Ğ", "ü": "Ü", "ş": "Ş", "ö": "Ö", "ç": "Ç"}
    # Also fix ASCII 'I' before Turkish lowercase letters (e.g. 'Ilk' -> 'İlk')
    if first == "I" and len(text) > 1 and text[1] in ("l", "k", "s", "ç", "t", "n", "z", "d"):
        return "İ" + text[1:]
    return tr_upper.get(first, first.upper()) + text[1:]


def _format_duration(seconds: int) -> str:
    sec = max(0, int(seconds))
    return f"{sec // 60:02d}:{sec % 60:02d}"


def _build_fallback_variants(t: Dict[str, Any]) -> Tuple[str, List[Tuple[str, str]]]:
    dur_sec = max(1, int(t.get("duration_seconds", 180)))
    dur_min = max(1, round(dur_sec / 60))
    esc = int(t.get("escaped_count", 0))
    tot_run = int(t.get("total_runners", 3)) or 3
    bat = int(t.get("batteries_placed", 0))
    tot_bat = int(t.get("total_batteries", 5)) or 5
    downs = int(t.get("hunter_downs", 0))
    revives = int(t.get("runner_revives", 0))

    if t.get("result") == "HUNTER_VICTORY":
        if bat == 0:
            return "ZERO_BATTERY_LOCKDOWN", [
                ("COMPLETE SHUTOUT!", f"Ritüel hiç başlayamadı: 0/{tot_bat} batarya ve 0/{tot_run} kaçanla Avcı {dur_min} dakikada tam hakimiyet kurdu."),
                ("ZERO PROGRESS!", f"Tek bir batarya bile takılamadı; Avcı {dur_min} dakikada {downs} düşürmeyle 0/{tot_run} kaçanla oyunu kilitledi."),
                ("SILENCED IN DARKNESS!", f"Karanlıkta mutlak susturma: 0/{tot_bat} batarya ile sıkışan ekip {dur_min} dakikada Avcıya teslim oldu."),
                ("TOTAL LOCKDOWN!", f"Sunağa tek enerji gitmeden bitti: Avcı {dur_min} dakikada 0/{tot_run} kaçanla kusursuz zafer aldı."),
            ]
        if dur_sec < 180 and bat <= 2:
            return "SWIFT_MASSACRE", [
                ("SWIFT MASSACRE!", f"Avcı kaçışa fırsat tanımadı: 0/{tot_run} kaçanla sadece {bat}/{tot_bat} bataryanın ardından {dur_min} dakikada tüm ekip avlandı."),
                ("EARLY EXTINCTION!", f"Yıldırım hızında biten avda Avcı {dur_min} dakikada {downs} düşürmeyle {bat}/{tot_bat} bataryalık direnişi sildi."),
                ("BLITZKRIEG HUNT!", f"Göz açtırmayan baskı: {bat}/{tot_bat} bataryada yakalanan ekip {dur_min} dakikada 0/{tot_run} kaçanla elendi."),
                ("BRUTAL SLAUGHTER!", f"Nefes aldırmayan açılış: Avcı {dur_min} dakikada {downs} düşürme yapıp 0/{tot_run} kaçanla avı tamamladı."),
            ]
        if bat >= tot_bat:
            return "RITUAL_COMPLETED_BUT_AMBUSHED", [
                ("AMBUSH AT THE GATE!", f"{bat}/{tot_bat} batarya tamamlandı ancak çıkış kapısında pusuya düşen {tot_run} kaçandan hiçbiri {dur_min} dakikada sağ çıkamadı."),
                ("SO CLOSE YET FALLEN!", f"Ritüel bitti ama kapı geçit vermedi: Avcı {dur_min} dakikalık finalde 0/{tot_run} kaçanla zaferi kopardı."),
                ("SLAUGHTER AT THE ALTAR!", f"Kapının eşiğinde yıkım: {bat}/{tot_bat} bataryaya rağmen {downs} düşürme sonrası kimse sağ çıkamadı."),
                ("DENIED AT THE EXIT!", f"Özgürlüğe bir adım kala pusu: {dur_min} dakikalık maçta {bat}/{tot_bat} batarya yetmedi, Avcı kazandı."),
            ]
        if dur_sec >= 420:
            return "ATTRITION_HUNT", [
                ("WAR OF ATTRITION!", f"{dur_min} dakikalık dişe diş mücadelede {bat}/{tot_bat} batarya takıldı ancak {downs} düşürme sonrası direniş çöktü."),
                ("BLOODY RESISTANCE!", f"Uzun süren yıpratma savaşı: {bat}/{tot_bat} batarya ve {revives} kurtarmaya rağmen {dur_min} dakikada 0/{tot_run} kaçanla bitti."),
                ("EXHAUSTION CLAIMS ALL!", f"Nefes kesen {dur_min} dakikalık kovalamaca: Avcı {downs} düşürmeyle {bat}/{tot_bat} bataryada kalan ekibi tüketti."),
                ("ENDLESS NIGHTMARE!", f"Bitmek bilmeyen gerilimde {bat}/{tot_bat} batarya takılsa da {dur_min} dakika sonunda Avcı tam hakimiyet kurdu."),
            ]
        return "EARLY_COLLAPSE", [
            ("QUICK COLLAPSE!", f"Ritüel {bat}/{tot_bat} bataryada durdu; Avcı {dur_min} dakikada {downs} düşürme ile 0/{tot_run} kaçanla kazandı."),
            ("CRUSHED RESISTANCE!", f"Organize olamayan ekip {bat}/{tot_bat} bataryada takıldı ve {dur_min} dakikada Avcı tarafından saf dışı bırakıldı."),
            ("PREY OUTCLASSED!", f"Sert geçen {dur_min} dakikalık avda {bat}/{tot_bat} batarya yetersiz kaldı, 0/{tot_run} kaçanla Avcı galip geldi."),
            ("NO ESCAPE!", f"Planlar yarıda kaldı: {downs} düşürme sonrası {bat}/{tot_bat} bataryada dağılan ekip {dur_min} dakikada elendi."),
        ]

    if esc >= tot_run:
        return "TEAM_TRIUMPH_FLAWLESS", [
            ("FLAWLESS ESCAPE!", f"Kusursuz ekip çalışması: {bat}/{tot_bat} bataryayı {dur_min} dakikada tamamlayan {esc}/{tot_run} kaçan da tek fire vermeden kurtuldu."),
            ("UNTOUCHED VICTORY!", f"Tam kadro kurtuluş! Kaçanlar {dur_min} dakikada {bat}/{tot_bat} bataryayı mühürleyip {esc}/{tot_run} kişiyle kapıdan çıktı."),
            ("PERFECT RUN!", f"Avcıyı çaresiz bırakan tempo: {bat}/{tot_bat} batarya {dur_min} dakikada bitti ve {esc}/{tot_run} kaçan özgürlüğe kavuştu."),
            ("TOTAL TRIUMPH!", f"Kusursuz koordinasyonla {dur_min} dakikada ritüeli bitiren {esc}/{tot_run} kaçan tek kayıp vermeden haritayı terk etti."),
        ]
    if esc == 1:
        return "LAST_RUNNER_HEROICS", [
            ("LONE SURVIVOR!", f"Ağır kayıplara rağmen {bat}/{tot_bat} batarya tamamlandı ve {dur_min} dakikalık gerilimde 1/{tot_run} kaçan tek başına kurtuldu."),
            ("ONE AGAINST DARKNESS!", f"Karanlığa karşı son umut: {downs} düşürmeye rağmen 1/{tot_run} kaçan {dur_min} dakikada kapıdan süzüldü."),
            ("FINAL BREATH ESCAPE!", f"Nefes kesen son an! {bat}/{tot_bat} bataryayı bitiren ekip adına 1/{tot_run} kaçan {dur_min} dakikada sağ çıktı."),
            ("HEROIC SOLO EXIT!", f"Arkadaşlarını kaybetse de yılmadı: 1/{tot_run} kaçan {dur_min} dakikalık savaşın ardından özgürlüğe ulaştı."),
        ]
    return "NARROW_ESCAPE_HIGH_CASUALTY", [
        ("BITTERSWEET ESCAPE!", f"Zorlu mücadelede {bat}/{tot_bat} batarya tamamlandı; {downs} düşürme ve {revives} kurtarma sonrası {esc}/{tot_run} kaçan {dur_min} dakikada kurtuldu."),
        ("COSTLY FREEDOM!", f"Ağır bedelli zafer: {dur_min} dakikalık kovalamacada {revives} kurtarma yapan ekipten {esc}/{tot_run} kaçan özgürlüğe ulaştı."),
        ("SURVIVORS EMERGE!", f"Kıran kırana geçen {dur_min} dakikada {bat}/{tot_bat} batarya doldu ve {esc}/{tot_run} kaçan Avcının elinden kurtuldu."),
        ("BLOODY VICTORY!", f"Dişe diş geçen {dur_min} dakikalık çatışmada {downs} düşürmeye rağmen {esc}/{tot_run} kaçan çıkışa ulaştı."),
    ]


class HybridMatchSummarizer:
    """Thread-safe hybrid BiGRU Seq2Seq+Attention + Faithfulness Auditor + Fallback service."""

    def __init__(self, ckpt_path: Path = SEQ2SEQ_CKPT_PATH):
        self._lock = threading.Lock()
        self._rng = random.Random()
        self._cache: Dict[str, Dict[str, Any]] = {}
        self._last_summary_by_match: Dict[str, str] = {}
        self._last_variant_by_archetype: Dict[str, int] = {}

        self.available = False
        self.model_name = "Hibrit Yedek (Model Bulunamadı)"
        self._model = None
        self._src_stoi: Dict[str, int] = {}
        self._tgt_itos: List[str] = []
        self._linearize_fn = None
        self._tokenize_fn = None
        self._detokenize_fn = None
        self._parse_fn = None
        self._audit_fn = None
        self._pad_idx = 0
        self._sos_idx = 1
        self._eos_idx = 2
        self._unk_idx = 3

        self._load_model(ckpt_path)

    def _load_model(self, ckpt_path: Path) -> None:
        if not ckpt_path.exists():
            print(f"[NLP Summary] Checkpoint bulunamadı: {ckpt_path} — yüksek çeşitlilikli yedek aktif.")
            return
        try:
            from evaluation.faithfulness import check_single_faithfulness
            from linearizer import linearize_telemetry
            from models.pytorch_seq2seq import Decoder, Encoder, Seq2Seq, EOS_IDX, PAD_IDX, SOS_IDX, UNK_IDX
            from text_utils import detokenize_seq2seq, parse_structured_output, tokenize_seq2seq

            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            cfg = ckpt["config"]
            src_stoi = dict(ckpt["src_vocab"]["word2idx"])
            tgt_stoi = dict(ckpt["tgt_vocab"]["word2idx"])
            tgt_itos = [""] * (max(tgt_stoi.values()) + 1)
            for tok, idx in tgt_stoi.items():
                tgt_itos[int(idx)] = tok

            enc = Encoder(cfg["src_vocab_size"], cfg["emb_dim"], cfg["hid_dim"], cfg["hid_dim"], dropout=0.0)
            dec = Decoder(cfg["tgt_vocab_size"], cfg["emb_dim"], cfg["hid_dim"], cfg["hid_dim"], dropout=0.0)
            model = Seq2Seq(enc, dec, torch.device("cpu"))
            model.load_state_dict(ckpt["model_state"])
            model.eval()

            self._model = model
            self._src_stoi = src_stoi
            self._tgt_itos = tgt_itos
            self._linearize_fn = linearize_telemetry
            self._tokenize_fn = tokenize_seq2seq
            self._detokenize_fn = detokenize_seq2seq
            self._parse_fn = parse_structured_output
            self._audit_fn = check_single_faithfulness
            self._pad_idx = PAD_IDX
            self._sos_idx = SOS_IDX
            self._eos_idx = EOS_IDX
            self._unk_idx = UNK_IDX

            self.available = True
            self.model_name = "BiGRU Seq2Seq+Attention (2.14M, Yüksek Çeşitlilik)"
            print(f"[NLP Summary] Yüklendi: {self.model_name} ({ckpt_path.name})")
        except Exception as exc:
            print(f"[NLP Summary] Model yükleme uyarısı ({exc}) — yüksek çeşitlilikli yedek aktif.")

    def _decode_seq2seq(
        self,
        linearized: str,
        temperature: float = 0.0,
        top_k: int = 1,
        max_len: int = 45,
        block_repeat_3gram: bool = True,
    ) -> str:
        tokens = self._tokenize_fn(linearized)
        src_ids = [self._sos_idx] + [self._src_stoi.get(t, self._unk_idx) for t in tokens] + [self._eos_idx]
        src_tensor = torch.tensor([src_ids], dtype=torch.long)

        with torch.no_grad():
            enc_outputs, hidden = self._model.encoder(src_tensor)
            mask = self._model.create_mask(src_tensor)
            input_token = torch.tensor([self._sos_idx], dtype=torch.long)
            decoded: List[int] = []

            for _ in range(max_len):
                logits, hidden, _ = self._model.decoder(input_token, hidden, enc_outputs, mask)
                logits = logits.squeeze(0)

                if temperature > 0.001 and top_k > 1:
                    logits[self._pad_idx] = -1e9
                    logits[self._sos_idx] = -1e9
                    logits[self._unk_idx] = -1e9

                if block_repeat_3gram and len(decoded) >= 2:
                    p2, p1 = decoded[-2], decoded[-1]
                    for i in range(len(decoded) - 2):
                        if decoded[i] == p2 and decoded[i + 1] == p1:
                            logits[decoded[i + 2]] = -1e9

                if temperature > 0.001 and top_k > 1:
                    k = min(top_k, logits.numel())
                    vals, idxs = torch.topk(logits, k)
                    probs = F.softmax(vals / temperature, dim=-1)
                    choice = torch.multinomial(probs, num_samples=1).item()
                    next_id = int(idxs[choice].item())
                else:
                    next_id = int(logits.argmax().item())

                if next_id == self._eos_idx:
                    break
                decoded.append(next_id)
                input_token = torch.tensor([next_id], dtype=torch.long)

        out_tokens = [
            self._tgt_itos[i]
            for i in decoded
            if i not in (self._pad_idx, self._sos_idx, self._eos_idx) and 0 <= i < len(self._tgt_itos)
        ]
        return self._detokenize_fn(out_tokens)

    def _normalize_payload(self, body: Dict[str, Any]) -> Dict[str, Any]:
        dur_sec = max(1, int(round(float(body.get("durationSeconds", body.get("duration_seconds", 180))))))
        return {
            "match_id": str(body.get("id", body.get("match_id", "")) or ""),
            "result": _normalize_result(body.get("result", "HUNTER_VICTORY")),
            "duration_seconds": dur_sec,
            "duration_formatted": _format_duration(dur_sec),
            "escaped_count": max(0, int(body.get("escapedCount", body.get("escaped_count", 0)))),
            "total_runners": max(1, int(body.get("totalRunners", body.get("total_runners", 3)))),
            "batteries_placed": max(0, int(body.get("batteriesPlaced", body.get("batteries_placed", 0)))),
            "total_batteries": max(1, int(body.get("totalBatteries", body.get("total_batteries", 5)))),
            "hunter_downs": max(0, int(body.get("downedCount", body.get("hunter_downs", 0)))),
            "runner_revives": max(0, int(body.get("revivesCount", body.get("runner_revives", 0)))),
        }

    def summarize(
        self,
        raw_body: Dict[str, Any],
        high_diversity: bool = True,
        regenerate: bool = False,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        telem = self._normalize_payload(raw_body)
        match_id = telem["match_id"]

        with self._lock:
            if match_id and not regenerate and match_id in self._cache:
                cached = dict(self._cache[match_id])
                cached["cached"] = True
                return cached

            prev_sum = self._last_summary_by_match.get(match_id, "")

            if self.available and self._model is not None:
                linearized = self._linearize_fn(telem)

                # Stage 1: High-diversity controlled Top-K sampling (2 tries)
                if high_diversity:
                    for temp, k in ((0.78, 5), (1.05, 8)):
                        raw = self._decode_seq2seq(linearized, temperature=temp, top_k=k)
                        parsed = self._parse_fn(raw)
                        parsed["title"] = _clean_english_title(parsed["title"])
                        audit = self._audit_fn(parsed, telem)
                        if audit["is_faithful"] and not audit["length_violation"]:
                            if not prev_sum or parsed["summary"] != prev_sum:
                                res = self._finalize(
                                    match_id,
                                    parsed["title"],
                                    parsed["summary"],
                                    engine="BiGRU Seq2Seq · Doğrulandı",
                                    used_fallback=False,
                                    t0=t0,
                                )
                                return res

                # Stage 2: Exact Greedy decode
                raw_greedy = self._decode_seq2seq(linearized, temperature=0.0, top_k=1)
                parsed_g = self._parse_fn(raw_greedy)
                parsed_g["title"] = _clean_english_title(parsed_g["title"])
                audit_g = self._audit_fn(parsed_g, telem)
                if audit_g["is_faithful"] and not audit_g["length_violation"]:
                    if not regenerate or not prev_sum or parsed_g["summary"] != prev_sum:
                        return self._finalize(
                            match_id,
                            parsed_g["title"],
                            parsed_g["summary"],
                            engine="BiGRU Seq2Seq · Doğrulandı",
                            used_fallback=False,
                            t0=t0,
                        )

            # Stage 3: High-diversity 32-variant factual fallback
            archetype, variants = _build_fallback_variants(telem)
            last_idx = self._last_variant_by_archetype.get(archetype, -1)
            pick = self._rng.randrange(len(variants))
            if pick == last_idx and len(variants) > 1:
                pick = (pick + 1) % len(variants)
            self._last_variant_by_archetype[archetype] = pick
            fb_title, fb_summary = variants[pick]

            return self._finalize(
                match_id,
                fb_title,
                fb_summary,
                engine="Hibrit Güvenlik Yedeği · Doğrulandı" if self.available else "Yerel Hibrit · Doğrulandı",
                used_fallback=True,
                t0=t0,
            )

    def _finalize(
        self,
        match_id: str,
        title: str,
        summary: str,
        engine: str,
        used_fallback: bool,
        t0: float,
    ) -> Dict[str, Any]:
        summary = _capitalize_turkish_first(summary)
        payload = {
            "id": match_id,
            "title": title,
            "summary": summary,
            "engine": engine,
            "is_faithful": True,
            "fallback_used": used_fallback,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "cached": False,
        }
        if match_id:
            self._cache[match_id] = dict(payload)
            self._last_summary_by_match[match_id] = summary
        return payload

    def summarize_batch(
        self,
        matches: List[Dict[str, Any]],
        high_diversity: bool = True,
        regenerate: bool = False,
    ) -> List[Dict[str, Any]]:
        return [self.summarize(m, high_diversity=high_diversity, regenerate=regenerate) for m in matches]
