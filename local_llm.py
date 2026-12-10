"""
Echophobia AI Copilot — Yerel Nicemlenmiş Dil Modeli (Local Quantized LLM),
Araç Çıktısı Bağlama ve Çıktı Doğrulama (Output Verification) Modülü
---------------------------------------------------------------------------
Hands-On Large Language Models:
  - Bölüm 3: Decoding / Sampling (temperature=0.2, top_p=0.85, repeat_penalty=1.25)
  - Bölüm 6: Prompt Engineering & Output Verification (Sayısal Halüsinasyon Doğrulayıcı)
  - Bölüm 7: Quantized Local Models (Ollama), Focused Tool Grounding & Sliding-Window Memory
  - Bölüm 8: RAG Grounding
"""

import re
import requests


PREFERRED_MODELS = [
    "qwen2.5:7b",
    "gemma3:4b",
    "gemma2:9b",
    "qwen2.5:3b",
    "llama3.2:3b",
    "gemma2:2b",
    "mistral",
]


class LocalQuantizedLLM:
    def __init__(
        self,
        base_url="http://127.0.0.1:11434",
        model_name=None,
        max_memory_turns=2,
        temperature=0.2,
        top_p=0.85,
    ):
        self.base_url = base_url.rstrip("/")
        self.model_name = model_name
        self.max_memory_turns = max_memory_turns
        self.temperature = temperature
        self.top_p = top_p
        self.history = []
        self.available = False
        self.installed_models = []
        self.refresh_status()

    def refresh_status(self):
        """Yerel Ollama servisinin çalışıp çalışmadığını ve yüklü modelleri kontrol eder."""
        try:
            r = requests.get(f"{self.base_url}/api/tags", timeout=2)
            r.raise_for_status()
            models = [m.get("name", "") for m in r.json().get("models", [])]
            self.installed_models = models
            if not models:
                self.available = False
                return False

            if self.model_name and self.model_name in models:
                self.available = True
                return True

            for pref in PREFERRED_MODELS:
                for inst in models:
                    if inst == pref or inst.startswith(pref):
                        self.model_name = inst
                        self.available = True
                        return True

            self.model_name = models[0]
            self.available = True
            return True
        except Exception:
            self.available = False
            self.installed_models = []
            return False

    def clear_memory(self):
        self.history = []

    def add_turn(self, user_text, assistant_text):
        self.history.append({"role": "user", "content": user_text})
        self.history.append({"role": "assistant", "content": assistant_text})
        max_msgs = self.max_memory_turns * 2
        if len(self.history) > max_msgs:
            self.history = self.history[-max_msgs:]

    def _build_system_prompt(self, focused_fact, rag_chunks, style_hint="normal"):
        style_rule = (
            "Çok kısa yanıt ver: en fazla 1-2 net cümle."
            if style_hint == "short"
            else "Detaylı ve açıklayıcı yanıt ver (2 kısa paragraf, oyun tasarımı yorumuyla birlikte)."
            if style_hint == "long"
            else "Kısa, doğrudan ve doğal Türkçe ile yanıt ver (2-4 cümle). Gereksiz başlık/madde yığını yapma."
        )

        rag_section = ""
        if rag_chunks:
            rag_lines = "\n".join(f"- {c['content']}" for c in rag_chunks)
            rag_section = f"\n[EK OYUN BİLGİSİ (RAG)]\n{rag_lines}\n"

        return (
            "Sen Echophobia oyununun Türkçe yapay zeka oyun tasarımı asistanısın.\n\n"
            "[OYUNUN TEMEL GERÇEKLERİ]\n"
            "- Echophobia 1v3 asimetrik korku oyunudur: 1 Hunter (kör/sesle avlanan Avcı) ve 3 Runner (sessiz Kaçan).\n"
            "- Harita: Construction (Şantiye — Bodrum, Zemin Kat, Üst Kat/İskele).\n"
            "- Amaç: Runner'lar 5 adet Batarya bulup Ritüel Sunağına takar (5/5). 5/5 olunca Vinç Kapısı açılır ve kaçarlar.\n"
            "- Terimler: Sunak = batarya takılan yer. Vault = engelden atlama (bataryayla ilgisiz). Decoy = sahte ses tuzağı.\n\n"
            "[BU SORU İÇİN PYTHON TELEMETRİ ARACININ HESAPLADIĞI KESİN GERÇEKLER]\n"
            f"{focused_fact}\n"
            f"{rag_section}\n"
            "[KESİN KURALLAR]\n"
            f"1. {style_rule}\n"
            "2. Yukarıdaki [KESİN GERÇEKLER] bölümündeki sayıları BİREBİR ve AYNEN kullan; ASLA başka sayı/yüzde uydurma veya yeni toplama-çıkarma yapma!\n"
            "3. Kendini tekrar etme ve garip çeviri kelimeler kullanma; sade, düzgün Türkçe konuş.\n"
        )

    def _verify_numbers(self, generated_text, allowed_numbers, required_numbers):
        """
        Hands-On LLMs Bölüm 6 (Output Verification):
        3B modelin sayı uydurmasını (halüsinasyon) veya temel gerçeği atlamasını yakalar.
        Eğer cevapta izin verilmeyen uydurma bir istatistik sayısı varsa veya zorunlu
        sayı eksikse False döner.
        """
        if not required_numbers:
            return True

        # Metindeki tüm sayıları (tam ve ondalıklı) çıkar
        found_nums = set(re.findall(r"\d+(?:\.\d+)?", generated_text))

        # Zorunlu ana sayılardan en az biri cevapta mutlaka geçmeli
        for req in required_numbers:
            if str(req) not in found_nums:
                return False

        # İzin verilen sayılar kümesi (sabit oyun sayıları 1, 2, 3, 4, 5, 60 + araç çıktısındaki sayılar)
        safe_set = {"0", "1", "2", "3", "4", "5", "60"} | {str(x) for x in allowed_numbers}
        bogus = [n for n in found_nums if n not in safe_set]
        if bogus:
            return False
        return True

    def generate(
        self,
        user_query,
        focused_fact,
        rag_chunks=None,
        style_hint="normal",
        allowed_numbers=None,
        required_numbers=None,
        use_history=True,
    ):
        """
        Yerel Ollama üzerinden odaklanmış araç çıktısıyla yanıt üretir ve
        Output Verification ile sayısal doğruluğu denetler.
        Dönen değer: (yanıt_metni_veya_None, doğrulama_geçti_mi)
        """
        if not self.available:
            if not self.refresh_status():
                return None, False

        system_prompt = self._build_system_prompt(focused_fact, rag_chunks or [], style_hint=style_hint)
        messages = [{"role": "system", "content": system_prompt}]
        if use_history and self.history:
            messages.extend(self.history)
        messages.append({"role": "user", "content": user_query})

        payload = {
            "model": self.model_name,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": self.temperature,
                "top_p": self.top_p,
                "repeat_penalty": 1.25,
                "num_predict": 480 if style_hint != "short" else 160,
            },
        }

        try:
            resp = requests.post(f"{self.base_url}/api/chat", json=payload, timeout=90)
            resp.raise_for_status()
            answer = resp.json().get("message", {}).get("content", "").strip()
            if not answer:
                return None, False

            # Output Verification (Sayısal Halüsinasyon Kontrolü)
            verified = self._verify_numbers(
                answer, allowed_numbers or [], required_numbers or []
            )
            return answer, verified
        except Exception:
            self.available = False
        return None, False
