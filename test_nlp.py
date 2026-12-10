"""
Echophobia AI Copilot v3 — Uçtan Uca Boru Hattı Testi (Hybrid NLU + RAG + Telemetry)
"""

from chat import EchophobiaChatbot


def run_tests():
    bot = EchophobiaChatbot(auto_sync=False)

    test_queries = [
        "bizim avcılar son oyunlarda yüzde kaç galip gelmiş",
        "kaçanlar haritada en çok nerede ölüyor ölüm bölgesi neresi",
        "oyuncular decoy ve batarya kullanıyor mu sunak minigamesi nasıl",
        "construction haritasında avcının pounce ve sonic scream yeteneği çok mu güçlü",
        "yerdeki arkadaşını kurtarma girişimleri başarılı oluyor mu",
        "kaçanlara sis bombası ya da kalkan eklesek nasıl olur",
        "bence kaçanlar kalp atışı sesini duyunca aşırı panikliyor",
        "akşama ne yemek yiyelim sence",
    ]

    print("=" * 78)
    print("  ECHOPHOBIA AI COPILOT v3 — HİBRİT NLU + RAG + TELEMETRİ TEST RAPORU")
    print("=" * 78)

    for q in test_queries:
        ans, trace = bot.respond_with_trace(q)
        nlu = trace["nlu"]
        first_line = ans.strip().split("\n")[0]
        print(f"\n[Soru]      : {q}")
        print(f"[NLU]       : {nlu['intent']} (Güven: %{nlu['confidence']*100:.1f} | Semantik Sim: {nlu['semantic_sim']})")
        print(f"[Slotlar]   : {nlu['entities']}")
        print(f"[RAG Top-2] : {[(c['title'][:36], c['score']) for c in trace['rag_chunks'][:2]]}")
        print(f"[Motor]     : {trace['engine']}")
        print(f"[Yanıt]     : {first_line}")


if __name__ == "__main__":
    run_tests()
