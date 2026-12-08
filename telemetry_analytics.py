"""
Echophobia Telemetri Görselleştirme ve Raporlama Modülü
-------------------------------------------------------
cloud_data_loader.py tarafından hesaplanan canlı telemetri verileri üzerinden
literatüre dayalı 3 yüksek çözünürlüklü akademik grafik üretir (results/ klasörü):

  1. telemetry_heatmap_hotspots.png : Construction Haritası 2B Ölüm Isı Haritası,
     K-Means Ölüm Bölgeleri (Hotspots) ve Kurtarma Kümeleri (Gagné et al., 2011; Balance & Flow Maps)
  2. telemetry_early_game_snowball.png : İlk 60 Sn Düşürülme / Sunak Etkisi +
     Random Forest Maç Sonucu Özellik Önemi (Machairidis, 2021)
  3. telemetry_items_objectives.png : Eşya (Decoy/Batarya/Vault), Sunak Minigame
     ve Kurtarma Girişimi Tamamlama Analizi
"""

import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from cloud_data_loader import get_telemetry_stats

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def plot_spatial_heatmap(stats):
    hs = stats["hotspots"]
    downed = np.array(hs["downed_coords"])
    rescues = np.array(hs["rescue_coords"]) if hs["rescue_coords"] else np.empty((0, 3))
    clusters = hs["clusters"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.6))

    # Sol: 2D Yoğunluk Isı Haritası (Hexbin / Histogram2D)
    hb = ax1.hexbin(downed[:, 0], downed[:, 2], gridsize=18, cmap="inferno", mincnt=1)
    plt.colorbar(hb, ax=ax1, label="Düşürülme Yoğunluğu")
    ax1.set_title("Construction Haritası — Ölüm Isı Haritası (Heatmap)", fontsize=11.5, fontweight="bold")
    ax1.set_xlabel("X Koordinatı (m)")
    ax1.set_ylabel("Z Koordinatı (m)")
    ax1.grid(True, linestyle="--", alpha=0.3)

    # Sağ: K-Means Ölüm Bölgeleri (Hotspots) + Kurtarma Noktaları
    ax2.scatter(downed[:, 0], downed[:, 2], c="#E63946", alpha=0.45, s=28, label=f"Düşürülme (n={len(downed)})")
    if len(rescues) > 0:
        ax2.scatter(rescues[:, 0], rescues[:, 2], c="#2A9D8F", alpha=0.55, s=30, marker="^", label=f"Kurtarma (n={len(rescues)})")

    for c in clusters:
        ax2.scatter(c["center_x"], c["center_z"], c="#FFD166", edgecolors="#1D3557", s=260, linewidth=2, zorder=5)
        ax2.annotate(
            f"#{c['rank']} (%{c['share_pct']})\n{c['zone_label']}",
            xy=(c["center_x"], c["center_z"]),
            xytext=(8, 8),
            textcoords="offset points",
            fontsize=8,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#1D3557", alpha=0.9),
            zorder=6,
        )

    ax2.set_title("K-Means Ölüm Bölgeleri (Hotspots) & Kurtarma Kümeleri", fontsize=11.5, fontweight="bold")
    ax2.set_xlabel("X Koordinatı (m)")
    ax2.set_ylabel("Z Koordinatı (m)")
    ax2.grid(True, linestyle="--", alpha=0.3)
    ax2.legend(loc="lower right", fontsize=8.5)

    plt.suptitle("Mekânsal Telemetri & Denge Analizi (Gagné 2011; Balance & Flow Maps)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "telemetry_heatmap_hotspots.png"), dpi=200)
    plt.close()


def plot_early_game_and_rf(stats):
    eg = stats["early_game"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2))

    # Sol: Erken Oyun Snowball Etkisi
    cats = [
        f"İlk 60sn\nDüşürme VAR\n(n={eg['early_downed_match_count']})",
        f"İlk 60sn\nDüşürme YOK\n(n={eg['late_or_no_downed_match_count']})",
        f"Sunak Teslimi\n>= 1\n(n={eg['with_altar_match_count']})",
        "Sunak Teslimi\n= 0",
    ]
    vals = [
        eg["early_downed_hunter_wr"],
        eg["late_or_no_downed_hunter_wr"],
        eg["with_altar_runner_wr"],
        eg["no_altar_runner_wr"],
    ]
    bar_colors = ["#D62828", "#F77F00", "#2A9D8F", "#457B9D"]
    bars = ax1.bar(cats, vals, color=bar_colors, edgecolor="#222222", width=0.58)
    for b, lbl in zip(bars, ["Hunter WR", "Hunter WR", "Runner WR", "Runner WR"]):
        h = b.get_height()
        ax1.annotate(f"%{h:.1f}\n({lbl})", xy=(b.get_x() + b.get_width() / 2, h),
                     xytext=(0, 4), textcoords="offset points", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax1.set_ylim(0, 115)
    ax1.set_ylabel("Kazanma Oranı (%)", fontweight="bold")
    ax1.set_title("Erken Oyun Olaylarının Maç Sonucuna Etkisi", fontsize=11.5, fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.4)

    # Sağ: Random Forest Özellik Önemi (Machairidis 2021)
    imp = eg.get("feature_importances", {})
    f_names = list(imp.keys())[::-1]
    f_vals = list(imp.values())[::-1]
    y_pos = np.arange(len(f_names))
    bars2 = ax2.barh(y_pos, f_vals, color="#2E5EAA", edgecolor="#1D3557")
    for b in bars2:
        w = b.get_width()
        ax2.annotate(f"%{w:.1f}", xy=(w, b.get_y() + b.get_height() / 2),
                     xytext=(4, 0), textcoords="offset points", va="center", fontsize=8.5, fontweight="bold")

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(f_names, fontsize=9)
    ax2.set_xlim(0, max(f_vals) * 1.22 if f_vals else 50)
    ax2.set_xlabel("Özellik Önemi (%)", fontweight="bold")
    ax2.set_title(f"Random Forest Maç Sonucu Tahmini (5-Fold Acc: %{eg['rf_cv_accuracy']})", fontsize=11.5, fontweight="bold")
    ax2.grid(axis="x", linestyle="--", alpha=0.4)

    plt.suptitle("Erken Oyun Dinamikleri ve Özellik Önemi Analizi (Machairidis 2021)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "telemetry_early_game_snowball.png"), dpi=200)
    plt.close()


def plot_items_and_objectives(stats):
    io = stats["items_objectives"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8))

    # Sol: Eşya & Hareket Sayıları
    labels1 = ["Batarya\nToplama", "Batarya\nBırakma", "Decoy\nToplama", "Decoy\nFırlatma", "Vault\n(Atlama)"]
    vals1 = [io["battery_pickups"], io["battery_drops"], io["decoy_pickups"], io["decoy_throws"], io["vault_count"]]
    colors1 = ["#2A9D8F", "#8AB17D", "#E9C46A", "#F4A261", "#457B9D"]
    b1 = ax1.bar(labels1, vals1, color=colors1, edgecolor="#222222", width=0.58)
    for b in b1:
        h = b.get_height()
        ax1.annotate(f"{int(h)}", xy=(b.get_x() + b.get_width() / 2, h),
                     xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax1.set_title("Eşya ve Çevresel Etkileşim Sayıları", fontsize=11.5, fontweight="bold")
    ax1.set_ylabel("Toplam Olay Sayısı", fontweight="bold")
    ax1.set_ylim(0, max(vals1) * 1.18 if vals1 else 10)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)

    # Sağ: Başarı & Tamamlama Yüzdeleri (Sunak Minigame & Kurtarma)
    labels2 = [
        f"Sunak Minigame\nTamamlama\n({io['minigame_completes']}/{io['minigame_starts']})",
        f"Minigame Adım\nİsabeti\n({io['minigame_step_success']}/{io['minigame_step_success']+io['minigame_step_fail']})",
        f"Kurtarma Girişimi\nTamamlama\n({stats['rescue_completes']}/{stats['rescue_starts']})",
    ]
    vals2 = [io["minigame_completion_rate"], io["minigame_step_accuracy"], stats["rescue_completion_rate"]]
    colors2 = ["#264653", "#2A9D8F", "#E76F51"]
    b2 = ax2.bar(labels2, vals2, color=colors2, edgecolor="#222222", width=0.52)
    for b in b2:
        h = b.get_height()
        ax2.annotate(f"%{h:.1f}", xy=(b.get_x() + b.get_width() / 2, h),
                     xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    ax2.set_title("Görev ve Takım Oyunu Başarı Oranları", fontsize=11.5, fontweight="bold")
    ax2.set_ylabel("Başarı Oranı (%)", fontweight="bold")
    ax2.set_ylim(0, 112)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)

    plt.suptitle(f"Echophobia Eşya, Sunak ve Kurtarma Telemetrisi ({stats['total_matches']} Benzersiz Maç)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "telemetry_items_objectives.png"), dpi=200)
    plt.close()


def main():
    stats = get_telemetry_stats(auto_sync=False)
    if not stats:
        print("[Hata] Telemetri verisi okunamadı.")
        return

    plot_spatial_heatmap(stats)
    plot_early_game_and_rf(stats)
    plot_items_and_objectives(stats)

    # Koordinat ham dizilerini dışarıda bırakarak temiz özet JSON kaydet
    summary = {k: v for k, v in stats.items() if k != "hotspots"}
    summary["hotspots_summary"] = stats["hotspots"]["clusters"]
    with open(os.path.join(RESULTS_DIR, "telemetry_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"[Tamamlandı] 3 telemetri analitik grafiği ve telemetry_summary.json -> {RESULTS_DIR}")


if __name__ == "__main__":
    main()
