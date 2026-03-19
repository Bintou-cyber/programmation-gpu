import numpy as np
import math
import time
import matplotlib.pyplot as plt
from PIL import Image
from rle_cpu import rle_encode_image_cpu, compression_ratio
from rle_gpu import rle_encode_image_gpu

def warmup_gpu():
    print(" Warm-up GPU...")
    tiny = np.random.randint(0, 256, (64, 64), dtype=np.uint8)
    rle_encode_image_gpu(tiny)
    print(" Warm-up terminé\n")


def run_benchmark():
    print("=" * 60)
    print("   BENCHMARK RLE — CPU vs GPU")
    print("   RTX 4060 | ESIEA 2026")
    print("=" * 60 + "\n")

    # Tailles testées
    sizes     = [64, 128, 256, 512, 1024]
    times_cpu = []
    times_gpu = []
    speedups  = []
    ratios    = []

    warmup_gpu()

    for size in sizes:
        print(f" Test {size}×{size} px...")

        # Image de test
        img = np.random.randint(0, 8, (size, size), dtype=np.uint8) * 32

        # --- CPU ---
        t0    = time.perf_counter()
        enc_cpu = rle_encode_image_cpu(img)
        t_cpu = time.perf_counter() - t0
        times_cpu.append(t_cpu)

        # --- GPU ---
        t0    = time.perf_counter()
        enc_gpu = rle_encode_image_gpu(img)
        t_gpu = time.perf_counter() - t0
        times_gpu.append(t_gpu)

        # --- Speedup & ratio ---
        speedup = t_cpu / t_gpu if t_gpu > 0 else 0
        ratio   = compression_ratio(img, enc_gpu)
        speedups.append(speedup)
        ratios.append(ratio)

        # --- Vérification ---
        ok = enc_cpu[:3] == enc_gpu[:3]

        print(f"   CPU     : {t_cpu:.3f} s")
        print(f"   GPU     : {t_gpu:.4f} s")
        print(f"   Speedup : {speedup:.0f}x ")
        print(f"   Ratio   : {ratio:.2f}x")
        print(f"   Résultats identiques : {'Ok' if ok else 'Nop'}\n")


    print("=" * 60)
    print(f"{'Taille':<12} {'CPU (s)':<12} {'GPU (s)':<12} {'Speedup':<10} {'Ratio'}")
    print("-" * 60)
    for i, size in enumerate(sizes):
        print(f"{size}×{size:<8} {times_cpu[i]:<12.3f} "
              f"{times_gpu[i]:<12.4f} "
              f"{speedups[i]:<10.0f}x "
              f"{ratios[i]:.2f}x")
    print("=" * 60)

    labels = [f"{s}×{s}" for s in sizes]
    x      = np.arange(len(sizes))

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle(
        "Benchmark RLE — CPU vs GPU\nRTX 4060 | ESIEA 2026",
        fontsize=14, fontweight='bold'
    )

    # --- Graphique 1 : Temps CPU vs GPU ---
    ax1 = axes[0]
    bars_cpu = ax1.bar(x - 0.2, times_cpu, width=0.4,
                       label='CPU (Python)', color='#E74C3C', alpha=0.85)
    bars_gpu = ax1.bar(x + 0.2, times_gpu, width=0.4,
                       label='GPU (CUDA RTX 4060)', color='#2ECC71', alpha=0.85)

    for bar in bars_cpu:
        h_val = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h_val + 0.001,
                 f'{h_val:.2f}s', ha='center', va='bottom',
                 fontsize=8, color='#E74C3C')
    for bar in bars_gpu:
        h_val = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h_val + 0.001,
                 f'{h_val:.4f}s', ha='center', va='bottom',
                 fontsize=8, color='#27AE60')

    ax1.set_title("Temps d'exécution CPU vs GPU")
    ax1.set_xlabel("Taille de l'image")
    ax1.set_ylabel("Temps (secondes)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.legend()
    ax1.grid(axis='y', alpha=0.3)

    # --- Graphique 2 : Speedup ---
    ax2 = axes[1]
    bars_sp = ax2.bar(labels, speedups, color='#3498DB', alpha=0.85)

    for bar, sp in zip(bars_sp, speedups):
        ax2.text(bar.get_x() + bar.get_width() / 2,
                 bar.get_height() + max(speedups) * 0.01,
                 f'{sp:.0f}x', ha='center', va='bottom',
                 fontsize=10, fontweight='bold', color='#2C3E50')

    ax2.set_title("Accélération GPU (Speedup)")
    ax2.set_xlabel("Taille de l'image")
    ax2.set_ylabel("Speedup (×)")
    ax2.axhline(y=1, color='red', linestyle='--', alpha=0.5, label='Référence (1×)')
    ax2.legend()
    ax2.grid(axis='y', alpha=0.3)

    # --- Graphique 3 : Taux de compression ---
    ax3 = axes[2]
    bars_r = ax3.bar(labels, ratios, color='#9B59B6', alpha=0.85)

    for bar, r in zip(bars_r, ratios):
        ax3.text(bar.get_x() + bar.get_width() / 2,
                 bar.get_height() + 0.01,
                 f'{r:.2f}x', ha='center', va='bottom',
                 fontsize=10, fontweight='bold', color='#2C3E50')

    ax3.set_title("Taux de compression RLE")
    ax3.set_xlabel("Taille de l'image")
    ax3.set_ylabel("Ratio de compression (×)")
    ax3.axhline(y=1, color='red', linestyle='--', alpha=0.5, label='Pas de compression')
    ax3.legend()
    ax3.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig("images/benchmark_rle.png", dpi=150, bbox_inches='tight')
    plt.show()
    print("\n Graphique sauvegardé : images/benchmark_rle.png")


if __name__ == "__main__":
    run_benchmark()
