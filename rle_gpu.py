import numpy as np
import math
import time
from numba import cuda
from PIL import Image

@cuda.jit
def rle_kernel(input_img, output_vals, output_counts, output_lengths):
    """
    Kernel CUDA : chaque thread compresse UNE ligne de l'image.
    input_img      : image (H, W) en uint8
    output_vals    : valeurs RLE   (H, W)
    output_counts  : compteurs RLE (H, W)
    output_lengths : nb de runs réels par ligne (H,)
    """
    y = cuda.grid(1)
    h = input_img.shape[0]
    w = input_img.shape[1]

    if y >= h:
        return

    pos     = 0
    current = input_img[y, 0]
    count   = 1

    for x in range(1, w):
        if input_img[y, x] == current:
            count += 1
        else:
            output_vals[y, pos]   = current
            output_counts[y, pos] = count
            pos     += 1
            current  = input_img[y, x]
            count    = 1

    # Dernier run
    output_vals[y, pos]   = current
    output_counts[y, pos] = count
    output_lengths[y]     = pos + 1


def rle_encode_image_gpu(img_np: np.ndarray) -> list:
    """
    Compression RLE GPU — 1 thread par ligne.
    img_np : tableau numpy (H, W) en uint8
    """
    h, w = img_np.shape

    d_input          = cuda.to_device(img_np)
    d_output_vals    = cuda.device_array((h, w), dtype=np.uint8)
    d_output_counts  = cuda.device_array((h, w), dtype=np.int32)
    d_output_lengths = cuda.device_array(h,       dtype=np.int32)

    threads_per_block = 256
    blocks_per_grid   = math.ceil(h / threads_per_block)

    print(f"  GPU : {blocks_per_grid} blocs × {threads_per_block} threads")
    print(f"  GPU : {h} lignes traitées en parallèle")

    rle_kernel[blocks_per_grid, threads_per_block](
        d_input, d_output_vals, d_output_counts, d_output_lengths
    )
    cuda.synchronize()

    vals    = d_output_vals.copy_to_host()
    counts  = d_output_counts.copy_to_host()
    lengths = d_output_lengths.copy_to_host()

    results = []
    for y in range(h):
        n   = lengths[y]
        row = [(int(vals[y, i]), int(counts[y, i])) for i in range(n)]
        results.append(row)

    return results


def compression_ratio(original: np.ndarray, encoded: list) -> float:
    original_size = original.size
    encoded_size  = sum(len(row) * 2 for row in encoded)
    return original_size / encoded_size if encoded_size > 0 else 0


def afficher_resultats_console(img_np, encoded, t_gpu):
    """
    Affiche les résultats RLE GPU dans la console.
    """
    h, w = img_np.shape

    print("\n" + "=" * 60)
    print("   RÉSULTATS RLE — Version GPU")
    print("=" * 60)

    # Aperçu des 5 premières lignes
    print("\n Aperçu RLE (5 premières lignes) :\n")
    for y in range(min(5, h)):
        row = encoded[y]
        rle_str = "  ".join([f"{v}×{c}" for v, c in row[:10]])
        if len(row) > 10:
            rle_str += f"  ... (+{len(row)-10} runs)"
        print(f"  Ligne {y:4d} | {len(row):4d} runs | {rle_str}")

    # Statistiques globales
    total_runs = sum(len(row) for row in encoded)
    max_runs   = max(len(row) for row in encoded)
    min_runs   = min(len(row) for row in encoded)
    avg_runs   = total_runs / h
    ratio      = compression_ratio(img_np, encoded)

    print("\n" + "-" * 60)
    print(" STATISTIQUES GLOBALES")
    print("-" * 60)
    print(f"  Image originale    : {w}×{h} px = {img_np.size:,} valeurs")
    print(f"  Après compression  : {total_runs * 2:,} valeurs")
    print(f"  Taux de compression: {ratio:.2f}x")
    print(f"  Total runs         : {total_runs:,}")
    print(f"  Runs/ligne (moy)   : {avg_runs:.1f}")
    print(f"  Runs/ligne (max)   : {max_runs}")
    print(f"  Runs/ligne (min)   : {min_runs}")

    print("\n" + "-" * 60)
    print("⚡ PERFORMANCES GPU")
    print("-" * 60)
    print(f"  Temps GPU          : {t_gpu:.4f} s")

    # Histogramme console
    print("\n" + "-" * 60)
    print(" DISTRIBUTION runs/ligne")
    print("-" * 60)
    buckets = [0] * 5
    limits  = [w//5, w//4, w//3, w//2, w]
    labels  = [
        f"1–{limits[0]}    ",
        f"{limits[0]}–{limits[1]} ",
        f"{limits[1]}–{limits[2]} ",
        f"{limits[2]}–{limits[3]} ",
        f"{limits[3]}–{limits[4]} "
    ]
    for row in encoded:
        n = len(row)
        for i, lim in enumerate(limits):
            if n <= lim:
                buckets[i] += 1
                break

    max_bucket = max(buckets) if max(buckets) > 0 else 1
    for label, count in zip(labels, buckets):
        bar_len = int((count / max_bucket) * 30)
        bar     = "█" * bar_len
        print(f"  {label} | {bar:<30} {count:5d} lignes")

    print("=" * 60)


# ============================================================
# MAIN — GPU uniquement
# ============================================================
if __name__ == "__main__":
    print("=" * 60)
    print("   RLE GPU — Compression parallèle")
    print("   RTX 4060 | ESIEA 2026")
    print("=" * 60 + "\n")

    # Chargement image
    try:
        img = np.array(Image.open("images/image1.jpg").convert("L"))
        print(f" Image chargée")
    except:
        print("Pas d'image → génération image de test 1080×1920")
        img = np.random.randint(0, 8, (1080, 1920), dtype=np.uint8) * 32

    h, w = img.shape
    print(f"Image : {w}×{h} px (niveaux de gris)\n")

    # Warm-up
    print("Warm-up GPU...")
    tiny = np.random.randint(0, 256, (64, 64), dtype=np.uint8)
    rle_encode_image_gpu(tiny)
    print("Warm-up terminé\n")

    # GPU uniquement
    print("GPU en cours...")
    t0      = time.perf_counter()
    enc_gpu = rle_encode_image_gpu(img)
    t_gpu   = time.perf_counter() - t0
    print(f"GPU terminé en {t_gpu:.4f} s\n")

    afficher_resultats_console(img, enc_gpu, t_gpu)
