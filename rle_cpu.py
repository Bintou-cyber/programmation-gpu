import numpy as np
import time
from PIL import Image

def rle_encode_cpu(data: np.ndarray) -> list:
    """
    Compression RLE sur un tableau 1D.
    Retourne une liste de tuples (valeur, count).
    """
    result = []
    n = len(data)
    if n == 0:
        return result

    current_val = data[0]
    count = 1

    for i in range(1, n):
        if data[i] == current_val:
            count += 1
        else:
            result.append((current_val, count))
            current_val = data[i]
            count = 1

    result.append((current_val, count))
    return result


def rle_encode_image_cpu(img_np: np.ndarray) -> list:
    """
    Applique la compression RLE sur chaque ligne de l'image.
    img_np : tableau numpy (H, W) en uint8 (niveaux de gris)
    Retourne une liste de résultats RLE par ligne.
    """
    h, w = img_np.shape
    results = []

    print(f"  CPU : compression de {h} lignes...")
    for y in range(h):
        if y % 100 == 0:
            print(f"  CPU : ligne {y}/{h}...")
        rle = rle_encode_cpu(img_np[y])
        results.append(rle)

    return results


def compression_ratio(original: np.ndarray, encoded: list) -> float:
    """
    Calcule le taux de compression obtenu.
    """
    original_size = original.size
    encoded_size  = sum(len(row) * 2 for row in encoded)
    return original_size / encoded_size if encoded_size > 0 else 0


def afficher_resultats_console_cpu(img_np, encoded, t_cpu):
    """
    Affiche les résultats RLE CPU dans la console.
    """
    h, w = img_np.shape

    print("\n" + "=" * 60)
    print("   RÉSULTATS RLE — Version CPU")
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
    total_runs  = sum(len(row) for row in encoded)
    max_runs    = max(len(row) for row in encoded)
    min_runs    = min(len(row) for row in encoded)
    avg_runs    = total_runs / h
    ratio       = compression_ratio(img_np, encoded)

    print("\n" + "-" * 60)
    print("STATISTIQUES GLOBALES")
    print("-" * 60)
    print(f"  Image originale    : {w}×{h} px = {img_np.size:,} valeurs")
    print(f"  Après compression  : {total_runs * 2:,} valeurs")
    print(f"  Taux de compression: {ratio:.2f}x")
    print(f"  Total runs         : {total_runs:,}")
    print(f"  Runs/ligne (moy)   : {avg_runs:.1f}")
    print(f"  Runs/ligne (max)   : {max_runs}")
    print(f"  Runs/ligne (min)   : {min_runs}")

    print("\n" + "-" * 60)
    print("PERFORMANCES CPU")
    print("-" * 60)
    print(f"  Temps CPU          : {t_cpu:.3f} s")

    # Histogramme console
    print("\n" + "-" * 60)
    print("DISTRIBUTION runs/ligne")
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
# MAIN
# ============================================================
if __name__ == "__main__":
    print("=" * 60)
    print("   RLE — Version CPU")
    print("=" * 60 + "\n")

    # Chargement image
    try:
        img = np.array(Image.open("images/image1.jpg").convert("L"))
        print(f" Image chargée")
    except:
        print("  Pas d'image → génération image de test 1080×1920")
        img = np.random.randint(0, 8, (1080, 1920), dtype=np.uint8) * 32

    h, w = img.shape
    print(f"Image : {w}×{h} px (niveaux de gris)\n")

    # Compression CPU
    print("Compression RLE CPU...")
    t0  = time.perf_counter()
    enc = rle_encode_image_cpu(img)
    t_cpu = time.perf_counter() - t0

    # Affichage résultats
    afficher_resultats_console_cpu(img, enc, t_cpu)