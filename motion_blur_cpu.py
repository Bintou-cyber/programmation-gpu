import numpy as np
import math
import time
from utils import load_image, save_image

# ============================================================
# VERSION CPU — séquentielle (référence lente)
# ============================================================
def motion_blur_cpu(img_np, angle_deg=45, kernel_size=20):
    h, w, c = img_np.shape
    result = np.zeros_like(img_np, dtype=np.float32)

    # Calcul de la direction du mouvement
    angle_rad = math.radians(angle_deg)
    dx = math.cos(angle_rad)
    dy = math.sin(angle_rad)

    print(f"  Traitement {w}x{h} px | angle={angle_deg}° | kernel={kernel_size} px")
    print(f"  Direction : dx={dx:.3f}, dy={dy:.3f}")

    # Boucle principale — 1 pixel à la fois
    for y in range(h):
        if y % 50 == 0:
            pct = (y / h) * 100
            print(f"  Progression : {pct:.0f}% ({y}/{h} lignes)...")

        for x in range(w):
            for channel in range(c):
                total = 0.0
                count = 0

                # Moyenne des pixels dans la direction du mouvement
                for k in range(kernel_size):
                    nx = int(x + k * dx)
                    ny = int(y + k * dy)

                    if 0 <= nx < w and 0 <= ny < h:
                        total += img_np[ny, nx, channel]
                        count += 1
                    else:
                        # Pixel hors image → on prend le pixel courant
                        total += img_np[y, x, channel]
                        count += 1

                result[y, x, channel] = total / count

    return np.clip(result, 0.0, 1.0).astype(np.float32)


# ============================================================
# MAIN — Lance la version CPU seule
# ============================================================
if __name__ == "__main__":
    print("=" * 50)
    print("   Motion Blur — Version CPU (référence)")
    print("=" * 50)

    # --- Paramètres ---
    ANGLE = 45  # Angle du mouvement en degrés
    KERNEL_SIZE = 20  # Longueur du flou en pixels

    # --- Chargement de l'image ---
    img = load_image("images/image1.jpg")

    if img is None:
        # Si pas d'image disponible, on crée une image de test
        print("️Pas d'image trouvée → génération d'une image de test 256x256")
        img = np.random.rand(256, 256, 3).astype(np.float32)

    h, w, c = img.shape
    print(f"\nImage       : {w}x{h} px")
    print(f"Kernel size : {KERNEL_SIZE} px")
    print(f"Angle       : {ANGLE}°\n")

    # --- Calcul CPU ---
    print(" Calcul CPU en cours (patience)...\n")
    t_start = time.perf_counter()
    result = motion_blur_cpu(img, ANGLE, KERNEL_SIZE)
    time_cpu = time.perf_counter() - t_start

    # --- Sauvegarde ---
    save_image(result, "images/result_cpu.png")

    # --- Résultat ---
    print(f"\n{'=' * 50}")
    print(f"CPU terminé en {time_cpu:.3f} secondes")
    print(f"   Image sauvegardée : images/result_cpu.png")
    print(f"{'=' * 50}")
    print(f"\n Note ce temps — il sera comparé au GPU dans benchmark.py !")