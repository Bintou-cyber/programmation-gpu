import numpy as np
import time
from PIL import Image

def charger_image(path="images/image1.jpg"):
    try:
        img = np.array(Image.open(path).convert("L"))
        return img
    except:
        print(" Image introuvable → génération image de test 512×512")
        return np.random.randint(0, 8, (512, 512), dtype=np.uint8) * 32

def afficher_menu():
    print("\n" + "=" * 55)
    print("RLE GPU — Compression Parallèle")
    print("=" * 55)
    print()
    print("  1 -   Compression CPU (séquentielle)")
    print("  2️ -   Compression GPU (CUDA parallèle)")
    print("  3 -   Benchmark complet CPU vs GPU")
    print("  4 -   Quitter")
    print()
    print("=" * 55)


def demander_choix():
    while True:
        choix = input("Ton choix (1-5) : ").strip()
        if choix in ['1', '2', '3', '4', '5']:
            return choix
        print("  Choix invalide — entre 1 et 5")


# ============================================================
# OPTIONS DU MENU
# ============================================================
def option_cpu(img):
    print("\n" + "-" * 55)
    print("COMPRESSION CPU")
    print("-" * 55)
    from rle_cpu import rle_encode_image_cpu, afficher_resultats_console_cpu

    t0  = time.perf_counter()
    enc = rle_encode_image_cpu(img)
    t_cpu = time.perf_counter() - t0

    afficher_resultats_console_cpu(img, enc, t_cpu)


def option_gpu(img):
    print("\n" + "-" * 55)
    print("   ⚡ COMPRESSION GPU")
    print("-" * 55)
    from rle_gpu import rle_encode_image_gpu, afficher_resultats_console

    # Warm-up
    print(" Warm-up GPU...")
    tiny = np.random.randint(0, 256, (64, 64), dtype=np.uint8)
    rle_encode_image_gpu(tiny)
    print(" Warm-up terminé\n")

    t0  = time.perf_counter()
    enc = rle_encode_image_gpu(img)
    t_gpu = time.perf_counter() - t0

    afficher_resultats_console(img, enc, t_gpu)



def option_benchmark():
    print("\n" + "-" * 55)
    print("  BENCHMARK CPU vs GPU")
    print("-" * 55)
    from benchmark_rle import run_benchmark
    run_benchmark()


def main():
    print("\n" + "=" * 55)
    print("   Chargement de l'image...")
    print("=" * 55)
    img = charger_image("images/image1.jpg")

    while True:
        afficher_menu()
        choix = demander_choix()

        if choix == '1':
            option_cpu(img)

        elif choix == '2':
            option_gpu(img)

        elif choix == '3':
            option_benchmark()

        elif choix == '4':
            break

        # Pause avant de réafficher le menu
        input("\n  ⏎  Appuie sur Entrée pour revenir au menu...")


if __name__ == "__main__":
    main()