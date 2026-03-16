import numpy as np
from PIL import Image

def load_image(file_path):
    """
    Charge une image, la convertit en RGB et en tableau NumPy float32.
    """
    try:
        # Ouvrir l'image
        img = Image.open(file_path).convert("RGB")
        # Convertir en tableau numpy et normaliser entre 0.0 et 1.0 
        # (C'est plus précis pour les calculs de moyenne dans le Kernel)
        img_np = np.array(img).astype(np.float32) / 255.0
        return img_np
    except Exception as e:
        print(f"Erreur lors du chargement de l'image : {e}")
        return None

def save_image(img_np, output_path):
    """
    Prend un tableau NumPy (float32), le remet au format 0-255 et le sauvegarde.
    """
    # On s'assure que les valeurs sont bien entre 0 et 1, puis on repasse en 0-255
    img_rescaled = np.clip(img_np * 255.0, 0, 255).astype(np.uint8)
    
    # Conversion en objet Image PIL
    img = Image.fromarray(img_rescaled)
    
    # Sauvegarde
    img.save(output_path)
    print(f"Image sauvegardée avec succès sous : {output_path}")

def compare_results(cpu_time, gpu_time):
    """
    Affiche un petit résumé des performances (utile pour Alain Paul).
    """
    speedup = cpu_time / gpu_time if gpu_time > 0 else 0
    print("-" * 30)
    print(f"RÉSULTATS DU BENCHMARK")
    print("-" * 30)
    print(f"Temps CPU : {cpu_time:.4f} s")
    print(f"Temps GPU : {gpu_time:.4f} s")
    print(f"Accélération (Speedup) : x{speedup:.2f}")
    print("-" * 30)