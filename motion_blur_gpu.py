import numpy as np
from numba import cuda
import math
import time
# On importe tes fonctions depuis ton fichier utils
from utils import load_image, save_image 

# --- TON TRAVAIL : LE KERNEL ---
@cuda.jit
def motion_blur_kernel(input_img, output_img, angle_rad, kernel_size):
    # Chaque thread récupère sa position X et Y
    x, y = cuda.grid(2)
    
    h, w, c = input_img.shape
    
    # On vérifie qu'on est bien dans les limites de l'image
    if x < w and y < h:
        dx = math.cos(angle_rad)
        dy = math.sin(angle_rad)
        
        # Pour chaque couleur (R, G, B)
        for channel in range(c):
            sum_val = 0.0
            
            # On parcourt les pixels pour faire la moyenne
            for i in range(kernel_size):
                px = int(x + i * dx)
                py = int(y + i * dy)
                
                # On reste dans l'image
                if 0 <= px < w and 0 <= py < h:
                    sum_val += input_img[py, px, channel]
                else:
                    sum_val += input_img[y, x, channel]
            
            # On enregistre le résultat
            output_img[y, x, channel] = sum_val / kernel_size

# --- LE MAIN : CE QUI LANCE LE PROJET ---
def run_gpu_project():
    # 1. Chargement (via tes utils)
    img_path = "images/image1.jpg"
    img_np = load_image(img_path) # Assure-toi que load_image retourne un float32
    
    h, w, c = img_np.shape
    
    # 2. Préparation GPU
    # On envoie les données du Victus vers la RTX 4060
    d_input = cuda.to_device(img_np)
    d_output = cuda.device_array((h, w, c), dtype=np.float32)
    
    # 3. Configuration de la grille (Concepts clés du cours)
    threads_per_block = (16, 16)
    blocks_x = math.ceil(w / threads_per_block[0])
    blocks_y = math.ceil(h / threads_per_block[1])
    blocks_per_grid = (blocks_x, blocks_y)
    
    # 4. Exécution
    print("Début du calcul sur GPU...")
    motion_blur_kernel[blocks_per_grid, threads_per_block](d_input, d_output, math.radians(45), 20)
    cuda.synchronize() # On attend la fin du calcul
    
    # 5. Récupération et Sauvegarde
    result = d_output.copy_to_host()
    save_image(result, "images/result_gpu.png")
    print("Terminé ! Image sauvegardée.")

if __name__ == "__main__":
    run_gpu_project()