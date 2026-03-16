import math
import time
from utils import load_image, save_image, compare_results
from motion_blur_gpu import motion_blur_kernel # On importe ton travail
from numba import cuda
import numpy as np

def main():
    # 1. Charger l'image via utils
    input_path = "images/image1.jpg"
    img_data = load_image(input_path)
    
    if img_data is None:
        return

    h, w, c = img_data.shape
    
    # 2. Préparer les données sur GPU
    d_input = cuda.to_device(img_data)
    d_output = cuda.device_array((h, w, c), dtype=np.float32)
    
    # Paramètres : angle de 45° et flou de 30 pixels
    angle = math.radians(45)
    kernel_size = 30
    
    # 3. Configurer la grille CUDA
    threads_per_block = (16, 16)
    blocks_x = math.ceil(w / threads_per_block[0])
    blocks_y = math.ceil(h / threads_per_block[1])
    blocks_grid = (blocks_x, blocks_y)
    
    # 4. Lancer et chronométrer
    print(f"Traitement d'une image {w}x{h} sur RTX 4060...")
    start_gpu = time.time()
    
    motion_blur_kernel[blocks_grid, threads_per_block](d_input, d_output, angle, kernel_size)
    cuda.synchronize() # Important pour mesurer le temps réel !
    
    end_gpu = time.time()
    
    # 5. Récupérer et sauvegarder
    result = d_output.copy_to_host()
    save_image(result, "images/result_gpu.png")
    
    print(f"Calcul GPU terminé en : {end_gpu - start_gpu:.4f}s")

if __name__ == "__main__":
    main()