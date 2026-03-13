#  Motion Blur GPU — Projet GPU Programming ESIEA

> Mini-projet pour le module **GPU Programming** (ESIEA 2026)  
> Encadrant : Dr. Florian FERREIRA

---

##  Membres du groupe

| Nom                                 | Rôle |
|-------------------------------------|------|
| Étudiant: FOSSO SIGNE Ruvic Junior  | Développement du kernel CUDA & optimisation |
| Étudiant: DATOUO NDJOUBI Alain Paul | Benchmarks & analyse des performances |
| Étudiant: FANE Bintou               | Version CPU de référence & slides de présentation |

---

## Description du projet

Ce projet implémente un effet de **flou de mouvement directionnel** (motion blur) sur des images.  
L'objectif est de partir d'une implémentation séquentielle CPU et de **l'accélérer grâce à un kernel CUDA personnalisé** sur GPU NVIDIA.

Le flou de mouvement fonctionne en convoluant chaque pixel avec un noyau directionnel — en faisant la moyenne des pixels voisins selon un angle donné pour simuler le mouvement d'une caméra. Sur une image 4K avec un noyau de taille 15, cela représente **~375 millions d'opérations**, ce qui en fait un candidat idéal pour la parallélisation GPU.

---

##  Matériel & Environnement

| Composant | Spécification |
|-----------|---------------|
| CPU | Intel Core i5 (Victus) |
| RAM | 16 Go |
| GPU | NVIDIA GeForce RTX 4060 |
| OS | Windows 11 |
| IDE | PyCharm |
| Langage | Python 3.x |
| API CUDA | Numba (bindings Python CUDA) |

---

## Structure du projet

```
motion_blur_gpu/
│
├── README.md                  
│
├── motion_blur_cpu.py          
├── motion_blur_gpu.py          
├── benchmark.py                
├── utils.py                   
│
├── images/
│   ├── input.jpg               
│   ├── result_cpu.png         
│   └── result_gpu.png          
│
└── slides/
    └── presentation.pdf
```

---

##  Installation

### Prérequis

- Python 3.9+
- GPU NVIDIA avec support CUDA 12.x
- PyCharm (ou tout autre IDE Python)

### Installer les dépendances

```bash
pip install numba numpy pillow cupy-cuda12x
```

### Vérifier que le GPU est bien détecté

```python
from numba import cuda
print(cuda.gpus)  # Doit afficher : [<Managed Device 0>]
```

---

## Lancer le projet

### 1. Version CPU (référence)

```bash
python motion_blur_cpu.py
```

Applique le flou de mouvement avec des boucles Python imbriquées — lent par conception, utilisé comme référence.

### 2. Version GPU (CUDA)

```bash
python motion_blur_gpu.py
```

Applique le flou de mouvement via un kernel CUDA personnalisé avec Numba — chaque pixel est traité par un thread GPU distinct.

### 3. Benchmark

```bash
python benchmark.py
```

Exécute les deux versions sur la même image et affiche un tableau comparatif des performances.

---

##  Approche technique

### Algorithme

Pour chaque pixel `(x, y)` et chaque canal de couleur :

```
résultat[y, x] = moyenne de kernel_size pixels dans la direction (dx, dy)
```

Avec `dx = cos(angle)` et `dy = sin(angle)`.

### CPU — Séquentiel

```
pour chaque pixel (H × W itérations)
  pour chaque canal (× 3)
    pour chaque pas du noyau (× kernel_size)
      → lire le pixel voisin, accumuler
```

Nombre total d'itérations : `H × W × 3 × kernel_size`

### GPU — Kernel CUDA parallèle

```
1 thread par pixel → tous les pixels calculés simultanément
Grille = (ceil(W/32), ceil(H/32)) blocs
Bloc   = (32, 32) threads
```

Chaque thread calcule indépendamment le flou pour le pixel qui lui est assigné.  
La mémoire partagée est utilisée (étape d'optimisation) pour réduire les accès à la mémoire globale.

### Correspondance CUDA C → Python Numba

| CUDA C | Python Numba |
|--------|--------------|
| `cudaMalloc` | `cuda.device_array(shape, dtype)` |
| `cudaMemcpy` (host→device) | `cuda.to_device(np_array)` |
| `cudaMemcpy` (device→host) | `d_array.copy_to_host()` |
| `threadIdx.x / .y` | `cuda.threadIdx.x / .y` |
| `blockIdx.x / .y` | `cuda.blockIdx.x / .y` |
| `blockDim.x / .y` | `cuda.blockDim.x / .y` |
| `__syncthreads()` | `cuda.syncthreads()` |
| `__shared__` | `cuda.shared.array(shape, dtype)` |

---

##  Résultats attendus

| Version | Taille image | Taille noyau | Temps estimé |
|---------|-------------|--------------|--------------|
| CPU (Python) | 512×512 | 15 | ~180 s |
| GPU (CUDA) | 512×512 | 15 | ~0.05 s |
| **Accélération** | — | — | **~3600×** |

> Les résultats réels seront renseignés après les benchmarks.

---

##  Plan de présentation (~5 minutes)

1. **Code séquentiel de base** — ce qu'il fait, comment il fonctionne, pourquoi il est lent
2. **Implémentation CUDA** — conception du kernel, organisation threads/blocs, stratégie mémoire
3. **Comparaison des performances** — résultats de benchmark avec graphiques
4. **Analyse & optimisations futures** — mémoire partagée, streams, multi-GPU

---

## Intégrité académique

> Conformément aux consignes du cours, **ce code est entièrement notre propre travail**.  
> Tout plagiat (entre groupes ou depuis Internet) entraîne une note de 0 au module et une convocation devant le Conseil de Discipline.

---

##  Références

- Documentation officielle NVIDIA CUDA : https://docs.nvidia.com/cuda/
- Guide Numba CUDA : https://numba.readthedocs.io/en/stable/cuda/
- Slides du cours : *GPU Programming* — Dr. Florian FERREIRA, ESIEA 2026
