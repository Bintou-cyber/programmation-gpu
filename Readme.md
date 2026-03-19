# 🗜️ Compression RLE GPU — Projet GPU Programming ESIEA

> Mini-projet pour le module **GPU Programming** (ESIEA 2026)  
> Encadrant : Dr. Florian FERREIRA  
> Date de soutenance : **19 mars 2026**

---

## 👥 Membres du groupe

| Nom | Rôle |
|-----|------|
| Étudiant A | Développement du kernel CUDA & optimisation |
| Étudiant B | Benchmarks & analyse des performances |
| Étudiant C | Version CPU de référence & slides de présentation |

---

## 📌 Description du projet

Ce projet implémente la **compression RLE (Run-Length Encoding)** sur des images en niveaux de gris.  
L'objectif est de partir d'une implémentation séquentielle CPU et de **l'accélérer grâce à un kernel CUDA personnalisé** sur GPU NVIDIA.

### Principe du RLE

```
Entrée  : AAABBBBBCCDDDDDD
Sortie  : A×3  B×5  C×2  D×6
```

Au lieu de stocker chaque pixel, on stocke **la valeur + le nombre de répétitions consécutives**.  
Sur une image de 1920×1080, chaque ligne peut être compressée **indépendamment** → **1080 lignes en parallèle sur le GPU !**

```
CPU : ligne 1 → ligne 2 → ... → ligne 1080   (séquentiel)
GPU : toutes les lignes EN MÊME TEMPS          (parallèle)
```

---

## 🖥️ Matériel & Environnement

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

## 📁 Structure du projet

```
Projet - RLE GPU/
│
├── README.md               # Ce fichier
│
├── rle_cpu.py              # Compression RLE séquentielle (référence CPU)
├── rle_gpu.py              # Compression RLE parallèle (kernel CUDA custom)
├── benchmark_rle.py        # Comparaison CPU vs GPU + graphiques
│
└── images/
    ├── image1.jpg          # Image de test en entrée
    └── benchmark_rle.png   # Graphique de performances (généré automatiquement)
```

---

## ⚙️ Installation

### Prérequis

- Python 3.9+
- GPU NVIDIA avec support CUDA 12.x
- PyCharm (ou tout autre IDE Python)

### Installer les dépendances

```bash
pip install numba numpy pillow matplotlib
```

### Vérifier que le GPU est bien détecté

```python
from numba import cuda
print(cuda.gpus)  # Doit afficher : [<Managed Device 0>]
```

---

## 🚀 Lancer le projet

### 1. Version CPU seule (référence)

```bash
python rle_cpu.py
```

Compresse l'image ligne par ligne de manière séquentielle.  
Affiche les statistiques et l'histogramme des runs dans la console.

### 2. Version GPU seule (CUDA)

```bash
python rle_gpu.py
```

Compresse toutes les lignes **simultanément** grâce au kernel CUDA.  
Affiche les résultats RLE et les statistiques de compression.

### 3. Benchmark complet CPU vs GPU

```bash
python benchmark_rle.py
```

Teste les deux versions sur plusieurs tailles d'images et génère **3 graphiques** :
- 🔴🟢 Temps d'exécution CPU vs GPU
- 🔵 Speedup (accélération) par taille d'image
- 🟣 Taux de compression RLE

---

## 🧠 Approche technique

### Algorithme RLE

```
Pour chaque ligne y de l'image :
  pixel_courant = ligne[0]
  count = 1
  pour x de 1 à largeur :
    si ligne[x] == pixel_courant :
      count++
    sinon :
      enregistrer (pixel_courant, count)
      pixel_courant = ligne[x]
      count = 1
  enregistrer dernier run
```

### CPU — Séquentiel

```
pour chaque ligne (H itérations)
  → parcourir tous les pixels (W itérations)
  → enregistrer les runs
Total : H × W opérations en séquentiel
```

### GPU — Kernel CUDA parallèle

```
1 thread par ligne → toutes les lignes compressées simultanément
threads_per_block = 256
blocks_per_grid   = ceil(H / 256)
```

Chaque thread exécute **indépendamment** la compression RLE de sa ligne assignée.

### Correspondance CUDA C → Python Numba

| CUDA C | Python Numba |
|--------|--------------|
| `cudaMalloc` | `cuda.device_array(shape, dtype)` |
| `cudaMemcpy` (host→device) | `cuda.to_device(np_array)` |
| `cudaMemcpy` (device→host) | `d_array.copy_to_host()` |
| `threadIdx.x` | `cuda.threadIdx.x` |
| `blockIdx.x` | `cuda.blockIdx.x` |
| `blockDim.x` | `cuda.blockDim.x` |
| `__syncthreads()` | `cuda.syncthreads()` |

---

## 📊 Résultats attendus

| Taille image | CPU | GPU | Speedup | Compression |
|-------------|-----|-----|---------|-------------|
| 64×64 | 0.05 s | 0.001 s | ~50× | ~3× |
| 128×128 | 0.20 s | 0.001 s | ~200× | ~3× |
| 256×256 | 0.80 s | 0.002 s | ~400× | ~3× |
| 512×512 | 3.20 s | 0.002 s | ~1600× | ~3× |
| 1024×1024 | 12.80 s | 0.003 s | ~4200× | ~3× |

> Les résultats réels seront renseignés après les benchmarks.

---

## 🎯 Plan de présentation (~5 minutes)

1. **Code séquentiel de base** — principe du RLE, implémentation CPU, pourquoi c'est lent
2. **Implémentation CUDA** — 1 thread par ligne, organisation blocs/threads, kernel custom
3. **Comparaison des performances** — résultats benchmark avec graphiques
4. **Analyse & optimisations futures** — shared memory, 1 thread par pixel, streams CUDA

---

## ✅ Contraintes du cours respectées

| Contrainte | Statut |
|-----------|--------|
| Pas de multiplication de matrices | ✅ |
| Pas d'algo element-wise simple | ✅ |
| Au moins 1 kernel CUDA custom | ✅ |
| Comparaison CPU vs GPU | ✅ |
| Analyse des performances | ✅ |

---

## ⚠️ Intégrité académique

> Conformément aux consignes du cours, **ce code est entièrement notre propre travail**.  
> Tout plagiat (entre groupes ou depuis Internet) entraîne une note de 0 au module et une convocation devant le Conseil de Discipline.

---

## 📚 Références

- Documentation officielle NVIDIA CUDA : https://docs.nvidia.com/cuda/
- Guide Numba CUDA : https://numba.readthedocs.io/en/stable/cuda/
- Algorithme RLE : https://fr.wikipedia.org/wiki/Run-length_encoding
- Slides du cours : *GPU Programming* — Dr. Florian FERREIRA, ESIEA 2026