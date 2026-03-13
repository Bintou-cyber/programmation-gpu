# 🎬 Motion Blur GPU — ESIEA GPU Programming Project

> Mini-project for the **GPU Programming** module (ESIEA 2026)  
> Instructor: Dr. Florian FERREIRA  
> Defense date: **March 19th, 2026**

---

## 👥 Group Members

| Name                               | Role |
|------------------------------------|------|
| Student: FOSSO SIGNE Ruvic Junior  | CUDA kernel development & optimization |
| Student: DATOUO NDJOUBI Alain Paul | Benchmarks & performance analysis |
| Student: FANE Bintou               | CPU baseline & presentation slides |

---

## 📌 Project Description

This project implements a **directional motion blur** effect on images.  
The goal is to take a sequential CPU implementation and **accelerate it using a custom CUDA kernel** on a NVIDIA GPU.

The motion blur works by convolving each pixel with a directional kernel — averaging neighboring pixels along a given angle to simulate camera movement. On a 4K image with a kernel of size 15, this represents **~375 million operations**, making it an ideal candidate for GPU parallelization.

---

## 🖥️ Hardware & Environment

| Component | Specification |
|-----------|---------------|
| CPU | Intel Core i5 (Victus) |
| RAM | 16 GB |
| GPU | NVIDIA GeForce RTX 4060 |
| OS | Windows 11 |
| IDE | PyCharm |
| Language | Python 3.x |
| CUDA API | Numba (Python CUDA bindings) |

---

## 📁 Project Structure

```
motion_blur_gpu/
│
├── README.md                   # This file
│
├── motion_blur_cpu.py          # Sequential CPU baseline implementation
├── motion_blur_gpu.py          # CUDA GPU implementation (custom kernel)
├── benchmark.py                # Performance comparison CPU vs GPU
├── utils.py                    # Image loading / saving helpers
│
├── images/
│   ├── input.jpg               # Test input image
│   ├── result_cpu.png          # Output from CPU version
│   └── result_gpu.png          # Output from GPU version
│
└── slides/
    └── presentation.pdf        # Defense slides
```

---

## ⚙️ Installation

### Prerequisites

- Python 3.9+
- NVIDIA GPU with CUDA 12.x support
- PyCharm (or any Python IDE)

### Install dependencies

```bash
pip install numba numpy pillow cupy-cuda12x
```

### Verify GPU is detected

```python
from numba import cuda
print(cuda.gpus)  # Should print: [<Managed Device 0>]
```

---

## 🚀 How to Run

### 1. CPU version (baseline)

```bash
python motion_blur_cpu.py
```

Applies motion blur using nested Python loops — slow by design, used as reference.

### 2. GPU version (CUDA)

```bash
python motion_blur_gpu.py
```

Applies motion blur using a custom CUDA kernel via Numba — each pixel is processed by a separate GPU thread.

### 3. Benchmark

```bash
python benchmark.py
```

Runs both versions on the same image and prints a performance comparison table.

---

## 🧠 Technical Approach

### Algorithm

For each pixel `(x, y)` and each color channel:

```
result[y, x] = average of kernel_size pixels along direction (dx, dy)
```

Where `dx = cos(angle)` and `dy = sin(angle)`.

### CPU — Sequential

```
for each pixel (H × W iterations)
  for each channel (× 3)
    for each kernel step (× kernel_size)
      → read neighbor pixel, accumulate
```

Total iterations: `H × W × 3 × kernel_size`

### GPU — Parallel CUDA Kernel

```
1 thread per pixel → all pixels computed simultaneously
Grid = (ceil(W/32), ceil(H/32)) blocks
Block = (32, 32) threads
```

Each thread independently computes the blur for its assigned pixel.  
Shared memory is used (optimization step) to reduce global memory accesses.

### CUDA C → Python Numba API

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

## 📊 Expected Results

| Version | Image Size | Kernel Size | Time |
|---------|-----------|-------------|------|
| CPU (Python) | 512×512 | 15 | ~180s |
| GPU (CUDA) | 512×512 | 15 | ~0.05s |
| **Speedup** | — | — | **~3600×** |

> Actual results will be filled in after benchmarks.

---

## 🎯 Presentation Plan (~5 minutes)

1. **Base sequential code** — what it does, how it works, why it's slow
2. **CUDA implementation** — kernel design, thread/block layout, memory strategy
3. **Performance comparison** — benchmark results with graphs
4. **Analysis & further optimizations** — shared memory, streams, multi-GPU

---

## ⚠️ Academic Integrity

> As stated in the course guidelines, **this code is entirely our own work**.  
> Any form of plagiarism (between groups or from the internet) leads to a grade of 0 and a convocation to the Disciplinary Board.

---

## 📚 References

- NVIDIA CUDA Documentation: https://docs.nvidia.com/cuda/
- Numba CUDA Guide: https://numba.readthedocs.io/en/stable/cuda/
- Course slides: *GPU Programming* — Dr. Florian FERREIRA, ESIEA 2026
