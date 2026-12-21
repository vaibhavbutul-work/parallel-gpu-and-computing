# Experiment 6: CUDA Memory Coalescing & Matrix Operations

## 1. Aim
To study and benchmark the impact of **global memory coalescing** and **shared-memory tiling with bank-conflict padding** in CUDA by comparing:
1. **Uncoalesced (Naive) Matrix Transpose** vs. **Coalesced (Shared-Memory Tiled) Matrix Transpose** on a $4096 \times 4096$ single-precision float matrix.
2. **Naive Matrix Multiplication** on a $1024 \times 1024$ single-precision float matrix, measuring execution time and compute throughput (GFLOPS).

---

## 2. System & Environment Configuration
| Component | Specification |
|---|---|
| **GPU** | NVIDIA RTX 4500 Ada Generation (Compute Capability `8.9`, 24,570 MiB VRAM) |
| **Driver / KMD** | NVIDIA-SMI `610.47` (WDDM) / CUDA UMD `13.3` |
| **CUDA Compiler (`nvcc`)** | Release `13.4`, `V13.4.92` |
| **Host Toolchain** | Visual Studio 2026 Developer Command Prompt (`v18.11.4`, `x64`) |

---

## 3. Repository Structure
```text
.
├── exp6.cu                         # CUDA source code (transposeNaive, transposeCoalesced, matMulNaive)
├── exp6.exe                        # Compiled Windows executable (-O2 -arch=sm_89)
├── results/
│   ├── comfig.png                  # System & GPU verification (nvidia-smi)
│   ├── version.png                 # nvcc compiler version & initial build
│   ├── result.png                  # Execution output for Part A & Part B
│   └── transpose_graph.png         # Execution time & bandwidth comparison chart
└── README.md
```

---

## 4. Implementation & Methodology

### Part A: Matrix Transpose ($N = 4096$, `TILE = 32`)
* **`transposeNaive` (Uncoalesced):** Threads in a warp read `in[y * N + x]` (coalesced) but write `out[x * N + y]` with stride $N$ across global memory, causing uncoalesced memory transactions.
* **`transposeCoalesced` (Shared Memory + Padding):** Loads a $32 \times 32$ tile into `__shared__ float tile[TILE][TILE + 1]` (the `+ 1` padding eliminates 32-way shared-memory bank conflicts), synchronizes with `__syncthreads()`, and writes transposed coordinates coalesced along rows to `out[y * N + x]`.
* Timed over 20 repetitions using `cudaEvent_t` after a warm-up launch, and verified element-by-element on the host.

### Part B: Naive Matrix Multiplication ($N = 1024$, `BLK = 16`)
* **`matMulNaive`:** Each thread computes one element `C[row * N + col]` by iterating `k` from `0` to `N - 1` directly from global memory.
* Timed over 5 repetitions using `cudaEvent_t` and verified against double-precision CPU reference values on 20 random indices.

---

## 5. Build & Execution

```bat
nvcc -O2 -arch=sm_89 -o exp6.exe exp6.cu
exp6.exe
```

*(Optional custom sizes: `exp6.exe <transpose_N> <matmul_N>`)*

---

## 6. Screenshots

### Step 1: GPU & Environment Verification (`nvidia-smi`)
![GPU Configuration](results/comfig.png)

### Step 2: CUDA Compiler Version & Initial Compilation
![nvcc Version](results/version.png)

### Step 3: Architecture-Targeted Compilation & Benchmark Output
![Execution Results](results/result.png)

---

## 7. Results & Performance Analysis

### Part A: Matrix Transpose ($N = 4096$, 64 MB per matrix)
| Kernel | Execution Time (ms) | Effective Bandwidth (GB/s) | Verification | Speedup |
|---|---:|---:|:---:|---:|
| **Uncoalesced (`transposeNaive`)** | 0.739 ms | 181.7 GB/s | PASS | 1.00x |
| **Coalesced (`transposeCoalesced`)** | 0.394 ms | 340.7 GB/s | PASS | **1.88x** |

### Part B: Naive Matrix Multiplication ($N = 1024$)
| Kernel | Execution Time (ms) | Throughput (GFLOPS) | Verification |
|---|---:|---:|:---:|
| **Naive MatMul (`matMulNaive`)** | 0.896 ms | 2395.6 GFLOPS | PASS |

---

## 8. Graphs

![Matrix Transpose Performance Comparison](results/transpose_graph.png)

---

## 9. Key Observations
1. **Global Memory Coalescing Impact:** Switching from strided global writes (`transposeNaive`) to coalesced global reads/writes via shared memory (`transposeCoalesced`) reduced kernel latency from **0.739 ms** to **0.394 ms** (**1.88x speedup**) and nearly doubled effective memory bandwidth from **181.7 GB/s** to **340.7 GB/s**.
2. **Bank Conflict Avoidance:** Padding the shared memory tile (`tile[32][33]`) prevents shared-memory bank conflicts when reading columns out of the tile.
3. **Architecture Flag (`-arch=sm_89`):** Compiling explicitly for Ada Lovelace (`sm_89`) resolved the PTX toolchain mismatch error encountered with default flags.
