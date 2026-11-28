# CUDA Parallel Prefix Sum (Scan): Implementation, Verification, and Performance Analysis

[![CUDA Toolkit](https://img.shields.io/badge/CUDA-13.4%20(V13.4.92)-76B900?logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-toolkit)
[![GPU](https://img.shields.io/badge/GPU-NVIDIA%20GeForce%20RTX%205060%20Ti-76B900)](https://www.nvidia.com)
[![Architecture](https://img.shields.io/badge/Target-compute__120%20%2F%20sm__120-blue)](https://docs.nvidia.com/cuda/cuda-compiler-driver-nvcc/index.html)
[![Verification](https://img.shields.io/badge/Verification-PASSED-brightgreen)](#8-correctness-verification-and-results-comparison)

---

## 1. Aim

To implement parallel prefix-sum (**scan**) algorithms using CUDA, understand inclusive and exclusive scan semantics, compare the Hillis-Steele and Blelloch approaches, extend the implementations to large arrays across multiple CUDA thread blocks, and measure CPU and GPU execution times alongside correctness verification.

---

## 2. Background: Prefix Sum (Scan)

A prefix sum (scan) takes a binary associative operator (addition in this experiment) and computes cumulative results across an input array $[x_0, x_1, \dots, x_{n-1}]$ to produce $[y_0, y_1, \dots, y_{n-1}]$.

### 2.1. Inclusive Scan

Each output element includes the current input element at the same index:

$$y_i = \sum_{k=0}^{i} x_k$$

- **Input:** `[3, 1, 7, 0, 4, 1, 6, 3]`
- **Output:** `[3, 4, 11, 11, 15, 16, 22, 25]`

### 2.2. Exclusive Scan

Each output element excludes the current input element; the first output element is `0` (the additive identity):

$$y_0 = 0, \quad y_i = \sum_{k=0}^{i-1} x_k \quad (i > 0)$$

- **Input:** `[3, 1, 7, 0, 4, 1, 6, 3]`
- **Output:** `[0, 3, 4, 11, 11, 15, 16, 22]`

---

## 3. Algorithms Implemented

### 3.1. Hillis-Steele Scan (`parallel_scan.cu`, `hillis_steele_large.cu`)

Hillis-Steele performs a sequence of parallel update steps in shared memory. At each step, a thread adds the value located at distance `offset` behind it, where `offset` doubles at every iteration (`1, 2, 4, ...`):

```text
Step 0 (offset = 1): x[i] = x[i] + x[i - 1]
Step 1 (offset = 2): x[i] = x[i] + x[i - 2]
Step 2 (offset = 4): x[i] = x[i] + x[i - 4]
...
```

- **Step Complexity:** $O(\log_2 N)$ iterations for $N$ elements.
- **Theoretical Work Complexity:** $O(N \log N)$ total additions.
- **Implementation Details:**
  - Uses shared-memory double buffering (`temp` and `buffer`) so values from one iteration are not overwritten while other threads are still reading them.
  - `parallel_scan.cu` computes an **inclusive** scan on 8 elements.
  - `hillis_steele_large.cu` converts each block's inclusive result into an **exclusive** result (`output[index] = temp[tid] - input[index]`) so it can be compared fairly against the large Blelloch exclusive scan.

### 3.2. Blelloch Scan (`blelloch_scan.cu`, `large_scan.cu`, `block_size_test.cu`)

The Blelloch algorithm uses shared memory across two tree-based phases to compute an **exclusive** scan:

1. **Up-Sweep Phase (Reduction Tree):** Combines partial sums from leaves to root across doubling strides (`1, 2, 4, ...`).
2. **Root Zeroing:** Saves the block total (for multi-block scans) and resets the last shared-memory element to `0`.
3. **Down-Sweep Phase (Distribution Tree):** Propagates partial sums back down the tree across halving strides (`N/2, ..., 2, 1`) to form the exclusive prefix sums.

- **Step Complexity:** $O(\log_2 N)$ ($2 \log_2 N$ tree levels).
- **Theoretical Work Complexity:** $O(N)$ total additions, making it work-efficient in theory.

---

## 4. Multi-Block Hierarchical Scan Architecture

Because a single CUDA block is limited in size, arrays larger than one block (e.g., $N = 1,048,576$ with 1,024 threads/block, or $N = 65,536$ across varying block sizes) are processed in three kernel stages:

![Three-Stage Hierarchical Scan Architecture](Screenshots/three_stage_architecture.png)

1. **Stage 1 — Local Block Scan (`blockScan` / `blockHillisScan`):**
   Each block computes its local exclusive scan in shared memory and stores the block's total sum in `blockSums[blockIdx.x]`.
2. **Stage 2 — Block-Sum Scan (`scanBlockSums`):**
   A single block scans `blockSums` to compute the prefix offsets for every block:
   - In `large_scan.cu` and `block_size_test.cu`, `scanBlockSums` performs an exclusive Blelloch scan producing `offsets[blockIdx.x]`.
   - In `hillis_steele_large.cu`, `scanBlockSums` performs an inclusive Hillis-Steele scan producing `scannedSums[blockIdx.x]`.
3. **Stage 3 — Offset Addition (`addBlockOffsets`):**
   - `large_scan.cu` and `block_size_test.cu` add `offsets[blockIdx.x]` to each block's local output.
   - `hillis_steele_large.cu` adds `scannedSums[blockIdx.x - 1]` for `blockIdx.x > 0`.

---

## 5. Hardware and Software Environment

| Component | Configuration |
|:---|:---|
| **Operating System** | Windows 11 |
| **GPU** | NVIDIA GeForce RTX 5060 Ti |
| **GPU Memory** | 16 GB class (reported by the system as approximately 16,311 MiB) |
| **CUDA Toolkit** | 13.4 (`nvcc` V13.4.92) |
| **NVIDIA Driver** | 610.88 |
| **C++ Compiler** | Microsoft Visual Studio Build Tools 2022 (MSVC x64) |

CUDA compilation option used for the target GPU architecture:

```cmd
nvcc -O2 -gencode=arch=compute_120,code=sm_120 source_file.cu -o program.exe
```

---

## 6. Project Structure

```text
ParallelPrefixSum_CUDA/
├── .gitignore
├── README.md
├── blelloch_scan.cu
├── block_size_test.cu
├── hillis_steele_large.cu
├── large_scan.cu
├── parallel_scan.cu
├── run_experiments_for_screenshots.bat
├── graphs/
│   ├── block_size_comparison.png
│   └── large_scan_comparison.png
└── Screenshots/
    ├── 01_cuda_environment.png
    ├── 02_hillis_steele_inclusive.png
    ├── 03_blelloch_exclusive.png
    ├── 04_large_blelloch_output.png
    ├── 05_large_hillis_steele.png
    ├── 06_block_size_128.png
    ├── 07_block_size_256.png
    ├── 08_block_size_512.png
    ├── 09_block_size_1024.png
    ├── 12_block_size_comparison.png
    ├── block_size_comparison.png
    ├── large_scan_comparison.png
    └── three_stage_architecture.png
```

---

## 7. Performance Measurement Method

Both large-array programs (`large_scan.cu`, `hillis_steele_large.cu`) and the block-size benchmark (`block_size_test.cu`) use the same measurement methodology:

- **Input Pattern:** `h_input[i] = (i % 5) + 1` (first 10 elements: `1 2 3 4 5 1 2 3 4 5`).
- **CPU Reference & Timing:** Computed sequentially with `std::partial_sum` and timed with `std::chrono::high_resolution_clock`, averaged over **20 repetitions**.
- **GPU Timing:** Measured using CUDA events (`cudaEventRecord` / `cudaEventElapsedTime`) averaged over **20 repetitions** after **1 warm-up execution**.
- **Scope of GPU Timer:** Measures the complete three-kernel GPU scan pipeline (`runGpuScan`) and **excludes** device memory allocation (`cudaMalloc`) and host/device memory transfers (`cudaMemcpy`).
- **Speedup Definition:** $\text{Speedup} = \frac{\text{CPU average time}}{\text{GPU average time}}$. Values above `1x` mean the GPU was faster than the CPU; values below `1x` mean the CPU was faster than the GPU.
- **Correctness Verification:** Every element of the GPU output array is compared against the CPU reference array.

---

## 8. Correctness Verification and Results Comparison

> **Note on Preserved Screenshots:** All tables and graphs below present the recorded measurements from the experiment report. The preserved terminal screenshots in `Screenshots/` (`04_large_blelloch_output.png`, `05_large_hillis_steele.png`, and `06_block_size_128.png`–`09_block_size_1024.png`) were captured from a separate execution run and therefore show slightly different timing and speedup values due to normal run-to-run variance; they are preserved unmodified.

### 8.1. Small-Array Verification (8 Elements)

| Program | Algorithm | Scan Mode | Input | CPU Reference Output | GPU Output | Verification |
|:---|:---|:---:|:---|:---|:---|:---:|
| `parallel_scan.cu` | Hillis-Steele | Inclusive | `3 1 7 0 4 1 6 3` | `3 4 11 11 15 16 22 25` | `3 4 11 11 15 16 22 25` | **PASSED** |
| `blelloch_scan.cu` | Blelloch | Exclusive | `3 1 7 0 4 1 6 3` | `0 3 4 11 11 15 16 22` | `0 3 4 11 11 15 16 22` | **PASSED** |

### 8.2. Large Array Performance (N = 1,048,576)

Both multi-block exclusive scan implementations were tested on `1,048,576` elements ($2^{20}$) with `1,024` threads per block, `1,024` blocks, and `20` timing repetitions. Both passed verification (`Verification: PASSED`), producing first 10 elements `0 1 3 6 10 15 16 18 21 25` and last element `3145725`.

| Algorithm | CPU Time (ms) | GPU Time (ms) | Speedup |
|---|---:|---:|---:|
| Hillis-Steele | 0.239605 | 0.078136 | 3.066512x |
| Blelloch | 0.244265 | 0.087019 | 2.807024x |

![Large Array Performance Comparison](graphs/large_scan_comparison.png)

- **CPU Time vs. GPU Time:** For `1,048,576` elements, both GPU implementations took substantially less time than the sequential CPU scan (`0.078136 ms` vs. `0.239605 ms` for Hillis-Steele; `0.087019 ms` vs. `0.244265 ms` for Blelloch). Hillis-Steele achieved the lower measured GPU time in this test.
- **What Speedup Means:** Speedup is `CPU Time / GPU Time`, showing how many times faster the GPU ran compared to the CPU. Here, both speedups are above `1x` (`3.066512x` and `2.807024x`), meaning the GPU was faster than the CPU in both runs. (A speedup below `1x` would indicate the CPU was faster.)

### 8.3. Block Size Comparison (N = 65,536)

`block_size_test.cu` evaluated the three-stage Blelloch exclusive scan on `65,536` elements ($2^{16}$) across four block sizes (`128`, `256`, `512`, and `1024`) over `20` timing repetitions (`512`, `256`, `128`, and `64` blocks respectively). All four configurations passed verification (`Verification: PASSED`).

| Block Size | CPU Time (ms) | GPU Time (ms) | Speedup |
|---|---:|---:|---:|
| 128 | 0.014290 | 0.023256 | 0.614465x |
| 256 | 0.014285 | 0.023486 | 0.608224x |
| 512 | 0.014320 | 0.021187 | 0.675880x |
| 1024 | 0.014290 | 0.062128 | 0.230009x |

![Block Size Performance Comparison](graphs/block_size_comparison.png)

- **CPU Time vs. GPU Time:** For `65,536` elements, the CPU finished in `0.014285 ms`–`0.014320 ms`, whereas all four GPU block-size configurations took longer (`0.021187 ms`–`0.062128 ms`). Block size `512` had the lowest measured GPU time (`0.021187 ms`), and block size `1024` had the highest (`0.062128 ms`).
- **What Speedup Means:** Because speedup is `CPU Time / GPU Time`, any speedup below `1x` means the CPU was faster than the GPU in that test. All four configurations here (`0.614465x`, `0.608224x`, `0.675880x`, and `0.230009x`) are below `1x`, confirming that **CPU execution was faster than GPU execution for all four block sizes** at this smaller array size.

---

## 9. Analysis and Observations

1. **Theoretical Complexity vs. Measured Execution Time:**
   - Theoretically, Blelloch performs $O(N)$ total work while Hillis-Steele performs $O(N \log N)$ total work, making Blelloch work-efficient in asymptotic terms.
   - However, in the recorded `1,048,576`-element measurement on the NVIDIA GeForce RTX 5060 Ti, **Hillis-Steele (`0.078136 ms`) ran faster on the GPU than Blelloch (`0.087019 ms`)**. This is an experimental observation for these specific implementations, input size, and hardware; it does not change the theoretical $O(N)$ vs. $O(N \log N)$ work-complexity difference.
   - Shared-memory bank conflicts can reduce performance when threads access different addresses mapping to the same memory bank, and padding or access-pattern changes can help where bank conflicts occur. No separate bank-conflict measurement was recorded in this experiment.

2. **Why Large-Array Results Differ from Block-Size Experiment Results:**
   - At **$N = 1,048,576$**, the workload is large enough that parallel GPU execution amortizes kernel launch and multi-kernel coordination overhead, yielding GPU speedups of `3.066512x` (Hillis-Steele) and `2.807024x` (Blelloch) over the sequential CPU reference.
   - At **$N = 65,536$**, the sequential CPU scan completes in roughly `0.0143 ms`, and the GPU takes `0.021187–0.062128 ms` even though `cudaMalloc` and `cudaMemcpy` are excluded from the GPU timer. For small workloads, GPU kernel launch and three-stage synchronization/coordination overhead can be significant relative to the total computation.

3. **Non-Monotonic Block-Size Behavior:**
   - In the `65,536`-element Blelloch test, GPU execution time did not change monotonically with block size: `512` threads/block yielded the lowest measured GPU time (`0.021187 ms`), while `1024` threads/block yielded the highest (`0.062128 ms`).
   - These measurements apply strictly to this implementation, input size (`65,536`), GPU (`RTX 5060 Ti`), and test run; they do not establish that a single block size is universally optimal across all workloads or architectures.

---

## 10. Applications of Parallel Scan

- **Stream compaction:** Calculating output positions for elements that satisfy a predicate.
- **Sorting:** Supporting parallel radix-sort operations by computing destination positions.
- **Memory and output allocation:** Assigning non-overlapping output ranges to parallel tasks.
- **GPU data processing:** Building offsets for segmented data and other parallel transformations.

---

## 11. Compilation and Execution

Initialize the 64-bit MSVC environment in Windows Command Prompt and compile using the architecture option from the report:

```cmd
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"

nvcc -O2 -gencode=arch=compute_120,code=sm_120 parallel_scan.cu -o parallel_scan.exe
nvcc -O2 -gencode=arch=compute_120,code=sm_120 blelloch_scan.cu -o blelloch_scan.exe
nvcc -O2 -gencode=arch=compute_120,code=sm_120 large_scan.cu -o large_scan.exe
nvcc -O2 -gencode=arch=compute_120,code=sm_120 hillis_steele_large.cu -o hillis_steele_large.exe
nvcc -O2 -gencode=arch=compute_120,code=sm_120 -DBLOCK_SIZE=512 block_size_test.cu -o block_size_512.exe
```

Or run `run_experiments_for_screenshots.bat` to execute all programs interactively in sequence.

---

## 12. Conclusion

The experiment implemented Hillis-Steele inclusive scan, Blelloch exclusive scan, and three-stage multi-block versions for large arrays in CUDA, verified all outputs against `std::partial_sum` CPU references (`Verification: PASSED`), and benchmarked CPU vs. GPU execution times with CUDA events over 20 repetitions. On `1,048,576` elements, both GPU implementations outperformed the CPU (`3.066512x` for Hillis-Steele vs. `2.807024x` for Blelloch), whereas on `65,536` elements the CPU outperformed all tested Blelloch block sizes (`128`, `256`, `512`, `1024`), highlighting the interplay of algorithm behavior, workload size, and block configuration in CUDA programming.
