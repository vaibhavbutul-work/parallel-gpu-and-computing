# CUDA Embedding-Bag and Irregular Memory-Access Optimization

- **Course:** 3rd Year — Parallel / GPU Computing
- **Project Number:** 12
- **Platform:** Windows 11 (64-bit)
- **GPU:** NVIDIA GeForce RTX 4050 Laptop GPU
- **Date:** 16 December 2026

---

## 2. Summary

This project implements and benchmarks the **Embedding-Bag** operation (`SUM` and `MEAN`) on CPU and GPU using CUDA. It compares a single-threaded C++ CPU reference (`cpu_embedding_bag`), a naive CUDA kernel (`embag_naive`) that assigns one thread per bag, and an optimized CUDA kernel (`embag_warp`) that assigns one warp (32 threads) per bag for coalesced memory access. Across 32 benchmark configurations covering 4 table sizes, 2 index patterns (`random`, `local`), 2 bag-length distributions (`uniform`, `variable`), and 2 reduction modes (`sum`, `mean`), all 32 runs pass correctness checks against the CPU reference. Assigning one warp per bag yields a **14.94x to 23.57x** speedup over the naive CUDA kernel and **18.87x to 98.49x** over the single-threaded CPU baseline, whereas the naive kernel becomes slower than the CPU at the largest size (`0.87x to 0.97x`).

**Update (December 2026):** the project now also runs on a real text dataset (English Wikipedia), on tables of **10 million to 40 million rows**, and has a **live dashboard**. See [Section 18](#18-real-text-dataset-10m-to-40m-row-tables-and-live-dashboard). Sections 3 to 16 describe the original 32-configuration synthetic benchmark.

---

## 3. Key Results

| Metric | Measured Result |
| :--- | :--- |
| Configurations tested | 32 (4 sizes x 2 patterns x 2 length types x 2 modes) |
| Correctness pass rate | 32 / 32 `PASS` (tolerance `< 1e-4`) |
| Maximum relative error | `3.974e-08` (warp kernel, `mean` + `variable` lengths); `0.000e+00` (naive kernel) |
| Warp vs. Naive CUDA speedup | `14.94x` to `23.57x` |
| Warp vs. Single-threaded CPU speedup | `18.87x` to `98.49x` |
| Naive CUDA vs. CPU at `xlarge` (`D=256`) | `0.87x` to `0.97x` (naive GPU is slower than CPU) |

---

## 4. The Problem in Simple Words

- **Embedding:** An embedding table `E` is a 2D matrix of `V` rows (vocabulary items) and `D` columns (feature dimension). Each row `i` is a vector of `D` floating-point numbers.
- **Bag:** A bag is a list of row indices into `E`. An Embedding-Bag operation looks up all rows belonging to a bag and combines them by adding them (`SUM`) or averaging them (`MEAN`). Empty bags output all zeros.
- **Irregular access:** Unlike dense matrix multiplication, the row indices inside a bag can point to arbitrary, scattered locations in `E`, and different bags can have different numbers of indices.

### Worked Example (`V = 4`, `D = 3`, 1 bag with indices `[2, 0]`)

Suppose the embedding table `E` is:

| Row Index | Dim 0 | Dim 1 | Dim 2 |
| :---: | :---: | :---: | :---: |
| `0` | 1.0 | 2.0 | 3.0 |
| `1` | 9.0 | 9.0 | 9.0 |
| `2` | 4.0 | 6.0 | 8.0 |
| `3` | 0.5 | 0.5 | 0.5 |

For a bag containing indices `[2, 0]`:
- **SUM output:** `[4.0 + 1.0, 6.0 + 2.0, 8.0 + 3.0]` = `[5.0, 8.0, 11.0]`
- **MEAN output:** `[5.0 / 2, 8.0 / 2, 11.0 / 2]` = `[2.5, 4.0, 5.5]`

---

## 5. The Three Implementations

Before comparing the implementations, here are three key GPU terms:
- **Kernel:** A function written in CUDA C++ that runs on the GPU across many parallel threads.
- **Warp:** A group of 32 GPU threads that execute instructions together in lockstep.
- **Coalesced access:** When neighbouring threads in a warp read or write neighbouring memory addresses at the same time, allowing the GPU memory controller to combine those requests into fewer memory transactions.

| Implementation | Function / Kernel | How Work Is Split | Memory Access Pattern | Role |
| :--- | :--- | :--- | :--- | :--- |
| **CPU Reference** | `cpu_embedding_bag` | Single-threaded C++ loops over bags, dimensions, and indices. | Sequential per dimension inside each bag row. | Ground-truth reference and baseline. |
| **CUDA Naive** | `embag_naive` | One GPU thread handles one entire bag (loops over all `D` dimensions). | **Uncoalesced:** Neighbouring threads work on different bags, so they read distant rows at the same time. | Basic GPU port showing the cost of poor thread mapping. |
| **CUDA Warp** | `embag_warp` | One warp (32 threads) handles one bag. Lane `L` handles dimensions `L, L+32, L+64, ...` | **Coalesced:** All 32 lanes read the same row `idx[i]` together at consecutive float offsets `d = 0..31`. | Optimized GPU kernel that aligns memory reads with warp execution. |

### Why the Warp Version Is Faster

In `embag_naive`, thread 0 reads row `idx_bag0[0]` while thread 1 reads row `idx_bag1[0]` — two completely different memory regions. Each thread triggers separate memory transactions. In `embag_warp`, all 32 threads in a warp cooperate on the **same** bag and the **same** row `idx[i]`, reading 32 consecutive `float32` values (128 bytes) in one coalesced request.

---

## 6. Hardware and Software

| Component | Specification |
| :--- | :--- |
| Laptop | ASUS ROG Strix G614JU |
| Operating System | Windows 11 (64-bit), 16 GB RAM |
| GPU | NVIDIA GeForce RTX 4050 Laptop GPU, 6141 MiB VRAM, Ada Lovelace, Compute Capability 8.9 |
| NVIDIA Driver | 595.97 (`nvidia-smi` reports CUDA 13.2 driver compatibility level) |
| CUDA Toolkit | `nvcc` release 13.5, V13.5.37 |
| Host Compiler | MSVC 14.52 (Visual Studio 2026 Build Tools, v18.12.1) |
| Python / Plotting | Python 3.12, `matplotlib` 3.11 |

---

## 7. Project Structure

```text
PGC_Course_Project/
├── .gitignore                          # Excludes compiled binaries (*.exe, *.obj, *.exp, *.lib, *.pdb)
├── README.md                           # Project documentation, results, analysis, and explanation guide
├── src/
│   └── embedding_bag.cu                # CPU reference, naive CUDA kernel, warp CUDA kernel, and benchmark harness
├── dashboard/
│   ├── server.py                       # Local web server that drives the CUDA program
│   └── index.html                      # Live dashboard page
├── scripts/
│   ├── build.bat                       # Builds embedding_bag.exe (finds Visual Studio itself)
│   ├── ebag.py                         # Shared text hashing and .bag file format
│   ├── prepare_text.py                 # Wikipedia text -> data/text.bag
│   ├── prepare_criteo.py               # Optional: Criteo ads -> data/criteo.bag
│   ├── show_example.py                 # Words -> rows -> vectors -> one vector, step by step
│   ├── compare.py                      # Compares CPU, naive and warp on five parameters
│   ├── run_large.ps1                   # 10M to 40M row benchmarks
│   ├── plot_large.py                   # Graphs for the large-table benchmarks
│   ├── run_all.ps1                     # Runs all 32 benchmark configurations and writes results/results.csv
│   └── plot_results.py                 # Generates execution time and speedup bar charts from results.csv
├── results/
│   ├── results.csv                     # Raw benchmark metrics (1 header + 32 data rows)
│   ├── compare.csv                     # Five-parameter comparison measurements
│   ├── large_synthetic.csv, large_text.csv   # 10M to 40M row results
│   ├── run_log_large_*.txt             # Console output of the large-table runs
│   ├── run_log.txt                     # Full console output from the 32-configuration benchmark run
│   └── plots/
│       ├── compare_1..5_*.png, compare_all.png   # Five-parameter graphs (16:9, for slides)
│       ├── large_time.png, large_speedup.png   # Large-table graphs
│       ├── time_comparison.png         # Log-scale execution time comparison chart
│       └── speedup.png                 # Warp-vs-naive speedup chart
└── docs/
    └── screenshots/                    # Verification screenshots (01 through 16)
```

---

## 8. How to Build and Run

Run all commands from the `PGC_Course_Project` directory in Windows `cmd`:

### Build

```cmd
nvcc -O3 -std=c++17 -arch=sm_89 src\embedding_bag.cu -o embedding_bag.exe
```

### Quick Test (Single Configuration)

```cmd
embedding_bag.exe --tag quick --V 10000 --D 64 --B 20000 --avg 32 --pattern random --lens uniform --mode sum --reps 20
```

### Full Benchmark (All 32 Configurations)

```cmd
powershell -ExecutionPolicy Bypass -File scripts\run_all.ps1 > results\run_log.txt 2>&1
```

### Generate Graphs

```cmd
python scripts\plot_results.py
```

### `embedding_bag.exe` Command-Line Options

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--V` | `10000` | Number of rows (vocabulary size) in embedding table `E`. |
| `--D` | `64` | Embedding dimension (columns per row). |
| `--B` | `20000` | Number of bags to evaluate. |
| `--avg` | `32` | Average number of indices per bag. |
| `--pattern` | `random` | Index pattern: `random` (scattered rows) or `local` (rows within a 256-row window per bag). |
| `--lens` | `uniform` | Bag length distribution: `uniform` (all equal to `--avg`) or `variable` (`0` to `2 * --avg`). |
| `--mode` | `sum` | Reduction mode: `sum` or `mean`. |
| `--tag` | `run` | Label written to the `tag` column in `results/results.csv`. |
| `--reps` | `20` | Number of timed GPU repetitions (CPU uses `min(reps, 3)`). |

---

## 9. Experimental Setup

| Parameter | Value |
| :--- | :--- |
| Table sizes (`V x D`) | `small` (10,000 x 64), `medium` (100,000 x 128), `large` (500,000 x 128), `xlarge` (1,000,000 x 256) |
| Number of bags (`B`) | 20,000 per run |
| Average bag length | 32 (~640,000 total indices per run) |
| Index patterns | `random` (uniformly scattered across `V`), `local` (all rows of a bag inside a 256-row window) |
| Bag lengths | `uniform` (every bag has length 32), `variable` (random length 0 to 64, mean ~32) |
| Modes | `sum` and `mean` (empty bags output 0.0) |
| Data types | `float32` for embeddings/outputs, `int32` for indices/offsets |
| Total configurations | 4 sizes x 2 patterns x 2 length types x 2 modes = 32 |

### Timing and Correctness Methods

- **Median:** The middle value of sorted timing measurements. Using the median reduces the effect of single-run OS or background jitter.
- **CUDA events:** Lightweight GPU-side timestamps (`cudaEventRecord`, `cudaEventElapsedTime`) used to measure **kernel-only** execution time, excluding host-to-device and device-to-host memory copies.
- **Repetitions:** Each GPU kernel runs 3 warm-up iterations followed by 20 timed iterations (median reported). The CPU reference runs 3 timed iterations (median reported).
- **Correctness metric:** Maximum relative error defined as `|GPU - CPU| / (1 + |CPU|)` across all `B * D` outputs. A run passes if both kernels stay below `1e-4`.

---

## 10. Results

### 10.1 Execution Time Graph

![Execution time comparison](results/plots/time_comparison.png)

- **How to read it:** Blue bars show the single-threaded CPU reference (`cpu_ms`), orange bars show the naive CUDA kernel (`naive_ms`), and green bars show the warp-per-bag CUDA kernel (`warp_ms`).
- **Log scale:** The vertical axis uses a logarithmic scale because the warp kernel (`0.14 ms` to `3.68 ms`) is an order of magnitude faster than both the naive kernel and the CPU.

### 10.2 Speedup Graph

![Speedup of warp kernel over naive kernel](results/plots/speedup.png)

- **How to read it:** Each bar shows `naive_ms / warp_ms` for one of the 32 configurations.
- **Red dashed line (`1.0x`):** Marks the break-even point where both kernels would have the same speed. All 32 bars sit well above `1.0x`, ranging from `14.94x` to `23.57x`.

### 10.3 Summary Table: `random / uniform / sum` Case

| Size Tag | `V x D` | CPU (ms) | Naive CUDA (ms) | Warp CUDA (ms) | Warp vs. Naive | Warp vs. CPU | Naive vs. CPU |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `small` | 10,000 x 64 | 12.6398 | 2.4164 | 0.1464 | 16.502x | 86.319x | 5.231x |
| `medium` | 100,000 x 128 | 34.1540 | 18.8795 | 1.0506 | 17.970x | 32.508x | 1.809x |
| `large` | 500,000 x 128 | 39.9472 | 36.4339 | 1.7172 | 21.216x | 23.262x | 1.096x |
| `xlarge` | 1,000,000 x 256 | 69.2177 | 79.2831 | 3.6689 | 21.610x | 18.866x | 0.873x |

### 10.4 Summary Table: All 32 Runs by Size Group (Min to Max Ranges)

| Size Tag | `V x D` | CPU (ms) | Naive (ms) | Warp (ms) | Warp vs. Naive | Warp vs. CPU | Naive vs. CPU |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `small` (8 runs) | 10,000 x 64 | 12.640–14.624 | 2.275–2.416 | 0.141–0.152 | 14.94x–16.50x | 86.32x–98.49x | 5.23x–6.43x |
| `medium` (8 runs) | 100,000 x 128 | 34.154–44.769 | 17.543–20.089 | 0.984–1.063 | 17.68x–18.94x | 32.51x–45.46x | 1.81x–2.45x |
| `large` (8 runs) | 500,000 x 128 | 39.326–50.940 | 34.331–39.156 | 1.603–1.729 | 21.20x–22.79x | 22.90x–30.80x | 1.08x–1.35x |
| `xlarge` (8 runs) | 1,000,000 x 256 | 69.218–80.656 | 74.883–85.695 | 3.409–3.678 | 21.61x–23.57x | 18.87x–22.46x | 0.87x–0.97x |

### 10.5 Screenshots

| Screenshot | Description |
| :--- | :--- |
| ![Hardware check](docs/screenshots/01_nvidia_smi.png) | Hardware check |
| ![nvcc version](docs/screenshots/02_nvcc_version.png) | `nvcc` CUDA Toolkit version output |
| ![Quick test pass](docs/screenshots/03_quick_test_pass.png) | Quick single-configuration test passing correctness |
| ![Full benchmark run](docs/screenshots/04_full_benchmark_run.png) | Full 32-configuration benchmark execution |
| ![Results CSV part 1](docs/screenshots/05_results_csv_part1.png) | `results/results.csv` output (part 1) |
| ![Results CSV part 2](docs/screenshots/05_results_csv_part2.png) | `results/results.csv` output (part 2) |
| ![Time comparison plot](docs/screenshots/06_time_comparison.png) | Generated `time_comparison.png` plot |
| ![Speedup plot](docs/screenshots/07_speedup.png) | Generated `speedup.png` plot |

---

## 11. Analysis

1. **Thread mapping is the main cause of the speedup (coalescing):**
   - `embag_warp` is **14.94x to 23.57x** faster than `embag_naive` across all 32 configurations, with the largest gains at `large` (21.20x–22.79x) and `xlarge` (21.61x–23.57x).
   - Aligning the 32 lanes of a warp across consecutive dimensions `d` lets the GPU fetch entire row slices in coalesced transactions instead of issuing uncoalesced per-thread requests.

2. **Random vs. local access made only a small difference:**
   - In `embag_warp`, `local` indexing was only **2.5% to 7.4%** faster than `random` indexing (for example, at `xlarge / uniform / sum`, `3.4629 ms` vs. `3.6689 ms`, a 5.61% difference). In `embag_naive`, `local` was up to **8.1%** faster.
   - *Hypothesis:* Each embedding row is already a contiguous block of 64 to 256 `float32` values (256 to 1024 bytes). Once a row is fetched, cache lines along that row are already used efficiently, so restricting rows to a 256-row window provides only a modest extra cache hit benefit.

3. **Variable bag lengths had almost no effect at 20,000 bags:**
   - Comparing `uniform` (length 32) vs. `variable` (length 0 to 64, mean ~32) in `embag_warp`, execution time differed by only **-1.56% to +4.39%** (for example, `3.6689 ms` vs. `3.6782 ms` at `xlarge / random / sum`, a +0.25% difference).
   - *Hypothesis:* With 20,000 warps scheduled across the GPU, shorter and longer bags average out across streaming multiprocessors.

4. **At `xlarge`, the naive GPU kernel loses to the single-threaded CPU:**
   - At `xlarge` (`V = 1,000,000`, `D = 256`), `embag_naive` takes **74.88 ms to 85.70 ms**, while `cpu_embedding_bag` takes **69.22 ms to 80.66 ms** (`0.87x` to `0.97x` speedup).
   - This demonstrates that a poor GPU memory-access mapping (uncoalesced reads across 256-float rows) can perform worse than a sequential CPU loop.

5. **`SUM` and `MEAN` have virtually the same speed:**
   - Across all 16 `sum` vs. `mean` pairs in `embag_warp`, the difference is within **0.75%** (for example, `3.6689 ms` vs. `3.6679 ms` at `xlarge / random / uniform`).
   - Dividing by `n` (or multiplying by `1.0f / n`) happens once per dimension after the inner index loop finishes, so it adds negligible overhead compared to memory reads.

6. **Intentional design decisions (not failed tests):**
   - **No shared memory:** Different bags read independent, non-overlapping sets of rows, so staging rows in shared memory offers no reuse across bags.
   - **No warp shuffle reduction:** Each lane `L` owns its own output dimensions (`L, L+32, ...`) and accumulates across indices locally in a register, so threads within a warp never need to exchange partial sums.

---

## 12. Correctness

- All **32 / 32** configurations reported `PASS` against `cpu_embedding_bag` under the threshold `|GPU - CPU| / (1 + |CPU|) < 1e-4`.
- `embag_naive` had `0.000e+00` maximum relative error on all 32 runs because it sums in the exact same order as the CPU loop.
- `embag_warp` had `0.000e+00` error on all `sum` runs and `uniform` `mean` runs, and a maximum relative error of **`3.974e-08`** on `mean` runs with `variable` bag lengths — caused by floating-point rounding differences between `acc / n` (`cpu_embedding_bag`) and `acc * (1.0f / n)` (`embag_warp`). This is over 2,500x smaller than the `1e-4` threshold.

---

## 13. Limitations

- **Single-threaded CPU baseline:** `cpu_embedding_bag` uses one CPU core, which makes GPU-vs-CPU speedups appear larger than they would against an OpenMP multi-threaded CPU implementation.
- **Laptop GPU clock variability:** Mobile GPUs dynamically adjust boost clocks under power and thermal limits, which can introduce small run-to-run variations.
- **Kernel-only GPU timing:** CUDA events time only kernel execution; host-to-device and device-to-host PCIe memory transfers are excluded.
- **No hardware profiler data:** Nsight Compute (`ncu`) was not run, so cache hit rates and memory bandwidth utilization are inferred rather than directly measured.
- **Single bag count:** All runs used `B = 20,000` bags and `avg_len = 32`.
- **Single precision only:** Only `float32` embeddings and `int32` indices were tested.
- **One full sweep:** Results reflect a single execution of `scripts/run_all.ps1` (with 20 GPU repetitions per configuration).

---

## 14. Project Requirements Checklist

| Project Requirement | Where Covered |
| :--- | :--- |
| Implement a CPU reference | `src/embedding_bag.cu` (`cpu_embedding_bag`) |
| Implement a basic CUDA version | `src/embedding_bag.cu` (`embag_naive`) |
| Implement at least one optimized CUDA version | `src/embedding_bag.cu` (`embag_warp`) |
| Test regular and irregular index patterns | `local` vs. `random` in `src/embedding_bag.cu` and `scripts/run_all.ps1` |
| Test uniform and variable bag sizes | `uniform` vs. `variable` in `src/embedding_bag.cu` and `scripts/run_all.ps1` |
| Measure time and speedup | `gpu_median_ms`, `cpu_median_ms`, `results/results.csv`, Section 10 |
| Check correctness with a tolerance | `max_rel_err` (`< 1e-4`) in `src/embedding_bag.cu`, Section 12 |
| Explain results, including where an optimization does not help | Section 11 (e.g., `naive` losing at `xlarge`, `local` vs. `random` small gap) |
| Do not claim unmeasured speedups | Section 3, Section 10, Section 11, Section 13 |

---

## 15. Future Work

- Add a multi-threaded OpenMP CPU baseline for a fairer CPU-vs-GPU comparison.
- Profile `embag_naive` and `embag_warp` with NVIDIA Nsight Compute (`ncu`) to measure achieved DRAM bandwidth, L2 cache hit rates, and warp stall reasons.
- Reduce the copy time measured in Section 18.7, for example with pinned host memory.
- Test vectorized loads (`float4`) and half-precision (`fp16` / `bf16`) embedding tables.

---

## 16. Explain It to the Teacher

### 2-Minute Explanation Script

1. **The task:** An Embedding-Bag looks up variable-length lists of rows ("bags") from a large 2D table and sums or averages them. It is common in recommendation systems and NLP, and its memory accesses are irregular.
2. **Three versions:** We built a single-threaded C++ CPU reference (`cpu_embedding_bag`), a naive CUDA kernel (`embag_naive`) with one thread per bag, and an optimized CUDA kernel (`embag_warp`) with one 32-thread warp per bag.
3. **Why naive fails:** In the naive kernel, adjacent threads process different bags and jump to completely different memory rows, causing uncoalesced memory reads. At `xlarge` (`1M x 256`), the naive GPU kernel is actually slower than the single-threaded CPU (`0.87x` to `0.97x`).
4. **Why warp wins:** In the warp kernel, all 32 threads in a warp read the same row together across consecutive dimensions (`d = L, L+32, ...`). This coalesces memory requests and makes `embag_warp` **14.94x to 23.57x** faster than `embag_naive` across all 32 tests.
5. **Patterns and bag lengths:** Switching from `random` to `local` (256-row window) improved speed by only 2.5%–7.4%, and `variable` bag lengths had almost no impact at 20,000 bags because the rows themselves are already contiguous blocks.
6. **Correctness and rigor:** Every run was timed with CUDA events (median of 20 runs after 3 warm-ups) and verified against the CPU reference. All 32 configurations passed with a maximum relative error of `3.974e-08`, well below `1e-4`.

### Common Q&A

| Question | Short Answer |
| :--- | :--- |
| What is coalesced memory access? | When 32 threads in a warp read consecutive memory addresses at once so the GPU can serve them in a single combined memory transaction. |
| Why did the naive kernel lose to the CPU at `xlarge`? | Each thread read scattered 256-float rows uncoalesced across the GPU, stalling on global memory, whereas the CPU streamed each row sequentially through L1/L2 cache. |
| Why did `random` vs. `local` access make only a small difference? | Each row is already 64–256 contiguous floats (256–1024 bytes), so fetching a single row already utilizes cache lines well regardless of where the next row is. |
| Why is the CPU comparison unfair? | `cpu_embedding_bag` uses only 1 CPU thread; a multi-threaded OpenMP CPU implementation would be faster and narrow the GPU-vs-CPU gap. |
| Why report the median instead of the mean? | The median ignores occasional OS or background-process timing spikes, giving a cleaner measure of typical kernel latency. |
| Why use CUDA events for timing? | CUDA events record timestamps directly on the GPU timeline, accurately measuring kernel-only execution without CPU-GPU synchronization or copy overhead. |

---

## 17. Files

| Path | Purpose |
| :--- | :--- |
| `src/embedding_bag.cu` | C++/CUDA source code for CPU reference, naive kernel, warp kernel, and benchmark runner |
| `scripts/run_all.ps1` | PowerShell script to execute all 32 benchmark configurations |
| `scripts/plot_results.py` | Python script using `matplotlib` to plot `time_comparison.png` and `speedup.png` |
| `results/results.csv` | Benchmark results table (32 data rows) |
| `results/run_log.txt` | Full console output log of the 32-run benchmark |
| `results/plots/time_comparison.png` | Execution time bar chart (log scale) |
| `results/plots/speedup.png` | Warp-vs-naive speedup bar chart |
| `docs/screenshots/01_nvidia_smi.png` | Hardware check screenshot |
| `docs/screenshots/02_nvcc_version.png` | `nvcc` version screenshot |
| `docs/screenshots/03_quick_test_pass.png` | Quick test pass screenshot |
| `docs/screenshots/04_full_benchmark_run.png` | Full benchmark run screenshot |
| `docs/screenshots/05_results_csv_part1.png` | `results.csv` screenshot (part 1) |
| `docs/screenshots/05_results_csv_part2.png` | `results.csv` screenshot (part 2) |
| `docs/screenshots/06_time_comparison.png` | Execution time graph screenshot |
| `docs/screenshots/07_speedup.png` | Speedup graph screenshot |
| `.gitignore` | Git ignore rules for build artifacts |
| `README.md` | This documentation file |

---

## 18. Real Text Dataset, 10M to 40M Row Tables and Live Dashboard

### 18.1 Dataset

| | Wikipedia text |
| :--- | :--- |
| Source | [`enwik9`](https://mattmahoney.net/dc/textdata.html): the first 10^9 bytes of an English Wikipedia dump |
| One bag | One sentence (3 to 128 words) |
| Indices in a bag | Its words, then its neighbouring word pairs |
| Size after preparation | 6,643,745 bags and 201,686,917 indices |
| Bag length | 5 to 255, mean 30.36, median 25 |

Each word or word pair is hashed, and `row = hash % V`, so the same file works for every table size. Different words can share a row (a hash collision). Over the whole dataset, 7.70M rows of the 10M table, 10.41M of the 20M table and 12.31M of the 40M table are used.

**What is real and what is generated:** the row lookups come from real sentences. The embedding values are generated numbers, not trained ones, so the output vectors carry no meaning. The amount and order of memory reads does not depend on the values.

`scripts/prepare_criteo.py` can also prepare the Criteo display-ads dataset. **No Criteo results are reported here**: the dataset must be downloaded separately after accepting its terms.

### 18.2 Results

Each run uses 20,000 bags, spread evenly over the dataset. GPU times are kernel only (median of 20 runs after 3 warm-ups). CPU times are the median of 15 runs after 5 warm-ups. The table shows `sum`; all 20 runs (`sum` and `mean`) are in `results/large_*.csv`.

| Dataset | `V x D` | Table | CPU (ms) | Naive (ms) | Warp (ms) | Warp vs. Naive | Warp vs. CPU |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Synthetic | 10M x 32 | 1.28 GB | 22.84 | 9.98 | 0.478 | 20.88x | 47.8x |
| Synthetic | 20M x 32 | 2.56 GB | 22.14 | 10.01 | 0.478 | 20.93x | 46.3x |
| Synthetic | 40M x 32 | 5.12 GB | 24.48 | 10.05 | 0.482 | 20.84x | 50.8x |
| Synthetic | 10M x 64 | 2.56 GB | 34.28 | 20.02 | 0.934 | 21.43x | 36.7x |
| Synthetic | 10M x 128 | 5.12 GB | 55.55 | 40.07 | 1.863 | 21.51x | 29.8x |
| Wikipedia text | 10M x 32 | 1.28 GB | 12.96 | 2.38 | 0.134 | 17.81x | 96.8x |
| Wikipedia text | 20M x 32 | 2.56 GB | 18.16 | 2.41 | 0.136 | 17.67x | 133.3x |
| Wikipedia text | 40M x 32 | 5.12 GB | 14.09 | 2.42 | 0.136 | 17.76x | 103.6x |
| Wikipedia text | 10M x 64 | 2.56 GB | 25.58 | 5.45 | 0.339 | 16.09x | 75.5x |
| Wikipedia text | 10M x 128 | 5.12 GB | 37.83 | 12.45 | 0.744 | 16.73x | 50.8x |

![Time on 10M to 40M row tables](results/plots/large_time.png)

![Warp speedup on 10M to 40M row tables](results/plots/large_speedup.png)

- **Correctness:** 20 / 20 runs `PASS`. The largest relative error is `3.974e-08`.
- **Warp vs. naive:** `20.81x to 21.61x` on synthetic bags and `16.03x to 17.81x` on Wikipedia text.
- **More rows did not slow the GPU down.** From 10M to 40M rows at `D = 32`, the GPU times stay almost the same, because the number of lookups is the same. One run touches at most about 635,000 different rows, not the whole table.
- **A larger dimension does cost time,** because every lookup reads more floats.
- **Real text is faster than random rows.** The text run makes 607,778 lookups but only 196,139 different rows, because common words repeat. The synthetic run makes 640,000 lookups to 619,932 different rows. *Hypothesis:* repeated rows are often still in the GPU cache, which helps both kernels. Cache hit rates were not measured.
- **CPU times are less steady than GPU times,** so warp vs. naive is the more reliable comparison. This laptop has fast and slow CPU cores and changes its CPU speed: the same 10M x 32 text run took about 12 ms at best and about 21 ms at other times on a fast core. The program now keeps the CPU version on the fast cores.
- **Limit:** the 5.12 GB tables nearly fill the 6 GB GPU. 40M rows at `D = 32` is close to the largest `float32` table this GPU can hold.

### 18.3 How to Run

```cmd
scripts\build.bat
```

Download `https://mattmahoney.net/dc/enwik9.zip` (about 323 MB) to `data\raw\enwik9.zip`, then:

```cmd
python scripts\prepare_text.py
powershell -ExecutionPolicy Bypass -File scripts\run_large.ps1
python scripts\plot_large.py
```

The `data` folder is not on GitHub because it is too large.

### 18.4 Live Dashboard

```cmd
python dashboard\server.py
```

Then open <http://localhost:8000>. It needs Python with `numpy`, works offline, and only accepts connections from the same computer. Without `data\text.bag` it still runs with synthetic bags.

![Live dashboard](docs/screenshots/08_live_dashboard.jpg)

- Type any text. It becomes bag 0, and the other bags come from the chosen dataset.
- CPU, naive and warp run on the same bags. The time graph, speedup bars and PASS/FAIL check update after every run.
- The table size, number of bags and sum/mean can be changed while it runs.
- **Measured live:** all times, speedups, errors, output values and GPU meters. Each live GPU time is the median of 5 runs and each live CPU time is the median of 3, so they vary more than the results above. For small bag counts the kernels take only microseconds and vary the most.
- **Slowed-down illustrations:** the lookup and memory access pictures. They use the real row numbers of the current bags.
- **GPU warm-up:** before each measurement the GPU is kept busy for 0.2 s. Without this, the laptop GPU dropped to a power-saving clock between short runs and warp vs. naive fell from about 18x to 7x.
- **Plug in the charger for a demo.** The dashboard shows a warning on battery.
- For speed, live mode keeps 1 million sentences from across the dataset in memory and picks its bags from those.
- With only 1 bag, the CPU is faster than both GPU kernels: there is too little work to fill the GPU.

### 18.5 Worked Example: Words to One Vector

```cmd
python scripts\show_example.py "the river flows into the sea" mean
```

![Words converted to vectors and combined](docs/screenshots/11_word_to_vector.png)

1. **Words to row numbers:** the 6 words and 5 neighbouring word pairs are hashed to 11 row numbers. "the" appears twice and gets row `1183078` both times.
2. **Rows to vectors:** each row number selects one vector of 32 values from the 10M-row table. The first 6 values are shown, read back from GPU memory.
3. **Vectors to one vector:** the Embedding-Bag averages the 11 vectors into one. For the first value, the sum of the 11 numbers divided by 11 is `0.5380`.

The same calculation in NumPy matches the CUDA warp kernel to within `4.8e-07`. The table values are generated, not trained, so the numbers carry no word meaning.

### 18.6 Screenshots

These are separate runs from the saved benchmark in Section 18.2, so the times differ slightly.

| Screenshot | Description |
| :--- | :--- |
| ![Build](docs/screenshots/09_terminal_build.png) | GPU details, `nvcc` version and build |
| ![Dataset preparation](docs/screenshots/10_terminal_prepare_text.png) | Wikipedia text converted to 6.6 million bags |
| ![Wikipedia runs](docs/screenshots/12_terminal_wikipedia_runs.png) | Wikipedia text on 10M x 32, 40M x 32 and 10M x 128 tables |
| ![Synthetic runs](docs/screenshots/13_terminal_synthetic_runs.png) | Synthetic bags on the same three tables |
| ![Comparison run](docs/screenshots/16_terminal_comparison.png) | Five-parameter comparison (Section 18.7) |
| ![Dashboard results](docs/screenshots/14_dashboard_results.jpg) | Dashboard: correctness check, output vector and run history |

### 18.7 CPU vs. Naive vs. Warp on Five Parameters

```cmd
python scripts\compare.py
```

The dashboard's **Run comparison** button runs the same steps live, with fewer repetitions. Setup: 10M x 32 table, Wikipedia text, `mean`, 20,000 bags unless stated.

| Parameter | CPU | Naive | Warp |
| :--- | :---: | :---: | :---: |
| 1. Execution time (ms) | 12.5 | 2.40 | 0.148 |
| 2. Speedup vs. CPU | 1.00x | 5.20x | 84.0x |
| 3. Irregular access: scattered / nearby time | 0.92x | 1.05x | 1.06x |
| 4. End-to-end time (ms) | 12.5 | 3.22 | 0.792 |
| 5. Scalability: 1 bag (ms) | 0.0006 | 0.0417 | 0.0082 |
| 5. Scalability: 100,000 bags (ms) | 63.2 | 14.9 | 0.732 |

![Five-parameter comparison](results/plots/compare_all.png)

**1 and 2. Execution time and speedup.** Calculation only. Warp is 16.2x faster than naive and 84.0x faster than one CPU thread.

**3. Effect of irregular access.** Both cases use 20,000 generated bags of 32 rows. *Nearby* keeps the rows of a bag within 256 rows of each other; *scattered* takes them from the whole table.
- Scattering the rows makes naive 5% and warp 6% slower. The CPU ratio was 0.92x in this run and between 0.99x and 1.07x in other runs, so it shows no clear effect.
- Warp does not remove the cost of scattered rows. Its advantage comes from how the threads read each row.
- *Hypothesis:* the effect is small because each row is already 32 neighbouring values (128 bytes).

**4. End-to-end time.** Copy the bags to the GPU, calculate, and copy the result back. The CPU has nothing to copy. The embedding table is loaded once and is not included.
- Warp: 0.290 ms copy in + 0.131 ms calculate + 0.371 ms copy out. **Most of warp's time is copying.**
- With copying, warp is 4.06x faster than naive and 15.7x faster than the CPU. These are smaller than the calculation-only speedups.

**5. Scalability.** The same comparison from 1 to 100,000 bags.
- Of the sizes tested, warp beats the CPU from 100 bags, or from 1,000 bags with copying. Naive beats the CPU from 1,000 bags.
- For fewer bags the CPU is the better choice.
- GPU times below about 0.05 ms vary between runs, so small bumps in that part of the graph are not meaningful.

Values are medians: 15 CPU and 20 GPU repetitions per step, with 7 rounds for parameter 3 and 3 rounds for the others. All 35 steps `PASS` the correctness check. Each graph is also saved separately as `results/plots/compare_1_time.png` to `compare_5_scalability.png`.

The dashboard screenshot below is a separate run. The CPU was running slower at that time (21.9 ms instead of 12.5 ms, see Section 18.2), so its speedups vs. the CPU are higher. Warp vs. naive is the steadier comparison.

![Comparison in the dashboard](docs/screenshots/15_dashboard_comparison.jpg)
