\# CUDA Embedding-Bag and Irregular Memory-Access Optimization



Course project 12 (GPU Computing / Parallel Computing / CUDA C++).



\## Overview

This project implements the Embedding-Bag operation (SUM and MEAN) in three versions:

1\. \*\*CPU reference\*\*: single-threaded C++ loops, used as the correctness baseline.

2\. \*\*CUDA naive\*\*: one thread per bag, looping over all embedding dimensions.

3\. \*\*CUDA warp\*\*: one warp (32 threads) per bag. Lanes split the embedding dimensions, so neighbouring threads read neighbouring floats (coalesced access).



\## Hardware and software

\- GPU: NVIDIA GeForce RTX 4050 Laptop GPU (6141 MiB VRAM, Compute Capability 8.9)

\- Driver: 595.97 (CUDA version shown by nvidia-smi: 13.2)

\- CUDA Toolkit: 13.5 (nvcc release 13.5, V13.5.37)

\- Host compiler: MSVC 14.52 (Visual Studio 2026 Build Tools)

\- OS: Windows 11



\## Build

From a Developer Command Prompt (after running `vcvars64.bat`), in this folder:



&#x20;   nvcc -O3 -std=c++17 -arch=sm\_89 src\\embedding\_bag.cu -o embedding\_bag.exe



\## Run

Quick test:



&#x20;   embedding\_bag.exe --tag test --V 10000 --D 64 --B 1000 --avg 8 --reps 5



Full benchmark (32 configurations, writes results/results.csv):



&#x20;   powershell -ExecutionPolicy Bypass -File scripts\\run\_all.ps1 > results\\run\_log.txt 2>\&1



Graphs:



&#x20;   python scripts\\plot\_results.py



\## Benchmark setup

\- Vocabulary sizes: 10,000 / 100,000 / 500,000 / 1,000,000 rows

\- Embedding dimensions: 64 / 128 / 128 / 256

\- 20,000 bags per run, average bag length 32 (about 640,000 indices)

\- Index patterns: random (scattered rows) and local (all rows of a bag inside one 256-row window)

\- Bag lengths: uniform (all 32) and variable (0 to 64, mean 32)

\- Modes: SUM and MEAN (empty bags output zero)

\- Timing: CUDA events, kernel-only, median of 20 runs after 3 warm-ups. CPU time is the median of 3 runs.

\- Correctness: every GPU output is compared with the CPU output using relative error below 1e-4.



\## Results

\- All 32 configurations pass the correctness check. The largest error is 3.97e-08, caused by floating-point ordering in MEAN with variable bag lengths.

\- Warp kernel vs naive kernel: about 15x to 24x faster.

\- Warp kernel vs CPU: about 20x to 113x faster.

\- Naive kernel vs CPU at the largest size (D=256): about the same speed (roughly 0.97x to 1.0x).



Full data: `results/results.csv`. Graphs: `results/plots/time\_comparison.png` and `results/plots/speedup.png`. Screenshots: `docs/screenshots/`.



\## Analysis

\- \*\*Thread mapping matters most.\*\* Giving each bag to one warp instead of one thread makes memory access coalesced. This accounts for the 15x to 24x speedup.

\- \*\*Irregular access made little difference.\*\* Random and local index patterns differed by only a few percent. Each row is read as a contiguous block of 128 to 256 floats, so the memory system handles scattered rows well.

\- \*\*Variable bag lengths had little effect\*\* at 20,000 bags, because work is spread across many bags.

\- \*\*A poor GPU mapping can lose to the CPU.\*\* At D=256, the naive kernel was no faster than the single-threaded CPU.

\- \*\*Shared memory and warp reduction were not tested.\*\* Each row is read only once per bag, so staging in shared memory would add overhead without reuse. The warp version needs no cross-lane reduction because each lane owns its own output dimensions.



\## Limitations

\- The CPU reference is single-threaded, so the CPU comparison is not a test against a multi-core CPU.

\- Timings are from a laptop GPU, which may change clock speed under load.

\- Only float32 data and int32 indices were used.

\- Only one bag count (20,000) was tested.



\## Files

\- `src/embedding\_bag.cu`: CPU reference, naive and warp CUDA kernels, benchmark and correctness check

\- `scripts/run\_all.ps1`: runs all 32 configurations

\- `scripts/plot\_results.py`: creates the two graphs from results.csv

\- `results/results.csv`: raw benchmark data

\- `results/run\_log.txt`: full console output of the benchmark

\- `docs/screenshots/`: screenshots for the report

