# Experiment 7: GPU Profiling, Utilization & Stream Overlap

## 1. Aim
To profile a PyTorch GPU workload (`gpu_workload.py`) and quantify how **pinned host memory**, **non-blocking HtoD/DtoH transfers**, and **double-buffered multi-stream execution** improve GPU utilization, reduce idle gaps, and overlap data transfers with kernel execution using `torch.profiler` (`analyze_trace.py`) and `nvidia-smi`.

---

## 2. System & Environment Configuration
| Component | Specification |
|---|---|
| **GPU** | NVIDIA RTX 4500 Ada Generation |
| **PyTorch** | `2.11.0+cu128` (CUDA runtime `12.8`) |
| **NumPy** | `2.5.5` |
| **Python** | `3.14` (64-bit Windows) |
| **Workload Config** | 200 batches (`16384 x 1024` float32 = **67 MB/batch**), `reps = 3` (`y = relu(y @ w) * 0.5 + 1.0`, `.sum(dim=1)`) |

---

## 3. Repository Structure
```text
.
├── gpu_workload.py                      # Baseline & optimized PyTorch CUDA workload + profiler
├── analyze_trace.py                     # Chrome trace analyzer (GPU util, idle gaps, copy overlap)
├── trace_baseline.json                  # Exported PyTorch profiler trace (baseline, 10 batches)
├── trace_optimized.json                 # Exported PyTorch profiler trace (optimized, 10 batches)
├── smi_baseline.csv                     # nvidia-smi utilization & VRAM log (100 ms interval)
├── smi_optimized.csv                    # nvidia-smi utilization & VRAM log (100 ms interval)
├── results/
│   ├── cuda%20download.png              # Python 64-bit check & pip/PyTorch download start
│   ├── cuda.png                         # PyTorch 2.11.0+cu128 installation
│   ├── numpy.png                        # PyTorch CUDA check & NumPy 2.5.5 installation
│   ├── requirements.png                 # Environment verification & nvidia-smi logging commands
│   ├── workload2.png                    # Baseline workload & profiler output
│   ├── workload1.png                    # Optimized workload & profiler output
│   ├── analyze.png                      # Trace analyzer output (kernel & memcpy breakdown)
│   ├── analyze1.png                     # Trace analyzer summary comparison
│   ├── performance_comparison.png       # Throughput, utilization & trace breakdown graph
│   └── smi_utilization_graph.png        # nvidia-smi GPU utilization time-series plot
└── README.md
```

---

## 4. Implementation & Optimization Strategy

1. **Baseline (`--mode baseline`):**
   * Uses **pageable** host memory tensors.
   * Executes synchronously on the default CUDA stream: copy batch to GPU (`HtoD`) $\rightarrow$ compute $\rightarrow$ copy result back (`DtoH`), causing large idle gaps between batches.
2. **Optimized (`--mode optimized`):**
   * Allocates **pinned** host memory (`pin_memory()`) for faster DMA transfers.
   * Uses two dedicated CUDA streams (`copy_s` and `comp_s`) with **double-buffered** device tensors (`buf[0]`, `buf[1]`) and CUDA events (`copied`, `freed`) so batch $i+1$ is copied asynchronously while batch $i$ is computing.
3. **Trace Analysis (`analyze_trace.py`):**
   * Parses Chrome traces (`trace_baseline.json`, `trace_optimized.json`), merges kernel and `gpu_memcpy` intervals, computes GPU utilization, detects idle gaps $> 50\ \mu\text{s}$, classifies kernels as `compute-bound` (GEMM/CUTLASS) vs. `memory-bound`, and measures copy-kernel overlap.

---

## 5. Execution Steps

```bat
:: 1. Run baseline workload with profiling
python gpu_workload.py --mode baseline --profile

:: 2. Run optimized workload with profiling
python gpu_workload.py --mode optimized --profile

:: 3. Analyze and compare exported Chrome traces
python analyze_trace.py trace_baseline.json trace_optimized.json

:: 4. (Optional) Log GPU utilization via nvidia-smi in parallel
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv -lms 100 > smi_baseline.csv
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv -lms 100 > smi_optimized.csv
```

---

## 6. Screenshots

### Setup & Environment Verification
| Step | Screenshot |
|---|---|
| **Python & PyTorch `cu128` Download** | ![CUDA Download](results/cuda%20download.png) |
| **PyTorch `2.11.0+cu128` Installation** | ![PyTorch Install](results/cuda.png) |
| **CUDA Verification & NumPy Install** | ![NumPy & CUDA Check](results/numpy.png) |
| **Final Environment & `nvidia-smi` Setup** | ![Requirements Check](results/requirements.png) |

### Workload Execution & Profiling
#### Baseline Mode (`--mode baseline --profile`)
![Baseline Workload Output](results/workload2.png)

#### Optimized Mode (`--mode optimized --profile`)
![Optimized Workload Output](results/workload1.png)

### Trace Analysis (`analyze_trace.py`)
![Trace Analysis Details](results/analyze.png)
![Trace Analysis Summary](results/analyze1.png)

---

## 7. Results & Performance Comparison

### End-to-End Workload (200 Batches, 67 MB/batch)
| Metric | Baseline | Optimized | Improvement |
|---|---:|---:|---:|
| **Total Time** | 2.485 s | 1.524 s | **1.63x faster** |
| **Latency per Batch** | 12.43 ms | 7.62 ms | **-38.7%** |
| **Throughput** | 80.5 batches/s | 131.2 batches/s | **+63.0%** |
| **Checksum** | `4.198830e+09` | `4.198830e+09` | Exact match |

### 10-Batch Profiled Trace Analysis (`analyze_trace.py`)
| Metric | `trace_baseline.json` | `trace_optimized.json` |
|---|---:|---:|
| **Profiled Window** | 129.23 ms | **86.40 ms** |
| **Kernel Busy Time** | 73.59 ms | 74.83 ms |
| **GPU Utilization** | 56.9 % | **86.6 %** |
| **Copy Busy Time** | 49.37 ms | **28.57 ms** |
| **Copy Overlapped with Kernel** | 0.00 ms | **22.57 ms** |
| **Idle Gaps (> 50 us)** | 9 gaps (**46.00 ms** total) | 9 gaps (**1.23 ms** total) |
| **HtoD Transfer Type** | Pageable $\rightarrow$ Device (49.33 ms) | Pinned $\rightarrow$ Device (**28.54 ms**) |

---

## 8. Graphs

### Throughput, GPU Utilization & Trace Breakdown
![Performance Comparison Graph](results/performance_comparison.png)

### `nvidia-smi` GPU Utilization Time-Series
![nvidia-smi Utilization Graph](results/smi_utilization_graph.png)

---

## 9. Key Observations
1. **Pinned Memory Speeds Up Transfers:** Switching from pageable to pinned host memory reduced `Memcpy HtoD` time across 10 profiled batches from **49.33 ms** to **28.54 ms** (-42.1%).
2. **Double-Buffered Streams Hide Transfer Latency:** Using `copy_s` and `comp_s` with `copied`/`freed` events achieved **22.57 ms** of copy-kernel overlap (up from **0.00 ms** in baseline).
3. **Idle Gaps Nearly Eliminated:** Total GPU idle gap time (> 50 us) dropped from **46.00 ms** to **1.23 ms**, boosting profiled GPU utilization from **56.9%** to **86.6%** and overall throughput from **80.5** to **131.2 batches/s**.
