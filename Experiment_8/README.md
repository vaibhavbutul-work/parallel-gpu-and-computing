<div align="center">

# Experiment 8 — Mixed Precision Model Training

### FP32 vs Automatic Mixed Precision (AMP) · Batch Size Sweep · Time, Memory, and Accuracy

**Course:** Parallel Computing and GPU Programming (PGC) Laboratory  
**Stack:** Python 3.13.17 · PyTorch 2.14.1+cu132 · torchvision 0.29.1 · matplotlib 3.11.2 · `nvidia-smi`  
**Hardware & Dataset:** Windows · NVIDIA GeForce RTX 5060 Ti (16 GB) · MNIST

![Language](https://img.shields.io/badge/Language-Python%20%2B%20PyTorch-3776ab)
![GPU](https://img.shields.io/badge/GPU-RTX%205060%20Ti-1f2937)
![Speedup](https://img.shields.io/badge/AMP%20Speedup%20(batch%20128)-1.28x-16a34a)
![Memory](https://img.shields.io/badge/AMP%20Memory%20Saved-43--61%25-2563eb)
![Dataset](https://img.shields.io/badge/Dataset-MNIST-f59e0b)

</div>

---

## Overview

Neural network training typically defaults to **FP32** (32-bit single-precision floating point). **Automatic Mixed Precision (AMP)** executes compute-heavy layers—such as 2D convolutions and matrix multiplications—in **FP16** (16-bit half precision) to halve activation memory and leverage GPU **Tensor Cores**, while keeping master weights and numerically sensitive operations (like loss computation and reductions) in FP32.

In this experiment, I trained a compact 4-layer CNN on **MNIST** for **5 epochs** under both **FP32** and **AMP**, sweeping batch sizes across **32, 64, 128, and 256** (8 full runs). For each configuration, I measured **average epoch time** (epochs 2–5, excluding epoch 1 warm-up), **peak GPU memory allocated**, and **test accuracy**.

### Key Findings (NVIDIA GeForce RTX 5060 Ti)

- **Training Speed:** AMP achieved a **1.10× to 1.30× speedup** for batch sizes 64–256 (at batch 128: **14.37 s → 11.24 s/epoch, 1.28× faster**). At batch 32, fixed kernel-launch and Python overhead dominated, yielding **0.99×** (no gain).
- **Peak GPU Memory:** AMP reduced peak allocated memory by **43–61%** across batch sizes 64–256 (at batch 128: **832 MB → 449 MB**).
- **Model Accuracy:** Best-epoch test accuracy stayed between **98.22% and 99.12%** across both modes and all batch sizes (AMP remained within **0.21 percentage points** of FP32).
- **Observed Anomalies:** (1) Epoch time *increased* at larger batch sizes (256 was slower than 64) rather than decreasing; (2) the first run in each Python process included one-time CUDA/cuDNN initialization memory (2,673 MB for FP32 batch 32, 753 MB for AMP batch 32). Both are analyzed in Section 10.

---

## Table of Contents

1. [Aim and Objectives](#1-aim-and-objectives)
2. [Core Concepts](#2-core-concepts)
3. [Experimental Setup](#3-experimental-setup)
4. [Methodology and Workflow](#4-methodology-and-workflow)
5. [Environment Setup](#5-environment-setup)
6. [Implementation](#6-implementation)
7. [Execution Logs](#7-execution-logs)
8. [Results Summary](#8-results-summary)
9. [Performance Analysis](#9-performance-analysis)
10. [Observations, Limitations, and Troubleshooting](#10-observations-limitations-and-troubleshooting)
11. [Discussion Questions](#11-discussion-questions)
12. [Conclusion](#12-conclusion)
13. [Repository Structure & Reproduction](#13-repository-structure--reproduction)
14. [References](#14-references)

---

## 1. Aim and Objectives

**Aim:** Train a convolutional neural network on the GPU and evaluate how **Automatic Mixed Precision (AMP)** and **batch size tuning** affect training time, peak GPU memory, and accuracy.

**Objectives:**
1. Benchmark baseline **FP32** GPU training across epoch time, peak memory, and test accuracy.
2. Enable PyTorch **AMP** (`torch.autocast` + `GradScaler`) and verify how precision is assigned per operation.
3. Compare **FP32 vs. AMP** across batch sizes **32, 64, 128, and 256**.
4. Analyze memory scaling and throughput behavior to identify the fastest configuration.
5. Relate training speedup and memory savings to practical cloud GPU cost reduction.

---

## 2. Core Concepts

### 2.1 FP32 vs. FP16

| Property | FP32 (Single Precision) | FP16 (Half Precision) |
|:--|:--|:--|
| Bit layout | 32 bits (1 sign, 8 exponent, 23 mantissa) | 16 bits (1 sign, 5 exponent, 10 mantissa) |
| Memory per value | 4 bytes | **2 bytes** |
| Max representable value | ~3.4 × 10³⁸ | **65,504** |
| Min normal positive value | ~1.2 × 10⁻³⁸ | **~6.1 × 10⁻⁵** |
| Decimal precision | ~7 digits | ~3 digits |
| Tensor Core acceleration | Not used for standard FP32 | **Enabled** (Compute Capability ≥ 7.0) |

Because FP16 has a much narrower dynamic range, small gradients can **underflow** to zero and large values can **overflow** to `Inf`/`NaN`.

### 2.2 Automatic Mixed Precision (`torch.autocast` & `GradScaler`)

| Component | Precision under AMP |
|:--|:--|
| Master model weights (updated by Adam) | **FP32** |
| `Conv2d` / `Linear` forward & backward | **FP16** (via Tensor Cores) |
| Loss (`F.cross_entropy`), reductions, BatchNorm stats | **FP32** |
| Gradient protection | Dynamic loss scaling via `torch.amp.GradScaler` |

```text
loss ──(× S)──► FP16 backward pass ──► scaled gradients (prevents underflow)
                                    ──► (÷ S) before optimizer.step()
                                    ──► skips step & lowers S if Inf/NaN detected
```

### 2.3 Network Architecture (`src/lab_common.py`)

```text
Input (1 × 28 × 28)
 ├── Conv2d(1 → 64, 3×3)   + BatchNorm2d + ReLU             → 64 × 28 × 28
 ├── Conv2d(64 → 128, 3×3) + BatchNorm2d + ReLU + MaxPool2  → 128 × 14 × 14
 ├── Conv2d(128 → 256, 3×3)+ BatchNorm2d + ReLU + MaxPool2  → 256 × 7 × 7
 ├── Conv2d(256 → 256, 3×3)+ BatchNorm2d + ReLU             → 256 × 7 × 7
 ├── AdaptiveAvgPool2d(1)  + Flatten                        → 256
 └── Linear(256 → 10)                                       → 10 class logits
```

- **Parameters:** ~0.96M trainable parameters (959,744 in the four convolutional layers)
- **Optimizer:** Adam (`lr = 0.001`)
- **Loss Function:** Cross-Entropy (`F.cross_entropy`)

---

## 3. Experimental Setup

| Parameter | Specification |
|:--|:--|
| **GPU** | NVIDIA GeForce RTX 5060 Ti (15.93 GB / 16,311 MiB VRAM) |
| **Tensor Cores** | Available (Compute Capability ≥ 7.0) |
| **Driver / CUDA** | NVIDIA Driver 610.88 (WDDM), CUDA 13.3 (PyTorch built with CUDA 13.2) |
| **Python / PyTorch** | Python 3.13.17 · PyTorch 2.14.1+cu132 · torchvision 0.29.1+cu132 |
| **Dataset** | MNIST (60,000 train + 10,000 test images, 28 × 28 grayscale) |
| **Epochs per Run** | 5 (Epoch 1 treated as warm-up; average time computed over Epochs 2–5) |
| **Batch Sizes** | 32, 64, 128, 256 |

Full environment details are recorded in [`results/system_info.csv`](results/system_info.csv).

---

## 4. Methodology and Workflow

```mermaid
flowchart LR
    A[Environment Check<br/>step0_check.py] --> B[Dataset Preload<br/>lab_common.py]
    B --> C[FP32 Sweep<br/>baseline.py]
    C --> D[AMP Sweep<br/>amp_train.py]
    D --> E[Comparison & Plot<br/>compare.py]
    style C fill:#DBEAFE
    style D fill:#FEF3C7
```

Each `run_experiment(use_amp, batch_size)` call follows the exact same pipeline:
1. Seeds RNG (`torch.manual_seed(0)`), clears CUDA cache, records `base_mem`, and resets `torch.cuda.reset_peak_memory_stats()`.
2. Keeps the entire MNIST dataset resident in GPU memory so CPU data-loading overhead does not skew GPU timing.
3. Trains for **5 epochs** using `torch.randperm` on GPU for shuffling, wrapping forward passes in `torch.autocast("cuda", dtype=torch.float16, enabled=use_amp)` and synchronizing CUDA events around each epoch.
4. Evaluates test accuracy on the 10,000-image test split after every epoch.
5. Logs `avg_epoch_s` (epochs 2–5), `total_s`, `final_acc`, and `peak_mem_mb` (`max_memory_allocated - base_mem`) to `results/results.csv`.

---

## 5. Environment Setup

1. Checked Python (`3.13.17`), `pip` (`26.2.2`), and `nvidia-smi` (RTX 5060 Ti, 16,311 MiB).
2. Bypassed PowerShell script execution restriction for the local session (`Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`) and activated `.venv`.
3. Verified `torch`, `torchvision`, `matplotlib`, and `torch.cuda.is_available() == True` via `src/step0_check.py`.

<p align="center">
  <img src="screenshots/01_python_pip_and_nvidia_smi.png" width="85%" alt="Python, pip and nvidia-smi"><br>
  <em>01 — System Python, pip, and <code>nvidia-smi</code> output.</em>
</p>

<p align="center">
  <img src="screenshots/02_venv_activation_and_package_versions.png" width="85%" alt="venv and package versions"><br>
  <em>02 — Virtual environment activation and PyTorch/CUDA verification.</em>
</p>

<p align="center">
  <img src="screenshots/03_package_check_and_step0_check.png" width="85%" alt="step0 check"><br>
  <em>03 — Running <code>step0_check.py</code>.</em>
</p>

---

## 6. Implementation

All source files live in [`src/`](src):
- [`src/step0_check.py`](src/step0_check.py) — Verifies PyTorch, CUDA availability, GPU name, and VRAM.
- [`src/lab_common.py`](src/lab_common.py) — Downloads/loads MNIST to GPU, defines `Net`, `evaluate()`, `run_experiment()`, and `save_result()`.
- [`src/baseline.py`](src/baseline.py) — Runs the FP32 sweep across batch sizes `[32, 64, 128, 256]`.
- [`src/amp_train.py`](src/amp_train.py) — Runs the AMP sweep across batch sizes `[32, 64, 128, 256]`.
- [`src/compare.py`](src/compare.py) — Aggregates `results.csv`, prints the comparison table, and exports `comparison.csv` + `comparison.png`.

Core training step in `src/lab_common.py`:

```python
scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

for i in range(0, n, batch_size):
    idx = order[i:i + batch_size]
    x, y = train_x[idx], train_y[idx]
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
        loss = F.cross_entropy(model(x), y)
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
```

<p align="center">
  <img src="screenshots/04_lab_common_part1_data_loading.png" width="58%" alt="lab_common part 1">
  <img src="screenshots/05_lab_common_part2_network_and_evaluate.png" width="58%" alt="lab_common part 2"><br>
  <em>04–05 — Dataset preloading, CNN architecture, and evaluation loop in <code>lab_common.py</code>.</em>
</p>

<p align="center">
  <img src="screenshots/06_lab_common_part3_training_function.png" width="58%" alt="lab_common part 3">
  <img src="screenshots/07_lab_common_part4_save_and_mnist_download.png" width="80%" alt="lab_common part 4"><br>
  <em>06–07 — <code>run_experiment()</code>, CSV logging, and initial MNIST download.</em>
</p>

---

## 7. Execution Logs

### 7.1 FP32 Sweep (`python baseline.py`)

```text
Result: {'mode': 'FP32', 'batch_size': 32,  'avg_epoch_s': 12.47, 'total_s': 63.02,  'final_acc': 98.34, 'peak_mem_mb': 2673}
Result: {'mode': 'FP32', 'batch_size': 64,  'avg_epoch_s': 12.09, 'total_s': 60.69,  'final_acc': 97.93, 'peak_mem_mb': 784}
Result: {'mode': 'FP32', 'batch_size': 128, 'avg_epoch_s': 14.37, 'total_s': 72.36,  'final_acc': 96.15, 'peak_mem_mb': 832}
Result: {'mode': 'FP32', 'batch_size': 256, 'avg_epoch_s': 21.57, 'total_s': 108.39, 'final_acc': 96.78, 'peak_mem_mb': 1381}
```

### 7.2 AMP Sweep (`python amp_train.py`)

```text
Result: {'mode': 'AMP',  'batch_size': 32,  'avg_epoch_s': 12.59, 'total_s': 64.73,  'final_acc': 98.11, 'peak_mem_mb': 753}
Result: {'mode': 'AMP',  'batch_size': 64,  'avg_epoch_s': 11.01, 'total_s': 55.53,  'final_acc': 93.75, 'peak_mem_mb': 449}
Result: {'mode': 'AMP',  'batch_size': 128, 'avg_epoch_s': 11.24, 'total_s': 57.11,  'final_acc': 94.51, 'peak_mem_mb': 449}
Result: {'mode': 'AMP',  'batch_size': 256, 'avg_epoch_s': 16.61, 'total_s': 84.26,  'final_acc': 98.40, 'peak_mem_mb': 539}
```

<p align="center">
  <img src="screenshots/08_fp32_batch_sweep_baseline_py.png" width="85%" alt="FP32 sweep"><br>
  <em>08 — FP32 batch sweep output (<code>baseline.py</code>).</em>
</p>

<p align="center">
  <img src="screenshots/09_amp_batch_sweep_amp_train_py.png" width="85%" alt="AMP sweep"><br>
  <em>09 — AMP batch sweep output (<code>amp_train.py</code>).</em>
</p>

<p align="center">
  <img src="screenshots/10_compare_py_code.png" width="58%" alt="compare.py code">
  <img src="screenshots/11_compare_py_output.png" width="70%" alt="compare.py output"><br>
  <em>10–11 — <code>compare.py</code> script and terminal output.</em>
</p>

Full terminal logs are archived in [`results/raw/08_09_11_training_and_compare_output.txt`](results/raw/08_09_11_training_and_compare_output.txt).

---

## 8. Results Summary

### 8.1 FP32 vs. AMP at Batch Size 128

| Metric | FP32 | AMP | Difference (AMP vs. FP32) |
|:--|:--:|:--:|:--|
| Avg. time per epoch (s) | 14.37 | **11.24** | −3.13 s (−21.8%) |
| Total training time, 5 epochs (s) | 72.36 | **57.11** | −15.25 s (−21.1%) |
| Final test accuracy (%) | 96.15 | 94.51 | −1.64 pts (see 8.3) |
| Best-epoch test accuracy (%) | 98.63 | **98.68** | +0.05 pts |
| Peak GPU memory (MB) | 832 | **449** | −383 MB (**−46%**) |
| **Speedup** | 1.00× | **1.28×** | — |

### 8.2 Full Batch Size Sweep

| Batch Size | FP32 Time (s) | FP32 Mem (MB) | FP32 Final Acc (%) | AMP Time (s) | AMP Mem (MB) | AMP Final Acc (%) | AMP Speedup | Memory Saved |
|:-:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| 32 | 12.47 | 2,673 \* | 98.34 | 12.59 | 753 \* | 98.11 | **0.99×** | (72% \*) |
| 64 | 12.09 | 784 | 97.93 | **11.01** | **449** | 93.75 | **1.10×** | **43%** |
| 128 | 14.37 | 832 | 96.15 | 11.24 | 449 | 94.51 | **1.28×** | **46%** |
| 256 | 21.57 | 1,381 | 96.78 | 16.61 | 539 | 98.40 | **1.30×** | **61%** |

*\* First run in its Python process; includes one-time CUDA/cuDNN workspace initialization memory.*

### 8.3 Best-Epoch vs. Final-Epoch Accuracy

| Batch Size | FP32 Final (%) | FP32 Best (%) | AMP Final (%) | AMP Best (%) |
|:-:|:--:|:--:|:--:|:--:|
| 32 | 98.34 | **99.12** | 98.11 | 99.08 |
| 64 | 97.93 | **98.76** | 93.75 | 98.55 |
| 128 | 96.15 | 98.63 | 94.51 | **98.68** |
| 256 | 96.78 | 98.22 | **98.40** | **98.40** |

Without a learning-rate decay schedule over 5 epochs, single-epoch test accuracy fluctuates by a few points late in training (e.g., FP32 batch 256 dipped to 91.09% at epoch 3 before recovering to 98.22% at epoch 4). Comparing **best-epoch accuracy** confirms that AMP does not degrade model quality (max difference ≤ 0.21%).

Raw CSV datasets: [`results/results.csv`](results/results.csv), [`results/comparison.csv`](results/comparison.csv), [`results/epoch_log.csv`](results/epoch_log.csv), [`results/summary_metrics.csv`](results/summary_metrics.csv).

---

## 9. Performance Analysis

Charts below are generated by [`scripts/generate_graphs.py`](scripts/generate_graphs.py) from the recorded CSV logs.

### 9.1 Time per Epoch (FP32 vs. AMP)

<p align="center"><img src="graphs/01_time_per_epoch_fp32_vs_amp.png" width="85%" alt="Time per epoch"></p>

AMP outperforms FP32 at batch sizes 64, 128, and 256. The fastest overall configuration was **AMP at batch 64 (11.01 s/epoch)**.

### 9.2 AMP Speedup Scaling

<p align="center"><img src="graphs/02_amp_speedup_by_batch_size.png" width="75%" alt="AMP speed-up"></p>

AMP speedup scales monotonically with batch size (**0.99× → 1.10× → 1.28× → 1.30×**). Larger batches increase arithmetic intensity per kernel launch, allowing Tensor Cores to amortize fixed Python and optimizer step overhead.

### 9.3 Peak GPU Memory

<p align="center"><img src="graphs/03_peak_gpu_memory.png" width="85%" alt="Peak memory"></p>

Saving forward activations in FP16 cuts memory usage by **43–61%** at batch sizes 64–256, and flattens memory growth as batch size increases.

### 9.4 Test Accuracy per Epoch

<p align="center"><img src="graphs/04_test_accuracy_per_epoch.png" width="100%" alt="Accuracy per epoch"></p>

Both FP32 and AMP converge to ~98–99% within 2–4 epochs and exhibit similar epoch-to-epoch variance.

### 9.5 Lab Comparison Chart (`compare.py`)

<p align="center"><img src="results/raw/comparison_from_lab.png" width="100%" alt="comparison.png from the lab"></p>

---

## 10. Observations, Limitations, and Troubleshooting

**Key Observations:**
1. **AMP Acceleration:** 1.10–1.30× faster for batch ≥ 64; neutral (0.99×) at batch 32 due to per-step launch overhead.
2. **Memory Efficiency:** 43–61% lower peak VRAM for batch ≥ 64.
3. **Epoch Time vs. Batch Size:** Epoch time increased past batch 64 (FP32 throughput dropped from 4,963 img/s at batch 64 to 2,782 img/s at batch 256). On small 28×28 MNIST inputs with 256-channel convolutions, cuDNN algorithm selection (`cudnn.benchmark`) and cache/memory behavior can favor moderate batch sizes.
4. **First-Run Memory Spike:** The first `run_experiment()` in a fresh Python process allocates one-time cuDNN/CUDA workspace memory (2,673 MB in FP32, 753 MB in AMP) before `base_mem` is settled, making batch-32 memory values non-comparable to subsequent runs in the same process.

**Limitations:**
- Tested on MNIST up to batch 256 (~1.4 GB max used out of 16 GB VRAM), so the out-of-memory ceiling was not reached.
- Single sweep per configuration (two FP32 batch-128 runs showed ~6% run-to-run variance: 15.22 s vs. 14.37 s).
- `nvidia-smi -l 1` utilization trace and a Nsight profiler trace were not captured.

**Troubleshooting Notes:**
- **PowerShell `UnauthorizedAccess` on `.venv\Scripts\Activate.ps1`:** Resolved via `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`.
- **`CUDA available: False`:** Ensure the CUDA-enabled PyTorch wheel is installed rather than the CPU-only build.

---

## 11. Discussion Questions

1. **Which gave the bigger benefit: mixed precision or increasing batch size?**  
   **Mixed precision.** AMP sped up every batch ≥ 64 by up to 1.30×, whereas increasing batch size beyond 64 slowed training down on this GPU/dataset (AMP at batch 64 was 1.31× faster than FP32 at batch 128).
2. **Why did accuracy remain nearly identical despite FP16 compute?**  
   Master weights remain in FP32, sensitive reductions/losses stay in FP32, and `GradScaler` prevents small gradient underflow. Best-epoch accuracy differed by ≤ 0.21%.
3. **What is the role of `GradScaler`?**  
   It scales the loss up before `.backward()` so small gradients stay above FP16's minimum normal value (~6.1×10⁻⁵), unscales before `.step()`, and skips updates if any `Inf`/`NaN` occurs.
4. **Why does batch size 32 underutilize the GPU?**  
   Each step processes too few elements to saturate the GPU's SMs, while fixed kernel-launch and Python overhead is paid 1,875 times per epoch.
5. **How does this reduce cloud GPU costs?**  
   At batch 128, AMP cuts 5-epoch runtime by 21.1% (72.36 s → 57.11 s), directly reducing billed GPU-hours by ~21%—and lower VRAM allows deploying on smaller, cheaper GPU instances.

---

## 12. Conclusion

Training a 0.96M-parameter CNN on MNIST across FP32 and AMP on an **NVIDIA GeForce RTX 5060 Ti** demonstrated that **Automatic Mixed Precision** delivers a **1.10–1.30× speedup** and **43–61% peak memory reduction** at batch sizes 64–256 with **zero loss in best-epoch accuracy** (~98.2–99.1%). Meanwhile, increasing batch size beyond 64 degraded epoch time on this workload, underscoring the importance of profiling batch size on the target hardware rather than assuming larger batches are always faster.

---

## 13. Repository Structure & Reproduction

```text
pgc_lab_exp08/
├── README.md
├── graphs/
│   ├── 01_time_per_epoch_fp32_vs_amp.png
│   ├── 02_amp_speedup_by_batch_size.png
│   ├── 03_peak_gpu_memory.png
│   └── 04_test_accuracy_per_epoch.png
├── results/
│   ├── comparison.csv
│   ├── epoch_log.csv
│   ├── results.csv
│   ├── summary_metrics.csv
│   ├── system_info.csv
│   └── raw/
│       ├── 01_03_setup_and_step0_check.txt
│       ├── 08_09_11_training_and_compare_output.txt
│       └── comparison_from_lab.png
├── screenshots/
│   └── 01..11_*.png
├── scripts/
│   ├── generate_graphs.py
│   └── run_all.ps1
└── src/
    ├── step0_check.py
    ├── lab_common.py
    ├── baseline.py
    ├── amp_train.py
    └── compare.py
```

### Reproduce Locally (Windows PowerShell)

```powershell
cd src
python -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
pip install torch torchvision matplotlib --index-url https://download.pytorch.org/whl/cu132

python step0_check.py
python lab_common.py        # downloads MNIST
python baseline.py          # FP32 sweep (32, 64, 128, 256)
python amp_train.py         # AMP sweep (32, 64, 128, 256)
python compare.py           # prints table and generates comparison.csv / comparison.png

# Regenerate report graphs from repository root
cd ..
pip install pandas
python scripts/generate_graphs.py
```

> Delete `src/results.csv` before starting a fresh benchmark run, since `save_result()` appends rows.

---

## 14. References

1. P. Micikevicius et al., *"Mixed Precision Training"*, ICLR 2018.
2. PyTorch Documentation — *Automatic Mixed Precision (`torch.amp`)* & *CUDA Semantics*.
3. NVIDIA Deep Learning Performance Guide — *Train With Mixed Precision* & *Tensor Cores*.
4. IEEE 754-2019 — *Standard for Floating-Point Arithmetic*.
5. Y. LeCun, C. Cortes, and C. J. C. Burges — *The MNIST Database of Handwritten Digits*.
