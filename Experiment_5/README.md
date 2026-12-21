<div align="center">

# Experiment 5 — Neural Network Layers in CUDA
### Matrix Multiplication with Bias · ReLU Activation · Sigmoid Activation · CPU vs. GPU Forward Pass

**Course:** Parallel Computing and GPU Programming (PGC) Laboratory  
**Compiler & Tools:** NVIDIA CUDA Compiler (`nvcc -O2`) · MSVC `cl.exe` (VS 2022 x64 Native Tools)  
**Platform:** Windows 10/11 (64-bit) · NVIDIA GeForce RTX 5060 Ti  

[![GitHub Repo](https://img.shields.io/badge/GitHub-pgc__lab__exp5-blue?logo=github)](https://github.com/yashw-1407/pgc_lab_exp5)
[![Language](https://img.shields.io/badge/Language-CUDA%20C%2B%2B-76b900?logo=nvidia)](https://github.com/yashw-1407/pgc_lab_exp5)
[![GPU](https://img.shields.io/badge/GPU-RTX%205060%20Ti-1f2937)](https://github.com/yashw-1407/pgc_lab_exp5)
[![Kernel Speedup](https://img.shields.io/badge/Kernel--Only%20Speedup-22.67x-16a34a)](https://github.com/yashw-1407/pgc_lab_exp5)
[![End-to-End Speedup](https://img.shields.io/badge/End--to--End%20Speedup-5.49x-2563eb)](https://github.com/yashw-1407/pgc_lab_exp5)
[![Validation](https://img.shields.io/badge/CPU%20vs%20GPU-MATCH%20(0.000000)-16a34a)](https://github.com/yashw-1407/pgc_lab_exp5)

</div>

---

## Abstract

Deep learning workloads are predominantly bottlenecked by linear algebraic tensor operations. In a feed-forward neural network layer, outputs are computed via matrix multiplication followed by bias addition and non-linear activation. Because each neuron's activation is mutually independent across batch items, modern GPUs can evaluate thousands of outputs concurrently across massively parallel streaming multiprocessors (SMs).

In this experiment, a two-layer feed-forward neural network forward inference pipeline is built and evaluated using custom CUDA device kernels:
1. **Layer 1:** $Z_1 = X \times W_1 + b_1 \longrightarrow A_1 = \text{ReLU}(Z_1)$
2. **Layer 2:** $Z_2 = A_1 \times W_2 + b_2 \longrightarrow Y = \text{Sigmoid}(Z_2)$

The forward pass processes a batch of **256 samples** with **128 input features**, a **hidden layer of 64 neurons**, and an **output layer of 10 neurons**. The identical forward pass is executed sequentially on the CPU to validate mathematical precision and benchmark execution speedups.

**Empirical Lab Results on NVIDIA GeForce RTX 5060 Ti (Averaged over 20 runs):**
- **Kernel Correctness:** All three unit tests (Matrix Multiplication + Bias, ReLU, and Sigmoid) **PASSED**.
- **Numerical Accuracy:** Maximum absolute difference between CPU and GPU predictions is **$0.000000$** (**MATCH** within tolerance), perfectly reproducing the lab manual reference values.
- **Compute Execution Times:**
  - **CPU Sequential:** `0.744610 ms`
  - **GPU Kernel-Only:** `0.032840 ms` $\longrightarrow$ **Kernel Speedup: 22.67x**
  - **GPU End-to-End:** `0.135695 ms` (includes PCIe H2D and D2H transfers) $\longrightarrow$ **End-to-End Speedup: 5.49x**
- **PCIe Latency Impact:** Approximately **$75.8\%$** of the GPU end-to-end time is consumed by PCIe bus memory copies and launch overhead rather than pure CUDA arithmetic, illustrating why end-to-end speedup is lower than isolated kernel acceleration.

---

## Table of Contents

1. [Introduction](#1-introduction)
2. [Aim and Learning Objectives](#2-aim-and-learning-objectives)
3. [Neural Network Architecture & Tensor Shapes](#3-neural-network-architecture--tensor-shapes)
4. [Hardware and Software Specifications](#4-hardware-and-software-specifications)
5. [Repository Structure](#5-repository-structure)
6. [CUDA Kernel Implementations](#6-cuda-kernel-implementations)
7. [Step-by-Step Compilation & Execution Guide](#7-step-by-step-compilation--execution-guide)
8. [Empirical Results & Validation Output](#8-empirical-results--validation-output)
9. [Performance Analysis & Graphical Insights](#9-performance-analysis--graphical-insights)
10. [Consolidated Comparison (CPU vs. GPU)](#10-consolidated-comparison-cpu-vs-gpu)
11. [Execution Screenshots](#11-execution-screenshots)
12. [Troubleshooting & Best Practices](#12-troubleshooting--best-practices)
13. [Viva-Voce Questions and Answers](#13-viva-voce-questions-and-answers)
14. [Conclusions](#14-conclusions)
15. [References](#15-references)

---

## 1. Introduction

A feed-forward neural network processes inputs through successive layers composed of linear transformations (weighted sums + bias) followed by non-linear element-wise activations:

```text
    X (256 x 128) [Batch Input]
         │
         ▼   Layer 1: Z1 = X x W1 + b1       (Matrix Multiplication + Bias)
    Z1 (256 x 64)
         │
         ▼   Activation: A1 = ReLU(Z1)       (Element-wise ReLU)
    A1 (256 x 64)
         │
         ▼   Layer 2: Z2 = A1 x W2 + b2      (Matrix Multiplication + Bias)
    Z2 (256 x 10)
         │
         ▼   Activation: Y = Sigmoid(Z2)     (Element-wise Sigmoid)
    Y (256 x 10)  [Final Model Predictions]
```

Executing this forward propagation pipeline on a CPU requires triple-nested sequential loops $\mathcal{O}(M \cdot N \cdot K)$. On a GPU, every output element $(row, col)$ is computed by an independent CUDA thread mapped across 2D thread blocks and grids, delivering massive data parallelism.

---

## 2. Aim and Learning Objectives

### Aim
To implement and benchmark fundamental neural network forward inference layers using custom CUDA kernels (matrix multiplication with bias, ReLU activation, and sigmoid activation), execute the identical forward pass on CPU and GPU, validate numerical precision, measure execution times, and analyze GPU speedup.

### Learning Objectives
1. Understand CUDA thread hierarchies: thread indexing, thread blocks, grid dimensions, and boundary guards.
2. Implement 2D matrix multiplication with row-wise bias addition in CUDA.
3. Implement non-linear activation kernels (`fmaxf` for ReLU, `expf` for Sigmoid).
4. Manage GPU device memory lifecycle (`cudaMalloc`, `cudaMemcpy`, `cudaFree`).
5. Measure pure kernel execution time with high-resolution GPU hardware clocks (`cudaEvent_t`) and end-to-end wall-clock time with `std::chrono`.
6. Contrast kernel compute throughput against PCIe bus data transfer overhead.

---

## 3. Neural Network Architecture & Tensor Shapes

The forward pass operates on deterministic inputs and weights generated using trigonometric sinusoidal functions, ensuring consistent floating-point inputs across both platforms.

| Parameter / Tensor | Dimensions / Shape | Elements | Description |
| :--- | :---: | :---: | :--- |
| **BATCH ($M$)** | `256` | — | Number of input samples in batch |
| **INPUT_SIZE ($K$)** | `128` | — | Number of input features per sample |
| **HIDDEN_SIZE ($N_1$)** | `64` | — | Neurons in intermediate hidden layer |
| **OUTPUT_SIZE ($N_2$)** | `10` | — | Target classification classes |
| **REPEATS** | `20` | — | Averaged iterations for timing stability |
| **Input Matrix ($X$)** | `256 × 128` | 32,768 | Batch feature input tensor |
| **Weight 1 ($W_1$)** | `128 × 64` | 8,192 | Layer 1 weight matrix |
| **Bias 1 ($b_1$)** | `64` | 64 | Layer 1 bias vector |
| **Hidden Activation ($A_1$)** | `256 × 64` | 16,384 | Post-ReLU activation matrix |
| **Weight 2 ($W_2$)** | `64 × 10` | 640 | Layer 2 weight matrix |
| **Bias 2 ($b_2$)** | `10` | 10 | Layer 2 bias vector |
| **Final Output ($Y$)** | `256 × 10` | 2,560 | Post-Sigmoid probability predictions |

---

## 4. Hardware and Software Specifications

| Component | Specification |
| :--- | :--- |
| **GPU Model** | **NVIDIA GeForce RTX 5060 Ti** |
| **Host Operating System** | Windows 10/11 (64-bit) |
| **CUDA Toolkit** | CUDA Toolkit 12.x / 13.x |
| **CUDA Compiler** | `nvcc` (NVIDIA CUDA Compiler Driver) |
| **Host C++ Compiler** | Microsoft Visual C++ Compiler (`cl.exe`, MSVC v143) |
| **Developer Environment** | Visual Studio 2022 (x64 Native Tools Command Prompt) |

---

## 5. Repository Structure

```text
pgc_lab_exp5/
├── README.md                           # Comprehensive documentation and analysis
├── .gitignore                          # Excludes build binaries (*.exe, *.obj) and temporary logs
├── neural_network.cu                   # Root source file (direct lab execution)
├── src/
│   └── neural_network.cu               # Structured source implementation with comments
├── results/
│   ├── performance_results.txt         # Verified lab output text from RTX 5060 Ti execution
│   ├── timing_results.csv              # Numerical timing comparison across CPU and GPU
│   └── summary_metrics.csv             # Computed speedup ratios and transfer breakdowns
├── scripts/
│   └── generate_graphs.py              # Matplotlib script to reproduce all analytical graphs
├── screenshots/
│   ├── 01_compile_and_build.jpg        # Terminal build capture (nvcc -O2 and dir verification)
│   ├── 02_execution_results.jpg        # Official lab benchmark output on RTX 5060 Ti
│   ├── 03_alternate_run.jpg            # Alternate execution demonstrating stability
│   └── output.png                      # Reference result capture
└── graphs/                             # 6 generated high-resolution analytical figures
    ├── 01_network_forward_pass.png
    ├── 02_execution_time_comparison.png
    ├── 03_speedup_kernel_vs_end_to_end.png
    ├── 04_gpu_end_to_end_breakdown.png
    ├── 05_output_validation.png
    └── 06_measured_vs_manual_reference.png
```

---

## 6. CUDA Kernel Implementations

### 6.1 Matrix Multiplication with Bias Kernel
Computes $C[row, col] = \sum_{k=0}^{K-1} A[row, k] \times B[k, col] + \text{bias}[col]$:
```cuda
__global__ void matrixMulBiasKernel(const float* A, const float* B, const float* bias, 
                                    float* C, int M, int N, int K) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < M && col < N) {
        float sum = 0.0f;
        for (int k = 0; k < K; ++k) {
            sum += A[row * K + k] * B[k * N + col];
        }
        C[row * N + col] = sum + bias[col];
    }
}
```
- **Thread Hierarchy:** Launched with 2D block dimensions `dim3 block(16, 16)` ($256$ threads/block).
- **Boundary Guards:** `if (row < M && col < N)` prevents threads in fractional border blocks from corrupting unallocated memory.

### 6.2 ReLU and Sigmoid Activation Kernels
```cuda
// ReLU Kernel: element-wise f(x) = max(0, x)
__global__ void reluKernel(float* values, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) {
        values[idx] = fmaxf(0.0f, values[idx]);
    }
}

// Sigmoid Kernel: element-wise f(x) = 1 / (1 + exp(-x))
__global__ void sigmoidKernel(float* values, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) {
        values[idx] = 1.0f / (1.0f + expf(-values[idx]));
    }
}
```

---

## 7. Step-by-Step Compilation & Execution Guide

> **Crucial Setup Step:** Always open the **x64 Native Tools Command Prompt for VS 2022** (or *Developer Command Prompt for VS 2022*) from the Windows Start menu. A generic PowerShell or Command Prompt will fail with `nvcc fatal: Cannot find compiler 'cl.exe' in PATH`.

### Step 1: Check Driver and Compiler Status
```cmd
:: 1. Verify NVIDIA GPU detection and driver version
nvidia-smi

:: 2. Verify CUDA compiler version
nvcc --version

:: 3. Confirm MSVC C++ compiler is registered in environment PATH
where cl
```

### Step 2: Navigate to Experiment Directory
```cmd
:: Navigate into the project folder
cd /d "%USERPROFILE%\Downloads\Experiment5_CUDA"
```

### Step 3: Compile the CUDA Application
```cmd
:: Compile neural_network.cu with Level-2 optimization into an executable binary
nvcc -O2 neural_network.cu -o neural_network.exe
```
*Flag Explanations:*
- `nvcc`: NVIDIA CUDA Compiler driver invoking both MSVC (host) and CUDA device compilers.
- `-O2`: Enables aggressive compiler optimizations for maximal execution performance.
- `-o neural_network.exe`: Specifies the destination executable binary name.

*(Note for newer NVIDIA 50-series GPUs: If your toolchain requires targeting native architecture directly, you can pass `-arch=sm_120`)*.

### Step 4: Confirm Executable Creation
```cmd
:: Check that the binary executable has been successfully created
dir neural_network.exe
```

### Step 5: Execute the Benchmark
```cmd
:: Run the program to execute unit tests, CPU & GPU forward passes, and output verification
neural_network.exe
```

---

## 8. Empirical Results & Validation Output

### Verified Output on NVIDIA GeForce RTX 5060 Ti

Below is the verbatim terminal output captured during lab execution:

```text
EXPERIMENT 5: NEURAL NETWORK LAYERS IN CUDA
GPU detected: NVIDIA GeForce RTX 5060 Ti

Testing individual CUDA kernels...
Matrix multiplication + bias: PASSED
ReLU: PASSED
Sigmoid: PASSED

Forward-pass dimensions:
Input: 256 x 128
Hidden layer: 256 x 64
Output: 256 x 10

Average CPU compute time: 0.744610 ms
Average GPU kernel-only time: 0.032840 ms
Average GPU end-to-end time: 0.135695 ms
Kernel-only speedup: 22.673874x
End-to-end speedup: 5.487380x

Maximum absolute output difference: 0.000000
CPU and GPU outputs: MATCH (within tolerance)

First 10 output values (GPU):
0.498196 0.503101 0.508006 0.512911 0.517814 0.497729 0.502638 0.507548 0.512457 0.517364
```

### Numerical Accuracy Verification

The first 10 floating-point outputs on the GPU were verified against the lab manual's reference numbers:

| Index | GPU Observed Value | Reference Value | Absolute Difference | Verification Status |
| :---: | :---: | :---: | :---: | :---: |
| `[0]` | `0.498196` | `0.498196` | `0.000000` | ✅ Exact Match |
| `[1]` | `0.503101` | `0.503101` | `0.000000` | ✅ Exact Match |
| `[2]` | `0.508006` | `0.508006` | `0.000000` | ✅ Exact Match |
| `[3]` | `0.512911` | `0.512911` | `0.000000` | ✅ Exact Match |
| `[4]` | `0.517814` | `0.517814` | `0.000000` | ✅ Exact Match |
| `[5]` | `0.497729` | `0.497729` | `0.000000` | ✅ Exact Match |
| `[6]` | `0.502638` | `0.502638` | `0.000000` | ✅ Exact Match |
| `[7]` | `0.507548` | `0.507548` | `0.000000` | ✅ Exact Match |
| `[8]` | `0.512457` | `0.512457` | `0.000000` | ✅ Exact Match |
| `[9]` | `0.517364` | `0.517364` | `0.000000` | ✅ Exact Match |

---

## 9. Performance Analysis & Graphical Insights

### 9.1 Fig. 1 — Neural Network Forward Pass Pipeline

<p align="center">
  <img src="graphs/01_network_forward_pass.png" width="95%" alt="Forward Pass Pipeline">
</p>

*Data streams sequentially across four CUDA kernels on the default stream: `matrixMulBiasKernel` $\to$ `reluKernel` $\to$ `matrixMulBiasKernel` $\to$ `sigmoidKernel`.*

### 9.2 Fig. 2 — Execution Time Comparison (CPU vs. GPU)

<p align="center">
  <img src="graphs/02_execution_time_comparison.png" width="85%" alt="Execution Time Comparison">
</p>

- **CPU Compute Time:** `0.744610 ms` (Sequential loops in host RAM)
- **GPU Kernel-Only Time:** `0.032840 ms` (Pure parallel execution on GPU CUDA cores)
- **GPU End-to-End Time:** `0.135695 ms` (Includes PCIe data transfers)

### 9.3 Fig. 3 — GPU Speedup: Kernel-Only vs. End-to-End

<p align="center">
  <img src="graphs/03_speedup_kernel_vs_end_to_end.png" width="80%" alt="Speedup Comparison">
</p>

$$\text{Kernel Speedup} = \frac{T_{\text{CPU}}}{T_{\text{GPU\_Kernel}}} = \frac{0.744610\text{ ms}}{0.032840\text{ ms}} = \mathbf{22.67\times}$$

$$\text{End-to-End Speedup} = \frac{T_{\text{CPU}}}{T_{\text{GPU\_Total}}} = \frac{0.744610\text{ ms}}{0.135695\text{ ms}} = \mathbf{5.49\times}$$

### 9.4 Fig. 4 — GPU End-to-End Runtime Breakdown

<p align="center">
  <img src="graphs/04_gpu_end_to_end_breakdown.png" width="85%" alt="GPU End-to-End Breakdown">
</p>

- **Kernel Computation:** Only **$24.2\%$** (`0.0328 ms`) of total execution is actual GPU arithmetic.
- **Memory Copies & Overhead:** **$75.8\%$** (`0.1028 ms`) is spent transferring input tensors over the PCIe bus and synchronizing the device stream.
- **Key Takeaway:** For small neural networks, memory bus bandwidth is the primary performance bottleneck. As batch size and layer dimensions scale up, compute time grows asymptotically faster than transfer time ($\mathcal{O}(N^3)$ vs $\mathcal{O}(N^2)$), enabling end-to-end speedups to approach kernel-only limits.

### 9.5 Fig. 5 — Output Validation Distribution

<p align="center">
  <img src="graphs/05_output_validation.png" width="85%" alt="Output Validation">
</p>

*Observed values on the RTX 5060 Ti overlay precisely on top of the reference baseline across all output neurons.*

### 9.6 Fig. 6 — Measured Performance vs. Lab Reference

<p align="center">
  <img src="graphs/06_measured_vs_manual_reference.png" width="85%" alt="Measured vs Reference Run">
</p>

---

## 10. Consolidated Comparison (CPU vs. GPU)

| Evaluation Metric | CPU Sequential | GPU Kernel-Only | GPU End-to-End (PCIe) | Reference Run (RTX 4500 Ada) |
| :--- | :---: | :---: | :---: | :---: |
| **Execution Time** | `0.744610 ms` | **`0.032840 ms`** | `0.135695 ms` | `0.026517 ms` (Kernel) |
| **Speedup vs. CPU** | $1.00\times$ (Baseline) | **$22.67\times$** | **$5.49\times$** | $19.87\times$ (Kernel) |
| **Data Transfers Included?** | N/A (Local Host RAM) | No | **Yes (H2D & D2H)** | No |
| **Timing Mechanism** | `std::chrono` | `cudaEvent_t` | `std::chrono` | `cudaEvent_t` |
| **Max Absolute Error** | $0.000000$ | $0.000000$ | $0.000000$ | $0.000000$ |
| **Correctness Status** | Reference | **MATCH** | **MATCH** | **MATCH** |

---

## 11. Execution Screenshots

### Screenshot 1: Compilation and Binary Verification
Shows successful compilation using `nvcc -O2` in the VS 2022 Command Prompt and verifying binary creation via `dir`:

![Compilation and Build](screenshots/01_compile_and_build.jpg)

### Screenshot 2: Official Execution and Validation Output
Shows unit test verification, execution timing, speedup calculations, and the first 10 output values on the RTX 5060 Ti:

![Execution Results](screenshots/02_execution_results.jpg)

### Screenshot 3: Alternate Performance Run
Demonstrates benchmark consistency and timing stability across independent runs:

![Alternate Run](screenshots/03_alternate_run.jpg)

---

## 12. Troubleshooting & Best Practices

| Symptom / Error | Root Cause | Solution |
| :--- | :--- | :--- |
| `nvcc fatal : Cannot find compiler 'cl.exe' in PATH` | Terminal lacks MSVC environment variables. | Launch **x64 Native Tools Command Prompt for VS 2022** from Start menu. |
| `LINK : fatal error LNK1104: cannot open file 'neural_network.exe'` | Application is currently executing, or folder is read-only (e.g. `C:\Windows\System32`). | Close any active instances of `neural_network.exe`; ensure working directory is in `Downloads` or `Documents`. |
| `CUDA error: the provided PTX was compiled with an unsupported toolchain` | GPU architecture newer than default compiler target. | Add native architecture flag: `nvcc -O2 -arch=sm_120 neural_network.cu -o neural_network.exe`. |
| `No CUDA-capable NVIDIA GPU was detected` | Driver issue or device running on integrated graphics. | Run `nvidia-smi` to confirm driver installation and GPU visibility. |
| Kernel test fails or outputs `DO NOT MATCH` | Indexing calculation error or missing boundary check. | Verify: `int row = blockIdx.y * blockDim.y + threadIdx.y; int col = blockIdx.x * blockDim.x + threadIdx.x;` and boundary check `if (row < M && col < N)`. |

---

## 13. Viva-Voce Questions and Answers

<details>
<summary><b>1. What is a CUDA kernel?</b></summary>
A CUDA kernel is a function declared with the <code>__global__</code> qualifier that executes on the GPU device in parallel. It is executed by thousands of threads organized into 1D, 2D, or 3D thread blocks and grids.
</details>

<details>
<summary><b>2. What is the difference between host and device memory?</b></summary>
Host memory is system RAM accessible by the CPU, whereas device memory is dedicated high-bandwidth GDDR memory located on the GPU card. Because the CPU and GPU have separate physical address spaces, data must be transferred across the PCIe bus using <code>cudaMemcpy</code>.
</details>

<details>
<summary><b>3. What do blockIdx, blockDim, and threadIdx represent?</b></summary>
<ul>
  <li><code>threadIdx</code>: 3D coordinates of a thread within its thread block.</li>
  <li><code>blockDim</code>: Dimensions (number of threads) of each thread block.</li>
  <li><code>blockIdx</code>: 3D coordinates of a thread block within the execution grid.</li>
</ul>
Combined, they uniquely identify the global output element processed by each thread:
<code>int col = blockIdx.x * blockDim.x + threadIdx.x;</code>
</details>

<details>
<summary><b>4. Why is a boundary check required in a CUDA kernel?</b></summary>
Grid dimensions are allocated as multiples of block dimensions (e.g. multiples of 16). When matrix dimensions are not exact multiples of block sizes, surplus threads are launched. Boundary checks (<code>if (row < M && col < N)</code>) stop extra threads from reading or writing out-of-bounds memory.
</details>

<details>
<summary><b>5. Why are CUDA events used for kernel-only timing?</b></summary>
CUDA kernel launches are asynchronous with respect to the CPU. Standard host clocks (such as <code>std::chrono</code>) return immediately after queuing the launch. CUDA events (<code>cudaEventRecord</code>) record GPU hardware timestamps directly on the device stream, delivering sub-millisecond measurement accuracy.
</details>

<details>
<summary><b>6. What causes the gap between kernel-only speedup and end-to-end speedup?</b></summary>
End-to-end timing includes PCIe bus latency for copying input data, weights, and biases to device memory (Host-to-Device) and transferring outputs back (Device-to-Host). For small tensor sizes, PCIe data transfer overhead dominates total execution time.
</details>

---

## 14. Conclusions

1. **Successful GPU Acceleration:** Custom CUDA kernels for matrix multiplication with bias, ReLU, and Sigmoid activations achieved a **22.67x kernel-only speedup** and a **5.49x end-to-end speedup** on an NVIDIA GeForce RTX 5060 Ti.
2. **Mathematical Equivalence:** CPU and GPU outputs exhibited a maximum absolute difference of **$0.000000$**, validating numerical precision across all forward pass layers.
3. **PCIe Transfer Overhead:** For small tensor workloads, **$75.8\%$** of end-to-end latency is spent on PCIe bus transfers, highlighting the critical importance of keeping intermediate activations on the GPU across multi-layer deep neural networks.

---

## 15. References

1. J. Nickolls, I. Buck, M. Garland, and K. Skadron, *Scalable Parallel Programming with CUDA*, Queue, Vol. 6, No. 2, pp. 40–53, 2008.
2. D. Kirk and W. Hwu, *Programming Massively Parallel Processors: A Hands-on Approach*, Morgan Kaufmann, 4th Edition.
3. NVIDIA Corporation, *CUDA C++ Programming Guide*, Version 12.x / 13.x.
4. Cloud and GPU Computing Laboratory Manual, *Experiment 5: Neural Network Layers in CUDA*.

---
<div align="center"><sub>Experiment 5 · Parallel Computing and GPU Programming Laboratory</sub></div>
