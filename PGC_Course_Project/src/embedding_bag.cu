// src/embedding_bag.cu
// Embedding-Bag (SUM / MEAN): CPU reference, naive CUDA, warp-per-bag CUDA.
// Build: nvcc -O3 -std=c++17 -arch=sm_89 src\embedding_bag.cu -o embedding_bag.exe

#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

#define CUDA_CHECK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    fprintf(stderr, "CUDA error: %s (%s:%d)\n", cudaGetErrorString(e_), __FILE__, __LINE__); \
    exit(EXIT_FAILURE); } } while (0)

// ---------------- Configuration ----------------
struct Config {
    int V = 10000;                  // vocabulary rows
    int D = 64;                     // embedding dimension
    int B = 20000;                  // number of bags
    int avg_len = 32;               // average bag length
    std::string pattern = "random"; // random | local
    std::string lens = "uniform";   // uniform | variable
    std::string mode = "sum";       // sum | mean
    std::string tag = "run";
    int reps = 20;
    int warmup = 3;
};

struct Data {
    std::vector<float> E;  // V*D embedding table (row-major)
    std::vector<int> idx;  // flattened indices
    std::vector<int> off;  // B+1 bag boundaries
};

// ---------------- Data generation ----------------
Data make_data(const Config& c, unsigned seed = 42) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> uf(0.f, 1.f);
    std::uniform_int_distribution<int> ur(0, c.V - 1);
    std::uniform_int_distribution<int> ulen(0, 2 * c.avg_len);  // mean = avg_len

    Data d;
    d.E.resize((size_t)c.V * c.D);
    for (auto& x : d.E) x = uf(rng);

    d.off.resize(c.B + 1);
    d.off[0] = 0;
    for (int b = 0; b < c.B; ++b) {
        int len = (c.lens == "variable") ? ulen(rng) : c.avg_len;
        d.off[b + 1] = d.off[b] + len;
    }

    d.idx.resize(d.off[c.B]);
    for (int b = 0; b < c.B; ++b) {
        int center = ur(rng);
        for (int i = d.off[b]; i < d.off[b + 1]; ++i) {
            if (c.pattern == "local")   // all rows of a bag come from one 256-row window
                d.idx[i] = (center + (int)(rng() % 256)) % c.V;
            else                        // scattered random rows
                d.idx[i] = ur(rng);
        }
    }
    return d;
}

// ---------------- CPU reference ----------------
void cpu_embedding_bag(const float* E, int D, const int* idx, const int* off,
                       int B, int mode, float* out) {
    for (int b = 0; b < B; ++b) {
        int s = off[b], e = off[b + 1], n = e - s;
        for (int d = 0; d < D; ++d) {
            float acc = 0.f;
            for (int i = s; i < e; ++i) acc += E[(size_t)idx[i] * D + d];
            if (mode == 1 && n > 0) acc /= n;     // MEAN
            out[(size_t)b * D + d] = acc;         // empty bag -> 0
        }
    }
}

// ---------------- CUDA naive: one thread per bag ----------------
__global__ void embag_naive(const float* E, int D, const int* idx, const int* off,
                            int B, int mode, float* out) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    int s = off[b], e = off[b + 1], n = e - s;
    for (int d = 0; d < D; ++d) {
        float acc = 0.f;
        for (int i = s; i < e; ++i) acc += E[(size_t)idx[i] * D + d];
        if (mode == 1 && n > 0) acc /= n;
        out[(size_t)b * D + d] = acc;
    }
}

// ---------------- CUDA warp: one warp (32 threads) per bag ----------------
// Lane L reads dims L, L+32, L+64, ... so neighbouring lanes touch neighbouring floats.
__global__ void embag_warp(const float* E, int D, const int* idx, const int* off,
                           int B, int mode, float* out) {
    int b = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;   // warp id = bag id
    int lane = threadIdx.x & 31;
    if (b >= B) return;
    int s = off[b], e = off[b + 1], n = e - s;
    float scale = (mode == 1 && n > 0) ? 1.0f / n : 1.0f;
    for (int d = lane; d < D; d += 32) {
        float acc = 0.f;
        for (int i = s; i < e; ++i) acc += E[(size_t)idx[i] * D + d];
        out[(size_t)b * D + d] = acc * scale;
    }
}

// ---------------- Timing helpers ----------------
template <class F>
float gpu_median_ms(F launch, int warmup, int reps) {
    for (int i = 0; i < warmup; ++i) launch();
    CUDA_CHECK(cudaDeviceSynchronize());
    cudaEvent_t a, b;
    CUDA_CHECK(cudaEventCreate(&a));
    CUDA_CHECK(cudaEventCreate(&b));
    std::vector<float> t(reps);
    for (int i = 0; i < reps; ++i) {
        CUDA_CHECK(cudaEventRecord(a));
        launch();
        CUDA_CHECK(cudaEventRecord(b));
        CUDA_CHECK(cudaEventSynchronize(b));
        CUDA_CHECK(cudaEventElapsedTime(&t[i], a, b));
    }
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    std::nth_element(t.begin(), t.begin() + reps / 2, t.end());
    return t[reps / 2];
}

template <class F>
double cpu_median_ms(F f, int reps) {
    std::vector<double> t(reps);
    for (int i = 0; i < reps; ++i) {
        auto s = std::chrono::high_resolution_clock::now();
        f();
        auto e = std::chrono::high_resolution_clock::now();
        t[i] = std::chrono::duration<double, std::milli>(e - s).count();
    }
    std::nth_element(t.begin(), t.begin() + reps / 2, t.end());
    return t[reps / 2];
}

double max_rel_err(const std::vector<float>& ref, const std::vector<float>& got) {
    double m = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        double e = std::fabs((double)got[i] - ref[i]) / (1.0 + std::fabs((double)ref[i]));
        m = std::max(m, e);
    }
    return m;
}

// ---------------- Main ----------------
int main(int argc, char** argv) {
    Config c;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() {
            if (i + 1 >= argc) { fprintf(stderr, "missing value for %s\n", a.c_str()); exit(1); }
            return std::string(argv[++i]);
        };
        if      (a == "--V")       c.V = std::stoi(next());
        else if (a == "--D")       c.D = std::stoi(next());
        else if (a == "--B")       c.B = std::stoi(next());
        else if (a == "--avg")     c.avg_len = std::stoi(next());
        else if (a == "--pattern") c.pattern = next();
        else if (a == "--lens")    c.lens = next();
        else if (a == "--mode")    c.mode = next();
        else if (a == "--tag")     c.tag = next();
        else if (a == "--reps")    c.reps = std::stoi(next());
        else { fprintf(stderr, "unknown argument: %s\n", a.c_str()); return 1; }
    }
    int mode = (c.mode == "mean") ? 1 : 0;

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("GPU: %s | VRAM: %.0f MB\n", prop.name, prop.totalGlobalMem / 1048576.0);

    Data d = make_data(c);
    int total_idx = d.off[c.B];
    size_t nOut = (size_t)c.B * c.D;
    std::vector<float> ref(nOut), out_naive(nOut), out_warp(nOut);

    printf("Config: tag=%s V=%d D=%d B=%d indices=%d pattern=%s lens=%s mode=%s\n",
           c.tag.c_str(), c.V, c.D, c.B, total_idx, c.pattern.c_str(), c.lens.c_str(), c.mode.c_str());

    // CPU reference (timed)
    double cpu_ms = cpu_median_ms([&] {
        cpu_embedding_bag(d.E.data(), c.D, d.idx.data(), d.off.data(), c.B, mode, ref.data());
    }, std::min(c.reps, 3));

    // Device buffers
    float *dE, *dOut;
    int *dIdx, *dOff;
    CUDA_CHECK(cudaMalloc(&dE, d.E.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dOut, nOut * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dIdx, std::max(total_idx, 1) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&dOff, (c.B + 1) * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(dE, d.E.data(), d.E.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dIdx, d.idx.data(), total_idx * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dOff, d.off.data(), (c.B + 1) * sizeof(int), cudaMemcpyHostToDevice));

    const int threads = 128;
    int blocks_naive = (c.B + threads - 1) / threads;
    int blocks_warp  = (c.B * 32 + threads - 1) / threads;

    auto run_naive = [&] {
        embag_naive<<<blocks_naive, threads>>>(dE, c.D, dIdx, dOff, c.B, mode, dOut);
        CUDA_CHECK(cudaGetLastError());
    };
    auto run_warp = [&] {
        embag_warp<<<blocks_warp, threads>>>(dE, c.D, dIdx, dOff, c.B, mode, dOut);
        CUDA_CHECK(cudaGetLastError());
    };

    // Kernel-only GPU timing (excludes host<->device copies)
    float naive_ms = gpu_median_ms(run_naive, c.warmup, c.reps);
    CUDA_CHECK(cudaMemcpy(out_naive.data(), dOut, nOut * sizeof(float), cudaMemcpyDeviceToHost));

    float warp_ms = gpu_median_ms(run_warp, c.warmup, c.reps);
    CUDA_CHECK(cudaMemcpy(out_warp.data(), dOut, nOut * sizeof(float), cudaMemcpyDeviceToHost));

    // Correctness vs CPU reference
    double err_naive = max_rel_err(ref, out_naive);
    double err_warp  = max_rel_err(ref, out_warp);
    bool pass = (err_naive < 1e-4) && (err_warp < 1e-4);

    printf("CPU   median: %10.3f ms\n", cpu_ms);
    printf("Naive median: %10.3f ms  (kernel only)  max_rel_err=%.2e\n", naive_ms, err_naive);
    printf("Warp  median: %10.3f ms  (kernel only)  max_rel_err=%.2e\n", warp_ms, err_warp);
    printf("Speedup warp vs naive: %.2fx | warp vs CPU: %.2fx\n",
           naive_ms / warp_ms, cpu_ms / warp_ms);
    printf("Correctness: %s\n", pass ? "PASS" : "FAIL");

    // Append to CSV
    std::string path = "results/results.csv";
    FILE* f = fopen(path.c_str(), "r");
    bool exists = (f != nullptr);
    if (f) fclose(f);
    f = fopen(path.c_str(), "a");
    if (!f) { fprintf(stderr, "Cannot open %s (does results\\ exist?)\n", path.c_str()); return 1; }
    if (!exists)
        fprintf(f, "tag,V,D,B,total_indices,avg_len,pattern,lens,mode,cpu_ms,naive_ms,warp_ms,"
                   "speedup_warp_vs_naive,speedup_warp_vs_cpu,err_naive,err_warp,pass\n");
    fprintf(f, "%s,%d,%d,%d,%d,%d,%s,%s,%s,%.4f,%.4f,%.4f,%.3f,%.3f,%.3e,%.3e,%s\n",
            c.tag.c_str(), c.V, c.D, c.B, total_idx, c.avg_len,
            c.pattern.c_str(), c.lens.c_str(), c.mode.c_str(),
            cpu_ms, naive_ms, warp_ms, naive_ms / warp_ms, cpu_ms / warp_ms,
            err_naive, err_warp, pass ? "PASS" : "FAIL");
    fclose(f);

    cudaFree(dE); cudaFree(dOut); cudaFree(dIdx); cudaFree(dOff);
    return pass ? 0 : 2;
}