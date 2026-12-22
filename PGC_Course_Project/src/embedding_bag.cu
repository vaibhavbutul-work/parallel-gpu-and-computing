// src/embedding_bag.cu
// Embedding-Bag (SUM / MEAN): CPU reference, naive CUDA, warp-per-bag CUDA.
// Input: synthetic bags, or real datasets prepared by scripts/prepare_*.py (.bag files).
// Two ways to run: one benchmark per launch (default), or --serve for the live dashboard.
// Build: nvcc -O3 -std=c++17 -arch=sm_89 src\embedding_bag.cu -o embedding_bag.exe

#define NOMINMAX
#include <windows.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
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
    std::string dataset = "synthetic";  // synthetic, or a name for the --data file
    std::string data_path;              // .bag file with real bags
    std::string csv;                    // extended CSV (default: results/results.csv, old columns)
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

// ---------------- Real datasets (.bag files) ----------------
// Layout: "EBAG0001", int64 nbags, int64 nidx, int64 off[nbags+1], uint32 hash[nidx].
// A stored hash becomes a table row with  row = hash % V, so one file works for every V.
struct BagFile {
    FILE* f = nullptr;
    int64_t nbags = 0, nidx = 0, data_pos = 0;
    std::vector<int64_t> off;
    std::vector<uint32_t> mem;     // filled by keep_in_memory(), otherwise empty

    BagFile() = default;
    BagFile(const BagFile&) = delete;
    BagFile& operator=(const BagFile&) = delete;
    ~BagFile() { if (f) fclose(f); }

    void open(const std::string& path) {
        f = fopen(path.c_str(), "rb");
        if (!f) throw std::runtime_error("cannot open " + path);
        char magic[8];
        if (fread(magic, 1, 8, f) != 8 || memcmp(magic, "EBAG0001", 8) != 0 ||
            fread(&nbags, 8, 1, f) != 1 || fread(&nidx, 8, 1, f) != 1 || nbags <= 0)
            throw std::runtime_error("not a valid .bag file: " + path);
        off.resize(nbags + 1);
        if (fread(off.data(), 8, off.size(), f) != off.size() || off[nbags] != nidx)
            throw std::runtime_error("truncated .bag file: " + path);
        data_pos = 24 + 8 * (nbags + 1);
    }

    // Live mode: keep up to 1000 groups of 1000 bags, spread over the whole file, in RAM.
    // Reading thousands of scattered bags from disk for every run is slow and lets the GPU idle.
    void keep_in_memory() {
        const int64_t groups = 1000, size = 1000;
        bool all = nbags <= groups * size;
        std::vector<int64_t> noff{0};
        for (int64_t g = 0; g < (all ? 1 : groups); ++g) {
            int64_t b0 = all ? 0 : g * (nbags / groups), b1 = all ? nbags : b0 + size;
            size_t n = (size_t)(off[b1] - off[b0]), at = mem.size();
            mem.resize(at + n);
            _fseeki64(f, data_pos + 4 * off[b0], SEEK_SET);
            if (n && fread(mem.data() + at, 4, n, f) != n) throw std::runtime_error("read error in .bag file");
            for (int64_t b = b0; b < b1; ++b) noff.push_back(noff.back() + off[b + 1] - off[b]);
        }
        off.swap(noff);
        nbags = (int64_t)off.size() - 1;
    }

    // Append B bags spread evenly over the whole file (not just its beginning).
    void sample(int B, int64_t start, int V, std::vector<int>& idx, std::vector<int>& offs) {
        int64_t step = std::max<int64_t>(1, nbags / std::max(B, 1));
        std::vector<uint32_t> buf;
        for (int64_t k = 0; k < B; ++k) {
            int64_t b = (start + k * step) % nbags;
            size_t n = (size_t)(off[b + 1] - off[b]);
            if (!mem.empty()) {
                for (size_t i = 0; i < n; ++i) idx.push_back((int)(mem[off[b] + i] % (uint32_t)V));
                offs.push_back((int)idx.size());
                continue;
            }
            buf.resize(n);
            _fseeki64(f, data_pos + 4 * off[b], SEEK_SET);
            if (n && fread(buf.data(), 4, n, f) != n) throw std::runtime_error("read error in .bag file");
            for (uint32_t h : buf) idx.push_back((int)(h % (uint32_t)V));
            offs.push_back((int)idx.size());
        }
    }
};

// Uninitialised float buffer: std::vector would zero-fill several GB first.
struct Table {
    std::unique_ptr<float[]> p;
    size_t n = 0;
};

inline uint64_t mix64(uint64_t x) {   // splitmix64
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

// Generated values in [0,1), filled by several threads so that multi-GB tables load quickly.
void fill_table(Table& t, int V, int D) {
    t.p.reset();                       // free the old table before allocating the new one
    t.n = (size_t)V * D;
    t.p.reset(new float[t.n]);
    unsigned nt = std::max(1u, std::thread::hardware_concurrency());
    std::vector<std::thread> th;
    for (unsigned k = 0; k < nt; ++k)
        th.emplace_back([&t, k, nt] {
            for (size_t i = t.n / nt * k, e = (k + 1 == nt) ? t.n : t.n / nt * (k + 1); i < e; ++i)
                t.p[i] = (float)(mix64(i) >> 40) * (1.0f / 16777216.0f);
        });
    for (auto& x : th) x.join();
}

int count_unique(std::vector<int> v) {
    std::sort(v.begin(), v.end());
    return (int)(std::unique(v.begin(), v.end()) - v.begin());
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
        if (std::isnan(e)) return INFINITY;   // std::max would silently skip NaN
        m = std::max(m, e);
    }
    return m;
}

const int THREADS = 128;   // threads per block

void launch_naive(const float* E, int D, const int* idx, const int* off, int B, int mode, float* out) {
    embag_naive<<<(B + THREADS - 1) / THREADS, THREADS>>>(E, D, idx, off, B, mode, out);
    CUDA_CHECK(cudaGetLastError());
}

void launch_warp(const float* E, int D, const int* idx, const int* off, int B, int mode, float* out) {
    embag_warp<<<(B * 32 + THREADS - 1) / THREADS, THREADS>>>(E, D, idx, off, B, mode, out);
    CUDA_CHECK(cudaGetLastError());
}

// ---------------- Live dashboard engine (--serve) ----------------
// Reads one command per line on stdin and prints one JSON object per line on stdout.
//   data <name> <path>
//   load <V> <D>
//   row <r>              (prints one embedding vector, read back from GPU memory)
//   run <sum|mean> <dataset|synthetic> <B> <start> <warmup_ms> <reps> <n> <hash1> ... <hashn>
//   measure <sum|mean> <dataset|synthetic|near|scattered> <B> <warmup_ms> <cpu_reps> <gpu_reps>
//       (one step of the comparison: calculation time and end-to-end time with copying)
// The n hashes are the user's own input and become bag 0; the other bags come from the dataset.
void emit(const std::string& s) { fputs(s.c_str(), stdout); fputc('\n', stdout); fflush(stdout); }

std::string json_floats(const float* p, int n) {
    std::ostringstream o;
    o << '[';
    for (int i = 0; i < n; ++i) o << (i ? "," : "") << p[i];
    o << ']';
    return o.str();
}

double ms_since(std::chrono::high_resolution_clock::time_point t) {
    return std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t).count();
}

double median(std::vector<double> t) {
    std::nth_element(t.begin(), t.begin() + t.size() / 2, t.end());
    return t[t.size() / 2];
}

// End-to-end GPU time as the host sees it: copy the bags in, calculate, copy the result out.
// The embedding table is already on the GPU: it is loaded once, not for every batch.
struct EndToEnd { double in, calc, out, total; };

template <class F>
EndToEnd end_to_end(F launch, const std::vector<int>& idx, const std::vector<int>& off, int* dIdx, int* dOff,
                    const float* dOut, std::vector<float>& out, int reps) {
    std::vector<double> a, b, c, t;
    for (int i = -3; i < reps; ++i) {      // 3 warm-ups
        auto t0 = std::chrono::high_resolution_clock::now();
        CUDA_CHECK(cudaMemcpy(dIdx, idx.data(), idx.size() * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dOff, off.data(), off.size() * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaDeviceSynchronize());
        double x = ms_since(t0);
        launch();
        CUDA_CHECK(cudaDeviceSynchronize());
        double y = ms_since(t0);
        CUDA_CHECK(cudaMemcpy(out.data(), dOut, out.size() * sizeof(float), cudaMemcpyDeviceToHost));
        double z = ms_since(t0);
        if (i >= 0) { a.push_back(x); b.push_back(y - x); c.push_back(z - y); t.push_back(z); }
    }
    return {median(a), median(b), median(c), median(t)};
}

int serve() {
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::vector<std::pair<std::string, std::unique_ptr<BagFile>>> files;
    Table E;
    float* dE = nullptr;
    int V = 0, D = 0;
    emit(std::string("{\"ev\":\"ready\",\"gpu\":\"") + prop.name + "\"}");

    // Append `count` bags. "near": the rows of a bag lie within 256 rows of each other.
    // "scattered" and "synthetic": anywhere in the table. All three use 32 rows per bag.
    auto add_bags = [&](const std::string& ds, int count, int64_t start, std::vector<int>& idx, std::vector<int>& off) {
        if (ds == "synthetic" || ds == "near" || ds == "scattered") {
            for (int b = 0; b < count; ++b) {
                uint64_t key = (uint64_t)(start + b) * 32, centre = mix64(~key) % (uint64_t)V;
                for (int i = 0; i < 32; ++i)
                    idx.push_back((int)(ds == "near" ? (centre + mix64(key + i) % 256) % V : mix64(key + i) % V));
                off.push_back((int)idx.size());
            }
            return;
        }
        BagFile* bf = nullptr;
        for (auto& x : files) if (x.first == ds) bf = x.second.get();
        if (!bf) throw std::runtime_error("dataset not prepared: " + ds);
        if (count > 0) bf->sample(count, start, V, idx, off);
    };

    std::string line;
    while (std::getline(std::cin, line)) {
        std::istringstream in(line);
        std::string cmd;
        in >> cmd;
        std::ostringstream o;
        try {
            if (cmd == "data") {
                std::string name, path;
                in >> name;
                std::getline(in >> std::ws, path);
                auto bf = std::make_unique<BagFile>();
                bf->open(path);
                o << "{\"ev\":\"data\",\"name\":\"" << name << "\",\"bags\":" << bf->nbags
                  << ",\"indices\":" << bf->nidx << "}";
                bf->keep_in_memory();
                files.emplace_back(name, std::move(bf));
                emit(o.str());
            } else if (cmd == "load") {
                int nv = 0, nd = 0;
                if (!(in >> nv >> nd) || nv < 1 || nd < 1) throw std::runtime_error("bad table size");
                if (dE) { cudaFree(dE); dE = nullptr; }
                V = D = 0;
                size_t bytes = (size_t)nv * nd * sizeof(float), freeb = 0, totalb = 0;
                CUDA_CHECK(cudaMemGetInfo(&freeb, &totalb));
                if (bytes + (96u << 20) > freeb)  // room for bags and outputs
                    throw std::runtime_error("table does not fit: needs " + std::to_string(bytes >> 20) +
                                             " MiB, GPU has " + std::to_string(freeb >> 20) + " MiB free");
                auto t0 = std::chrono::high_resolution_clock::now();
                fill_table(E, nv, nd);
                if (cudaMalloc(&dE, bytes) != cudaSuccess) { dE = nullptr; throw std::runtime_error("GPU allocation failed"); }
                CUDA_CHECK(cudaMemcpy(dE, E.p.get(), bytes, cudaMemcpyHostToDevice));
                V = nv; D = nd;
                double s = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t0).count();
                o << "{\"ev\":\"loaded\",\"V\":" << V << ",\"D\":" << D << ",\"gb\":" << bytes / 1e9
                  << ",\"sec\":" << s << "}";
                emit(o.str());
            } else if (cmd == "run") {
                std::string mname, ds;
                int B = 0, warm = 0, reps = 0, n = 0;
                int64_t start = 0;
                if (!(in >> mname >> ds >> B >> start >> warm >> reps >> n) || B < 1 || B > 1000000 ||
                    start < 0 || warm < 0 || reps < 1 || n < 0) throw std::runtime_error("bad run command");
                if (!dE) throw std::runtime_error("no table loaded");
                int mode = (mname == "mean") ? 1 : 0;

                std::vector<int> idx, off{0};
                int rest = B;
                if (n > 0) {
                    for (int i = 0; i < n; ++i) {
                        uint32_t h;
                        if (!(in >> h)) throw std::runtime_error("missing input hashes");
                        idx.push_back((int)(h % (uint32_t)V));
                    }
                    off.push_back(n);
                    --rest;
                }
                add_bags(ds, rest, start, idx, off);

                int total = (int)idx.size(), lo = total, hi = 0;
                for (int b = 0; b < B; ++b) {
                    lo = std::min(lo, off[b + 1] - off[b]);
                    hi = std::max(hi, off[b + 1] - off[b]);
                }
                o << "{\"ev\":\"bags\",\"B\":" << B << ",\"indices\":" << total
                  << ",\"unique\":" << count_unique(idx) << ",\"min_len\":" << lo << ",\"max_len\":" << hi
                  << ",\"rows\":[";
                for (int b = 0; b < std::min(B, 8); ++b) {   // real row numbers for the visuals
                    o << (b ? ",[" : "[");
                    int m = std::min(off[b + 1] - off[b], b == 0 ? 64 : 16);
                    for (int i = 0; i < m; ++i) o << (i ? "," : "") << idx[off[b] + i];
                    o << "]";
                }
                o << "]}";
                emit(o.str());

                size_t nOut = (size_t)B * D;
                std::vector<float> ref(nOut), gn(nOut), gw(nOut);
                double cpu = cpu_median_ms([&] {
                    cpu_embedding_bag(E.p.get(), D, idx.data(), off.data(), B, mode, ref.data());
                }, 3);
                emit("{\"ev\":\"stage\",\"name\":\"cpu\",\"ms\":" + std::to_string(cpu) + "}");

                float* dOut; int *dIdx, *dOff;
                CUDA_CHECK(cudaMalloc(&dOut, nOut * sizeof(float)));
                CUDA_CHECK(cudaMalloc(&dIdx, std::max(total, 1) * sizeof(int)));
                CUDA_CHECK(cudaMalloc(&dOff, off.size() * sizeof(int)));
                CUDA_CHECK(cudaMemcpy(dIdx, idx.data(), total * sizeof(int), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(dOff, off.data(), off.size() * sizeof(int), cudaMemcpyHostToDevice));

                // Laptop GPUs drop to a power-saving clock between short live runs, which makes the
                // next timing several times slower. Keep the GPU busy first so its clock is up.
                auto w0 = std::chrono::high_resolution_clock::now();
                while (std::chrono::duration<double, std::milli>(
                           std::chrono::high_resolution_clock::now() - w0).count() < warm) {
                    launch_naive(dE, D, dIdx, dOff, B, mode, dOut);
                    CUDA_CHECK(cudaDeviceSynchronize());
                }
                float nv = gpu_median_ms([&] { launch_naive(dE, D, dIdx, dOff, B, mode, dOut); }, 3, reps);
                CUDA_CHECK(cudaMemcpy(gn.data(), dOut, nOut * sizeof(float), cudaMemcpyDeviceToHost));
                emit("{\"ev\":\"stage\",\"name\":\"naive\",\"ms\":" + std::to_string(nv) + "}");

                CUDA_CHECK(cudaMemset(dOut, 0xFF, nOut * sizeof(float)));  // naive's answer must not leak into the check
                float wp = gpu_median_ms([&] { launch_warp(dE, D, dIdx, dOff, B, mode, dOut); }, 3, reps);
                CUDA_CHECK(cudaMemcpy(gw.data(), dOut, nOut * sizeof(float), cudaMemcpyDeviceToHost));
                emit("{\"ev\":\"stage\",\"name\":\"warp\",\"ms\":" + std::to_string(wp) + "}");
                cudaFree(dOut); cudaFree(dIdx); cudaFree(dOff);

                double en = max_rel_err(ref, gn), ew = max_rel_err(ref, gw);
                std::ostringstream r;
                r << "{\"ev\":\"result\",\"cpu_ms\":" << cpu << ",\"naive_ms\":" << nv << ",\"warp_ms\":" << wp
                  << ",\"err_naive\":" << en << ",\"err_warp\":" << ew
                  << ",\"pass\":" << ((en < 1e-4 && ew < 1e-4) ? "true" : "false")
                  << ",\"output\":" << json_floats(gw.data(), std::min(D, 128)) << "}";
                emit(r.str());
            } else if (cmd == "measure") {
                std::string mname, ds;
                int B = 0, warm = 0, cr = 0, gr = 0;
                if (!(in >> mname >> ds >> B >> warm >> cr >> gr) || B < 1 || B > 1000000 || warm < 0 || cr < 1 || gr < 1)
                    throw std::runtime_error("bad measure command");
                if (!dE) throw std::runtime_error("no table loaded");
                int mode = (mname == "mean") ? 1 : 0;
                std::vector<int> idx, off{0};
                add_bags(ds, B, 0, idx, off);
                size_t nOut = (size_t)B * D;
                std::vector<float> ref(nOut), gn(nOut), gw(nOut);

                // CPU: a tiny job is repeated inside each sample so that the clock can resolve it.
                auto cpu_once = [&] { cpu_embedding_bag(E.p.get(), D, idx.data(), off.data(), B, mode, ref.data()); };
                cpu_once();
                auto c0 = std::chrono::high_resolution_clock::now();
                cpu_once();
                int inner = (int)std::min(1000.0, std::max(1.0, 0.5 / std::max(ms_since(c0), 1e-4)));
                double cpu = cpu_median_ms([&] { for (int i = 0; i < inner; ++i) cpu_once(); }, cr) / inner;

                float* dOut; int *dIdx, *dOff;
                CUDA_CHECK(cudaMalloc(&dOut, nOut * sizeof(float)));
                CUDA_CHECK(cudaMalloc(&dIdx, std::max<size_t>(idx.size(), 1) * sizeof(int)));
                CUDA_CHECK(cudaMalloc(&dOff, off.size() * sizeof(int)));
                CUDA_CHECK(cudaMemcpy(dIdx, idx.data(), idx.size() * sizeof(int), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(dOff, off.data(), off.size() * sizeof(int), cudaMemcpyHostToDevice));
                auto naive = [&] { launch_naive(dE, D, dIdx, dOff, B, mode, dOut); };
                auto warp  = [&] { launch_warp(dE, D, dIdx, dOff, B, mode, dOut); };
                auto w0 = std::chrono::high_resolution_clock::now();   // raise the GPU clock first
                while (ms_since(w0) < warm) { naive(); CUDA_CHECK(cudaDeviceSynchronize()); }

                float nv = gpu_median_ms(naive, 3, gr);
                EndToEnd en = end_to_end(naive, idx, off, dIdx, dOff, dOut, gn, gr);
                CUDA_CHECK(cudaMemset(dOut, 0xFF, nOut * sizeof(float)));
                float wp = gpu_median_ms(warp, 3, gr);
                EndToEnd ew = end_to_end(warp, idx, off, dIdx, dOff, dOut, gw, gr);
                cudaFree(dOut); cudaFree(dIdx); cudaFree(dOff);

                double rn = max_rel_err(ref, gn), rw = max_rel_err(ref, gw);
                auto part = [](const char* n, const EndToEnd& e) {
                    std::ostringstream q;
                    q << ",\"" << n << "_in\":" << e.in << ",\"" << n << "_calc\":" << e.calc << ",\"" << n
                      << "_out\":" << e.out << ",\"" << n << "_e2e\":" << e.total;
                    return q.str();
                };
                o << "{\"ev\":\"measure\",\"source\":\"" << ds << "\",\"B\":" << B << ",\"indices\":" << idx.size()
                  << ",\"cpu_ms\":" << cpu << ",\"naive_ms\":" << nv << ",\"warp_ms\":" << wp
                  << part("naive", en) << part("warp", ew) << ",\"err_naive\":" << rn << ",\"err_warp\":" << rw
                  << ",\"pass\":" << ((rn < 1e-4 && rw < 1e-4) ? "true" : "false") << "}";
                emit(o.str());
            } else if (cmd == "row") {
                int64_t row = -1;
                if (!dE || !(in >> row) || row < 0 || row >= V) throw std::runtime_error("bad row");
                std::vector<float> v(D);
                CUDA_CHECK(cudaMemcpy(v.data(), dE + (size_t)row * D, D * sizeof(float), cudaMemcpyDeviceToHost));
                o << "{\"ev\":\"row\",\"row\":" << row << ",\"values\":" << json_floats(v.data(), D) << "}";
                emit(o.str());
            } else if (cmd == "quit") {
                break;
            }
        } catch (const std::bad_alloc&) {
            emit("{\"ev\":\"error\",\"msg\":\"not enough free RAM for this table; close other apps\"}");
        } catch (const std::exception& e) {
            emit(std::string("{\"ev\":\"error\",\"msg\":\"") + e.what() + "\"}");
        }
    }
    if (dE) cudaFree(dE);
    return 0;
}

// Hybrid CPUs have fast and slow cores. On a slow core the CPU version takes over twice as long,
// so keep this thread on the fast ones. On a CPU with equal cores this changes nothing.
void use_fast_cores() {
    ULONG bytes = 0;
    GetSystemCpuSetInformation(nullptr, 0, &bytes, GetCurrentProcess(), 0);
    std::vector<char> buf(bytes);
    auto* first = reinterpret_cast<SYSTEM_CPU_SET_INFORMATION*>(buf.data());
    if (!bytes || !GetSystemCpuSetInformation(first, bytes, &bytes, GetCurrentProcess(), 0)) return;
    int best = -1;
    DWORD_PTR mask = 0;
    for (ULONG at = 0; at < bytes;) {
        auto* c = reinterpret_cast<SYSTEM_CPU_SET_INFORMATION*>(buf.data() + at);
        if (c->Type == CpuSetInformation && c->CpuSet.Group == 0) {
            if (c->CpuSet.EfficiencyClass > best) { best = c->CpuSet.EfficiencyClass; mask = 0; }
            if (c->CpuSet.EfficiencyClass == best) mask |= (DWORD_PTR)1 << c->CpuSet.LogicalProcessorIndex;
        }
        at += c->Size;
    }
    if (mask) SetThreadAffinityMask(GetCurrentThread(), mask);
}

// ---------------- Main ----------------
int main(int argc, char** argv) {
    use_fast_cores();
    if (argc == 2 && std::string(argv[1]) == "--serve") return serve();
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
        else if (a == "--dataset") c.dataset = next();
        else if (a == "--data")    c.data_path = next();
        else if (a == "--csv")     c.csv = next();
        else { fprintf(stderr, "unknown argument: %s\n", a.c_str()); return 1; }
    }
    int mode = (c.mode == "mean") ? 1 : 0;

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("GPU: %s | VRAM: %.0f MB\n", prop.name, prop.totalGlobalMem / 1048576.0);

    if (c.dataset != "synthetic" && c.data_path.empty()) {
        fprintf(stderr, "--dataset %s needs --data <file.bag>\n", c.dataset.c_str());
        return 1;
    }
    Data d;
    Table big;                 // table used with real datasets
    if (c.data_path.empty()) {
        d = make_data(c);
    } else {
        try {
            BagFile bf;
            bf.open(c.data_path);
            d.off.push_back(0);
            bf.sample(c.B, 0, c.V, d.idx, d.off);
        } catch (const std::exception& e) { fprintf(stderr, "%s\n", e.what()); return 1; }
        c.pattern = "real";
        c.lens = "real";
        fill_table(big, c.V, c.D);
    }
    const float* hE = big.p ? big.p.get() : d.E.data();
    const size_t nE = (size_t)c.V * c.D;
    int total_idx = d.off[c.B];
    int unique_rows = count_unique(d.idx);
    size_t nOut = (size_t)c.B * c.D;
    std::vector<float> ref(nOut), out_naive(nOut), out_warp(nOut);

    printf("Dataset: %s | table %.2f GB | %d distinct rows used\n",
           c.dataset.c_str(), nE * sizeof(float) / 1e9, unique_rows);
    printf("Config: tag=%s V=%d D=%d B=%d indices=%d pattern=%s lens=%s mode=%s\n",
           c.tag.c_str(), c.V, c.D, c.B, total_idx, c.pattern.c_str(), c.lens.c_str(), c.mode.c_str());

    // Device buffers
    float *dE, *dOut;
    int *dIdx, *dOff;
    CUDA_CHECK(cudaMalloc(&dE, nE * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dOut, nOut * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dIdx, std::max(total_idx, 1) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&dOff, (c.B + 1) * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(dE, hE, nE * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dIdx, d.idx.data(), total_idx * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dOff, d.off.data(), (c.B + 1) * sizeof(int), cudaMemcpyHostToDevice));

    // CPU reference (timed). Large-table runs (--csv) are timed after the upload, with warm-ups
    // and 15 repetitions: right after creating a multi-GB table the first CPU runs are unsteady.
    const bool large = !c.csv.empty();
    auto run_cpu = [&] {
        cpu_embedding_bag(hE, c.D, d.idx.data(), d.off.data(), c.B, mode, ref.data());
    };
    if (large) for (int i = 0; i < 5; ++i) run_cpu();
    double cpu_ms = cpu_median_ms(run_cpu, large ? 15 : std::min(c.reps, 3));

    auto run_naive = [&] { launch_naive(dE, c.D, dIdx, dOff, c.B, mode, dOut); };
    auto run_warp  = [&] { launch_warp(dE, c.D, dIdx, dOff, c.B, mode, dOut); };

    // Kernel-only GPU timing (excludes host<->device copies)
    float naive_ms = gpu_median_ms(run_naive, c.warmup, c.reps);
    CUDA_CHECK(cudaMemcpy(out_naive.data(), dOut, nOut * sizeof(float), cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaMemset(dOut, 0xFF, nOut * sizeof(float)));  // naive's answer must not leak into the check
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
    // --csv adds the dataset columns; without it the original file and columns are used.
    bool ext = !c.csv.empty();
    std::string path = ext ? c.csv : "results/results.csv";
    FILE* f = fopen(path.c_str(), "r");
    bool exists = (f != nullptr);
    if (f) fclose(f);
    f = fopen(path.c_str(), "a");
    if (!f) { fprintf(stderr, "Cannot open %s (does results\\ exist?)\n", path.c_str()); return 1; }
    if (!exists)
        fprintf(f, "tag,V,D,B,total_indices,avg_len,pattern,lens,mode,cpu_ms,naive_ms,warp_ms,"
                   "speedup_warp_vs_naive,speedup_warp_vs_cpu,err_naive,err_warp,pass%s\n",
                ext ? ",dataset,table_gb,unique_rows" : "");
    fprintf(f, "%s,%d,%d,%d,%d,%d,%s,%s,%s,%.4f,%.4f,%.4f,%.3f,%.3f,%.3e,%.3e,%s",
            c.tag.c_str(), c.V, c.D, c.B, total_idx, c.avg_len,
            c.pattern.c_str(), c.lens.c_str(), c.mode.c_str(),
            cpu_ms, naive_ms, warp_ms, naive_ms / warp_ms, cpu_ms / warp_ms,
            err_naive, err_warp, pass ? "PASS" : "FAIL");
    if (ext) fprintf(f, ",%s,%.2f,%d", c.dataset.c_str(), nE * sizeof(float) / 1e9, unique_rows);
    fprintf(f, "\n");
    fclose(f);

    cudaFree(dE); cudaFree(dOut); cudaFree(dIdx); cudaFree(dOff);
    return pass ? 0 : 2;
}