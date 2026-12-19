// Local stand-in for the LeetGPU "Softmax Attention" judge (challenges/medium/6_softmax_attention).
//
// Mirrors challenge.py:
//   signature   extern "C" void solve(const float* Q, const float* K, const float* V, float* output, int M, int N, int d)
//   reference   attn = torch.softmax(torch.matmul(Q, K.t()) / d**0.5, dim=1); output = torch.matmul(attn, V)
//               Q is M x d, K and V are N x d, output is M x d, all row-major.
//   tolerance   atol = rtol = 1e-4 (torch.allclose): every element |got - ref| <= 1e-4 + 1e-4 * |ref|.
//               Here the reference is computed in double on the CPU and rounded to float once.
//   output      LeetGPU allocates it with torch.empty. Here it is filled with NaN before every call, so an element
//               that is never written fails.
//   tests       the example, the 4 functional tests (same sizes and fixed values as challenge.py; the random one is
//               U(-0.1, 0.1) from std::mt19937_64, not torch, so the numbers differ) and the performance test
//               (M = 512, N = 256, d = 128, U(-0.1, 0.1)). "extra" adds larger and odd shapes within the constraints
//               (M, N <= 100,000, d <= 128); LeetGPU does not run those.
//
// Out-of-bounds guards (turned off by ./debug.sh so compute-sanitizer sees the real bounds):
//   - Q, K and V each have 1 MB of +inf before and after them. A read past either end that reaches the result turns a
//     score or an output into inf or NaN. Reads into a neighbouring row stay inside the buffer and are not caught here.
//   - output has 255 sentinel words before and after it, checked after every call.
//
// Usage: harness example | functional | perf | submit | extra | position

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cupti.h>
#include <cxxabi.h>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>

extern "C" void solve(const float* Q, const float* K, const float* V, float* output, int M, int N, int d);

namespace {

constexpr double kAtol = 1e-4;
constexpr double kRtol = 1e-4;
constexpr int kPerfM = 512, kPerfN = 256, kPerfD = 128;
constexpr int kWarmup = 5;                    // at least this many warmup calls ...
constexpr int kWarmupMs = 300;                // ... and at least this long, so the GPU clocks ramp up from idle
constexpr int kRuns = 20;
constexpr size_t kInputGuard = (1 << 20) / sizeof(float);  // +inf floats before and after each input
constexpr size_t kOutputGuard = 255;                       // sentinel words before and after the output
constexpr uint32_t kSentinel = 0x7fc0dead;                 // a quiet NaN with a recognizable payload

bool g_guards = true;

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error in %s: %s\n", what, cudaGetErrorString(e));
        std::exit(2);
    }
}

struct Test {
    std::string name;
    int M = 0, N = 0, d = 0;
    std::vector<float> Q, K, V;  // M x d, N x d, N x d, row-major
};

Test make(const char* name, int M, int N, int d, std::vector<float> Q, std::vector<float> K, std::vector<float> V) {
    char full[128];
    std::snprintf(full, sizeof full, "%s (M=%d, N=%d, d=%d)", name, M, N, d);
    return {full, M, N, d, std::move(Q), std::move(K), std::move(V)};
}

std::vector<float> uniform(size_t n, float lo, float hi, uint64_t seed) {
    std::mt19937_64 gen(seed);
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<float> v(n);
    for (auto& x : v) x = dist(gen);
    return v;
}

// Q, K, V in U(lo, hi) with seeds derived from one seed.
Test random_test(const char* name, int M, int N, int d, float lo, float hi, uint64_t seed) {
    return make(name, M, N, d, uniform(size_t(M) * d, lo, hi, seed), uniform(size_t(N) * d, lo, hi, seed + 1),
                uniform(size_t(N) * d, lo, hi, seed + 2));
}

Test example_test() {
    return make("example", 2, 3, 4, {1, 0, 0, 0, 0, 1, 0, 0}, {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0},
                {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12});
}

// Same dispatch as perf, but every output has its own integer address tag.
// Each group of 16 columns encodes one bit of the row. The reciprocal ramps
// cancel in QK^T, so matching that bit multiplies its softmax odds by 3 or 7.
Test position_test() {
    static_assert(kPerfM == 512 && kPerfN == 256 && kPerfD == 128, "position encoding assumes 8 bits");
    Test t = make("position", kPerfM, kPerfN, kPerfD, std::vector<float>(kPerfM * kPerfD),
                  std::vector<float>(kPerfN * kPerfD), std::vector<float>(kPerfN * kPerfD));
    for (int i = 0; i < t.M; ++i) {
        const double gain = std::sqrt(double(t.d)) * std::log(i < 256 ? 3.0 : 7.0) / 32;
        for (int c = 0; c < t.d; ++c) {
            const int sign = ((i >> (c / 16)) & 1) ? 1 : -1;
            const int ramp = 1 + c % 16;
            t.Q[i * t.d + c] = float(sign * gain / ramp);
            if (i < t.N) {
                t.K[i * t.d + c] = float(sign * ramp);
                t.V[i * t.d + c] = float(1024 * i + c);
            }
        }
    }
    return t;
}

// For r = i % 256, each bit of the sampled key differs from r independently
// with probability p = 1/4 or 1/8. E[key] = 255*p + (1-2*p)*r.
int position_tag(int i, int c) {
    return (i < 256 ? 65280 + 512 * i : 32640 + 768 * (i - 256)) + c;
}

std::vector<Test> functional_tests() {
    std::vector<Test> t;
    t.push_back(make("basic_example", 2, 3, 4, {1, 0, 0, 0, 0, 1, 0, 0}, {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0},
                     {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}));
    t.push_back(make("zero_matrices", 3, 3, 5, std::vector<float>(15, 0.f), std::vector<float>(15, 0.f),
                     std::vector<float>(15, 0.f)));
    // Scores up to about 154: exp() overflows in float unless the row max is subtracted first.
    t.push_back(make("mixed_values", 4, 4, 3, {-1, 2, -3, 4, -5, 6, -7, 8, -9, 10, -11, 12},
                     {2, -1, 3, -4, 5, -6, 7, -8, 9, -10, 11, -12}, {1, 0.5f, -0.5f, -1, 2, 3, 4, -2, 1, 0, 1, -1}));
    t.push_back(random_test("large_matrices", 64, 128, 32, -0.1f, 0.1f, 42));
    return t;
}

std::vector<Test> extra_tests() {
    std::vector<Test> t;
    t.push_back(random_test("d1", 7, 5, 1, -1.f, 1.f, 1001));
    t.push_back(random_test("N1", 100, 1, 128, -1.f, 1.f, 1002));
    t.push_back(random_test("odd_shapes", 513, 257, 127, -0.1f, 0.1f, 1003));
    t.push_back(random_test("d96", 1000, 3000, 96, -0.1f, 0.1f, 1004));
    t.push_back(random_test("long_kv", 64, 100000, 128, -0.1f, 0.1f, 1005));
    t.push_back(random_test("many_queries", 100000, 32, 64, -0.1f, 0.1f, 1006));
    {
        // Q and K in U(2, 4): scores around 100, so exp() overflows in float without subtracting the row max.
        Test x = random_test("large_logits", 256, 256, 128, 2.f, 4.f, 1007);
        x.V = uniform(x.V.size(), -1.f, 1.f, 1010);
        t.push_back(std::move(x));
    }
    t.push_back(random_test("perf_shape_seed2", kPerfM, kPerfN, kPerfD, -0.1f, 0.1f, 1008));
    return t;
}

// softmax(Q K^T / sqrt(d)) V in double, rows split across CPU threads.
std::vector<float> reference(const Test& t) {
    std::vector<float> out(size_t(t.M) * t.d);
    const double scale = std::sqrt(double(t.d));
    auto rows = [&](int begin, int end) {
        std::vector<double> s(t.N), acc(t.d);
        for (int i = begin; i < end; ++i) {
            const float* q = t.Q.data() + size_t(i) * t.d;
            double mx = -INFINITY;
            for (int j = 0; j < t.N; ++j) {
                const float* k = t.K.data() + size_t(j) * t.d;
                double dot = 0;
                for (int c = 0; c < t.d; ++c) dot += double(q[c]) * k[c];
                s[j] = dot / scale;
                mx = std::max(mx, s[j]);
            }
            double sum = 0;
            std::fill(acc.begin(), acc.end(), 0.0);
            for (int j = 0; j < t.N; ++j) {
                const double p = std::exp(s[j] - mx);
                sum += p;
                const float* v = t.V.data() + size_t(j) * t.d;
                for (int c = 0; c < t.d; ++c) acc[c] += p * v[c];
            }
            for (int c = 0; c < t.d; ++c) out[size_t(i) * t.d + c] = static_cast<float>(acc[c] / sum);
        }
    };
    const double work = double(t.M) * t.N * t.d;
    const int threads = work < 1e6 ? 1 : static_cast<int>(std::max(1u, std::min(std::thread::hardware_concurrency(), 64u)));
    std::vector<std::thread> pool;
    const int per = (t.M + threads - 1) / threads;
    for (int b = 0; b < t.M; b += per) pool.emplace_back(rows, b, std::min(t.M, b + per));
    for (auto& th : pool) th.join();
    return out;
}

struct Check {
    size_t mismatches = 0;
    size_t worst = 0;  // position (i * d + c) of the element closest to (or furthest past) its tolerance
    double worst_diff = 0, worst_allowed = 0, worst_ratio = -1;
    long first_bad = -1;
    size_t nan_count = 0;
};

Check compare(const std::vector<float>& got, const std::vector<float>& ref) {
    Check c;
    for (size_t p = 0; p < ref.size(); ++p) {
        const double allowed = kAtol + kRtol * std::fabs(double(ref[p]));
        const double diff = std::isfinite(got[p]) ? std::fabs(double(got[p]) - ref[p]) : INFINITY;
        if (std::isnan(got[p])) ++c.nan_count;
        if (!(diff <= allowed)) {
            ++c.mismatches;
            if (c.first_bad < 0) c.first_bad = static_cast<long>(p);
        }
        if (diff / allowed > c.worst_ratio) {
            c.worst_ratio = diff / allowed;
            c.worst = p, c.worst_diff = diff, c.worst_allowed = allowed;
        }
    }
    return c;
}

// A device output with sentinel words before and after it. The front guard is rounded up to 256 words, so the
// output itself stays 1 KB aligned.
struct GuardedOutput {
    float* alloc = nullptr;
    float* p = nullptr;
    size_t n = 0, front = 0, back = 0;
    void init(size_t count, const char* what) {
        n = count;
        front = g_guards ? 256 : 0;
        back = g_guards ? kOutputGuard : 0;
        check(cudaMalloc(&alloc, (front + n + back) * sizeof(float)), what);
        p = alloc + front;
        if (g_guards) {
            std::vector<uint32_t> s(std::max(front, back), kSentinel);
            check(cudaMemcpy(alloc, s.data(), front * sizeof(float), cudaMemcpyHostToDevice), what);
            check(cudaMemcpy(p + n, s.data(), back * sizeof(float), cudaMemcpyHostToDevice), what);
        }
    }
    ~GuardedOutput() { cudaFree(alloc); }
    void poison() { check(cudaMemsetAsync(p, 0xff, n * sizeof(float)), "poison output"); }  // NaN
    std::vector<float> read() {
        std::vector<float> v(n);
        check(cudaMemcpy(v.data(), p, n * sizeof(float), cudaMemcpyDeviceToHost), "read output");
        return v;
    }
    int guard_overwritten() {
        if (!g_guards) return 0;
        std::vector<uint32_t> s(front + back);
        check(cudaMemcpy(s.data(), alloc, front * sizeof(float), cudaMemcpyDeviceToHost), "output guard");
        check(cudaMemcpy(s.data() + front, p + n, back * sizeof(float), cudaMemcpyDeviceToHost), "output guard");
        return static_cast<int>(std::count_if(s.begin(), s.end(), [](uint32_t x) { return x != kSentinel; }));
    }
};

// A device input with +inf guards before and after it (1 MB each; the offset keeps it 256-byte aligned).
struct GuardedInput {
    float* alloc = nullptr;
    float* p = nullptr;
    void init(const std::vector<float>& host, const char* what) {
        const size_t n = host.size(), guard = g_guards ? kInputGuard : 0;
        check(cudaMalloc(&alloc, (n + 2 * guard) * sizeof(float)), what);
        p = alloc + guard;
        check(cudaMemcpy(p, host.data(), n * sizeof(float), cudaMemcpyHostToDevice), what);
        if (guard) {
            std::vector<float> g(guard, INFINITY);
            check(cudaMemcpy(alloc, g.data(), guard * sizeof(float), cudaMemcpyHostToDevice), what);
            check(cudaMemcpy(p + n, g.data(), guard * sizeof(float), cudaMemcpyHostToDevice), what);
        }
    }
    ~GuardedInput() { cudaFree(alloc); }
};

struct DeviceBuffers {
    GuardedInput Q, K, V;
    GuardedOutput out;
    int M, N, d;
    explicit DeviceBuffers(const Test& t) : M(t.M), N(t.N), d(t.d) {
        Q.init(t.Q, "cudaMalloc(Q)");
        K.init(t.K, "cudaMalloc(K)");
        V.init(t.V, "cudaMalloc(V)");
        out.init(size_t(M) * d, "cudaMalloc(output)");
    }
    void poison_output() { out.poison(); }
};

// Calls solve() and surfaces launch and execution errors, which LeetGPU also reports.
bool call_solve(DeviceBuffers& b) {
    solve(b.Q.p, b.K.p, b.V.p, b.out.p, b.M, b.N, b.d);
    cudaError_t launch = cudaGetLastError();
    cudaError_t exec = cudaDeviceSynchronize();
    if (launch != cudaSuccess || exec != cudaSuccess) {
        cudaError_t e = launch != cudaSuccess ? launch : exec;
        std::printf("  CUDA error: %s\n", cudaGetErrorString(e));
        // Errors such as illegal memory access poison the whole CUDA context: every later
        // CUDA call in this process fails, so the remaining tests cannot run.
        if (cudaPeekAtLastError() != cudaSuccess || e == cudaErrorIllegalAddress || e == cudaErrorLaunchFailure) {
            std::printf("  The CUDA context is now unusable; remaining tests skipped.\n"
                        "  Tip: find the faulting line with ./debug.sh <solution.cu> <test mode>\n");
            std::exit(1);
        }
        return false;
    }
    if (const int over = b.out.guard_overwritten()) {
        std::printf("  solve() wrote outside output: %d sentinel words around it changed.\n"
                    "  Tip: ./debug.sh <solution.cu> <test mode> shows the faulting line.\n",
                    over);
        return false;
    }
    return true;
}

void print_rows(const char* label, const float* v, int rows, int cols) {
    std::printf("  %s: [", label);
    for (int r = 0; r < rows; ++r) {
        std::printf(r ? ", [" : "[");
        for (int c = 0; c < cols; ++c) std::printf(c ? ", %.4f" : "%.4f", v[size_t(r) * cols + c]);
        std::printf("]");
    }
    std::printf("]\n");
}

// Prints one PASS/FAIL line (plus details on failure). Returns whether the output matches.
bool report(const Test& t, const std::vector<float>& got, const std::vector<float>& ref) {
    const Check c = compare(got, ref);
    const bool ok = c.mismatches == 0;
    const size_t w = c.worst;
    std::printf("%s  %-40s worst output[%zu][%zu]: got=%.7g expected=%.7g |diff|=%.3g allowed=%.3g", ok ? "PASS" : "FAIL",
                t.name.c_str(), w / t.d, w % t.d, got[w], ref[w], c.worst_diff, c.worst_allowed);
    if (c.mismatches) std::printf("  mismatches=%zu/%zu", c.mismatches, ref.size());
    std::printf("\n");
    if (c.mismatches) {
        const size_t p = static_cast<size_t>(c.first_bad);
        std::printf("      first mismatch at output[%zu][%zu]: got %.7g, expected %.7g\n", p / t.d, p % t.d, got[p], ref[p]);
    }
    static bool hint_shown = false;
    if (!ok && !hint_shown && c.nan_count) {
        hint_shown = true;
        std::printf("  %zu NaN outputs: never written (output is set to NaN before each call), exp() overflowing\n"
                    "  (subtract the row max first)%s.\n",
                    c.nan_count,
                    g_guards ? ", or a value read from outside Q, K or V (+inf guard; retry ./debug.sh "
                               "<solution.cu> <same mode> memcheck)"
                             : "");
    }
    return ok;
}

bool run_test(const Test& t, bool verbose) {
    DeviceBuffers b(t);
    b.poison_output();
    if (!call_solve(b)) {
        std::printf("FAIL  %s\n", t.name.c_str());
        return false;
    }
    const std::vector<float> got = b.out.read();
    const std::vector<float> ref = reference(t);
    const bool ok = report(t, got, ref);
    if (verbose && got.size() <= 64) {
        print_rows("output  ", got.data(), t.M, t.d);
        print_rows("expected", ref.data(), t.M, t.d);
    }
    return ok;
}

// Just one solve() call, also suitable for device printf and compute-sanitizer.
bool run_position() {
    const Test t = position_test();
    const auto ref = reference(t);
    for (int i = 0; i < t.M; ++i)
        for (int c = 0; c < t.d; ++c)
            if (!(std::fabs(ref[i * t.d + c] - position_tag(i, c)) < 0.5f)) {
                std::fprintf(stderr, "Position encoding disagrees with CPU reference at [%d,%d]\n", i, c);
                return false;
            }
    std::printf("Position: peak key = row %% 256, V[key,c] = 1024*key+c. One solve, no timing.\n");
    DeviceBuffers b(t);
    b.poison_output();
    if (!call_solve(b)) return false;
    const auto got = b.out.read();
    const bool ok = report(t, got, ref);
    // Relative tolerances alone can hide a one-column shift for these large values.
    int bad[8] = {}, nan[8] = {}, total = 0;
    for (int i = 0; i < t.M; ++i) {
        for (int c = 0; c < t.d; ++c) {
            const float x = got[i * t.d + c];
            if (std::isnan(x)) ++nan[c / 16];
            if (!(std::fabs(x - position_tag(i, c)) < 0.5f)) {
                if (total++ == 0)
                    std::printf("First wrong tag: out[%d,%d] got=%.9g expected=%d\n", i, c, x, position_tag(i, c));
                ++bad[c / 16];
            }
        }
    }
    std::printf("%s  position tags: %d/%d wrong (absolute error must be < 0.5)\n",
                total ? "FAIL" : "PASS", total, t.M * t.d);
    for (int k = 0; k < 8; ++k)
        std::printf("  cols %3d..%3d: wrong %4d/%d  NaN %4d\n", 16*k, 16*k+15, bad[k], 16*t.M, nan[k]);
    std::printf("Samples: got/expected (zero-based)\n");
    for (int i : {0, 1, 15, 16, 255, 256, 511}) {
        std::printf("  row %3d:", i);
        for (int c : {0, 15, 16, 64, 127})
            std::printf("  [%d] %.9g/%d", c, got[i * t.d + c], position_tag(i, c));
        std::printf("\n");
    }
    return ok && total == 0;
}

struct GpuInfo {
    cudaDeviceProp prop{};
    double peak_gbs = 0;
    double peak_fp32_tflops = 0;  // CUDA cores only; TF32 Tensor Cores are 8x this on A100
};

GpuInfo gpu_info() {
    GpuInfo g;
    check(cudaGetDeviceProperties(&g.prop, 0), "cudaGetDeviceProperties");
    int mem_clock_khz = 0, clock_khz = 0;
    cudaDeviceGetAttribute(&mem_clock_khz, cudaDevAttrMemoryClockRate, 0);
    cudaDeviceGetAttribute(&clock_khz, cudaDevAttrClockRate, 0);
    g.peak_gbs = 2.0 * mem_clock_khz * 1e3 * (g.prop.memoryBusWidth / 8) / 1e9;
    const int fp32_per_sm = (g.prop.major == 8 && g.prop.minor == 0) || g.prop.major < 8 ? 64 : 128;
    g.peak_fp32_tflops = 2.0 * fp32_per_sm * g.prop.multiProcessorCount * clock_khz * 1e3 / 1e12;
    return g;
}

struct Stats {
    double median, min, max, mean;
};

Stats stats(std::vector<float> ms) {
    std::sort(ms.begin(), ms.end());
    double sum = 0;
    for (float x : ms) sum += x;
    size_t n = ms.size();
    double med = n % 2 ? ms[n / 2] : 0.5 * (ms[n / 2 - 1] + ms[n / 2]);
    return {med, ms.front(), ms.back(), sum / n};
}

// Times solve() with CUDA events on the default stream, like a judge wrapping the call.
// cold = flush L2 before every timed call by writing a buffer larger than L2.
Stats time_solve(DeviceBuffers& b, bool cold, size_t l2_bytes) {
    void* flush = nullptr;
    size_t flush_bytes = std::max<size_t>(l2_bytes * 2, 64 << 20);
    if (cold) check(cudaMalloc(&flush, flush_bytes), "cudaMalloc(flush)");
    cudaEvent_t start, stop;
    check(cudaEventCreate(&start), "event");
    check(cudaEventCreate(&stop), "event");
    const auto warm_start = std::chrono::steady_clock::now();
    for (int i = 0; i < kWarmup || std::chrono::steady_clock::now() - warm_start < std::chrono::milliseconds(kWarmupMs);
         ++i) {
        b.poison_output();
        call_solve(b);
    }
    std::vector<float> ms;
    for (int i = 0; i < kRuns; ++i) {
        b.poison_output();
        if (cold) check(cudaMemsetAsync(flush, i & 0xff, flush_bytes), "flush L2");
        check(cudaEventRecord(start), "record");
        solve(b.Q.p, b.K.p, b.V.p, b.out.p, b.M, b.N, b.d);
        check(cudaEventRecord(stop), "record");
        check(cudaEventSynchronize(stop), "sync");
        check(cudaGetLastError(), "solve");
        float t;
        check(cudaEventElapsedTime(&t, start, stop), "elapsed");
        ms.push_back(t);
    }
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    if (flush) cudaFree(flush);
    return stats(ms);
}

// ---------------------------------------------------------------------------------------------
// Occupancy report. Achieved occupancy (Nsight Compute) needs GPU performance counters, which
// rented containers usually do not allow. Kernel activity tracing through CUPTI (what nsys uses)
// does work. It records every kernel solve() runs, whether launched through the runtime API (your
// kernels) or the driver API (cuBLAS), with its launch configuration, registers, shared memory and
// GPU time; the theoretical occupancy is computed from those.

struct KernelRecord {
    std::string name;
    dim3 grid, block;
    int regs = 0;
    size_t static_smem = 0, dyn_smem = 0;
    float us = 0;
};

std::vector<KernelRecord> g_kernels;

void CUPTIAPI buffer_requested(uint8_t** buffer, size_t* size, size_t* max_records) {
    *size = 4 << 20;
    *buffer = static_cast<uint8_t*>(std::aligned_alloc(8, *size));
    *max_records = 0;
}

void CUPTIAPI buffer_completed(CUcontext, uint32_t, uint8_t* buffer, size_t, size_t valid) {
    CUpti_Activity* record = nullptr;
    while (cuptiActivityGetNextRecord(buffer, valid, &record) == CUPTI_SUCCESS) {
        if (record->kind == CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL || record->kind == CUPTI_ACTIVITY_KIND_KERNEL) {
            const auto* k = reinterpret_cast<const CUpti_ActivityKernel9*>(record);
            KernelRecord r;
            r.name = k->name ? k->name : "?";
            r.grid = dim3(k->gridX, k->gridY, k->gridZ);
            r.block = dim3(k->blockX, k->blockY, k->blockZ);
            r.regs = k->registersPerThread;
            r.static_smem = k->staticSharedMemory;
            r.dyn_smem = k->dynamicSharedMemory;
            r.us = (k->end - k->start) / 1e3f;
            g_kernels.push_back(r);
        }
    }
    std::free(buffer);
}

std::string kernel_name(const std::string& mangled) {
    // With -rdc=true, kernels in an anonymous namespace get a "__nv_static_<n>__<hash>_..." prefix in front of the
    // Itanium-mangled name ("_Z..."); demangle from there.
    std::string m = mangled;
    if (m.rfind("__nv_static_", 0) == 0) {
        const size_t z = m.find("_Z", 12);
        if (z != std::string::npos) m = m.substr(z);
    }
    int status = 0;
    std::unique_ptr<char, void (*)(void*)> d(abi::__cxa_demangle(m.c_str(), nullptr, nullptr, &status), std::free);
    std::string n = status == 0 && d ? d.get() : mangled;
    if (n.rfind("void ", 0) == 0) n = n.substr(5);  // template kernels demangle with the return type
    const std::string anon = "(anonymous namespace)::";
    if (n.rfind(anon, 0) == 0) n = n.substr(anon.size());
    size_t paren = n.find('(');
    n = paren == std::string::npos ? n : n.substr(0, paren);
    size_t angle = n.find('<');  // cuBLAS kernel names carry long template argument lists
    return angle == std::string::npos ? n : n.substr(0, angle) + "<..>";
}

std::string dims(dim3 d) {
    if (d.y == 1 && d.z == 1) return std::to_string(d.x);
    if (d.z == 1) return std::to_string(d.x) + "x" + std::to_string(d.y);
    return std::to_string(d.x) + "x" + std::to_string(d.y) + "x" + std::to_string(d.z);
}

void run_occupancy(DeviceBuffers& b, const GpuInfo& g, double solve_ms) {
    constexpr int kCalls = 5;
    g_kernels.clear();
    CUptiResult r = cuptiActivityRegisterCallbacks(buffer_requested, buffer_completed);
    if (r == CUPTI_SUCCESS) r = cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL);
    if (r != CUPTI_SUCCESS) {
        const char* why = nullptr;
        cuptiGetResultString(r, &why);
        std::printf("\nOccupancy report skipped: CUPTI unavailable (%s)\n", why ? why : "?");
        return;
    }
    for (int i = 0; i < kCalls; ++i) {
        b.poison_output();
        call_solve(b);
    }
    cuptiActivityFlushAll(1);
    cuptiActivityDisable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL);

    // Group identical launches (same kernel and configuration), in launch order. The harness's own memset
    // (poisoning the output) runs as a memset, not a kernel, so it does not show up here.
    struct Group {
        KernelRecord k;
        std::vector<float> us;
    };
    std::vector<Group> groups;
    for (const KernelRecord& k : g_kernels) {
        auto it = std::find_if(groups.begin(), groups.end(), [&](const Group& x) {
            return x.k.name == k.name && x.k.grid.x == k.grid.x && x.k.grid.y == k.grid.y && x.k.grid.z == k.grid.z &&
                   x.k.block.x == k.block.x && x.k.block.y == k.block.y && x.k.block.z == k.block.z &&
                   x.k.dyn_smem == k.dyn_smem;
        });
        if (it == groups.end()) it = groups.insert(groups.end(), Group{k, {}});
        it->us.push_back(k.us);
    }

    const cudaDeviceProp& p = g.prop;
    const int max_warps = p.maxThreadsPerMultiProcessor / 32;
    std::printf("\nOccupancy (theoretical, from the launch configuration, registers and shared memory; achieved\n"
                "occupancy needs Nsight Compute performance counters, which rented containers usually do not allow;\n"
                "GPU time is L2 warm)\n");
    std::printf("%-28s %6s %9s %6s %9s %5s %9s %-17s %10s %7s %8s %11s\n", "Kernel", "Calls", "Grid", "Block", "Smem",
                "Regs", "Blocks/SM", "Limited by", "Occupancy", "Waves", "GPU fill", "GPU time");
    double kernel_ms_per_call = 0;
    for (const Group& x : groups) {
        const KernelRecord& k = x.k;
        const int threads = k.block.x * k.block.y * k.block.z;
        const int warps = (threads + 31) / 32;
        // Each resource on its own; the smallest one is the occupancy and names the limiter.
        const int by_blocks = p.maxBlocksPerMultiProcessor;
        const int by_threads = p.maxThreadsPerMultiProcessor / (warps * 32);
        const int regs_per_warp = (k.regs * 32 + 255) / 256 * 256;
        const int by_regs = k.regs ? p.regsPerMultiprocessor / regs_per_warp / warps : INT_MAX;
        const size_t smem_block = (k.static_smem + k.dyn_smem + p.reservedSharedMemPerBlock + 127) / 128 * 128;
        const int by_smem = static_cast<int>(p.sharedMemPerMultiprocessor / smem_block);
        const int per_sm = std::min({by_blocks, by_threads, by_regs, by_smem});
        std::string limiter;
        auto add = [&](int v, const char* what) {
            if (v == per_sm) limiter += limiter.empty() ? what : std::string("+") + what;
        };
        add(by_threads, "threads");
        add(by_regs, "registers");
        add(by_smem, "shared mem");
        add(by_blocks, "block cap");
        if (per_sm == 0) limiter = "cannot launch";

        const long long total_blocks = 1LL * k.grid.x * k.grid.y * k.grid.z;
        const long long capacity = 1LL * per_sm * p.multiProcessorCount;
        const double occupancy = 100.0 * per_sm * warps / max_warps;
        const double waves = capacity ? double(total_blocks) / capacity : 0;
        const double fill = capacity ? 100.0 * std::min(total_blocks, capacity) / capacity : 0;
        const double med_us = stats(x.us).median;
        kernel_ms_per_call += med_us * 1e-3 * x.us.size() / kCalls;

        std::string name = kernel_name(k.name);
        if (name.size() > 28) name = name.substr(0, 25) + "...";
        std::printf("%-28s %6.0f %9s %6s %7zu B %5d %9d %-17s %9.0f%% %7.2f %7.1f%% %8.4f ms\n", name.c_str(),
                    double(x.us.size()) / kCalls, dims(k.grid).c_str(), dims(k.block).c_str(), k.static_smem + k.dyn_smem,
                    k.regs, per_sm, limiter.c_str(), occupancy, waves, fill, med_us * 1e-3);
    }
    if (groups.empty()) {
        std::printf("(no kernels recorded)\n");
        return;
    }
    std::printf("Calls = kernels per solve() call. Smem = static + dynamic shared memory per block. Occupancy = resident\n"
                "warps per SM / %d when the SM is full. Waves = blocks / (Blocks/SM x %d SMs). GPU fill = share of the\n"
                "first wave's block slots that are used, so a small grid shows up as low GPU fill even when Occupancy is high.\n",
                max_warps, p.multiProcessorCount);
    std::printf("Kernel GPU time per solve() call: %.4f ms; solve() as timed above (L2 warm): %.4f ms;\n"
                "the difference is launch, memset and synchronization overhead.\n",
                kernel_ms_per_call, solve_ms);
}

bool run_perf() {
    GpuInfo g = gpu_info();
    std::printf("Performance test: M = 512, N = 256, d = 128, U(-0.1, 0.1)  (at least %d warmup calls and %d ms, then %d "
                "timed calls each)\n",
                kWarmup, kWarmupMs, kRuns);
    Test t = random_test("performance", kPerfM, kPerfN, kPerfD, -0.1f, 0.1f, 789);
    if (!run_test(t, false)) return false;
    const std::vector<float> ref = reference(t);
    DeviceBuffers b(t);
    // Read Q, K, V once and write the output once; two matmuls of 2 * M * N * d FLOPs each.
    const double bytes = 4.0 * (2.0 * kPerfM * kPerfD + 2.0 * kPerfN * kPerfD);
    const double flops = 4.0 * kPerfM * kPerfN * kPerfD;
    const char* label[2] = {"L2 warm (repeated calls)", "L2 cold (L2 flushed)  "};
    double warm_ms = 0;
    for (int cold = 0; cold < 2; ++cold) {
        Stats s = time_solve(b, cold, g.prop.l2CacheSize);
        if (!cold) warm_ms = s.median;
        const double sec = s.median * 1e-3;
        std::printf("  %s  median %.4f ms  (min %.4f, mean %.4f, max %.4f)  %.0f GFLOP/s = %.1f%% of FP32 peak, "
                    "%.0f GB/s\n",
                    label[cold], s.median, s.min, s.mean, s.max, flops / sec / 1e9,
                    100.0 * flops / sec / 1e12 / g.peak_fp32_tflops, bytes / sec / 1e9);
    }
    std::printf("  (%.0f MFLOP: QK^T and PV, 2*M*N*d each; %.0f KB: reading Q, K, V once and writing the output once.\n"
                "   FP32 CUDA-core peak %.1f TFLOP/s -> %.2f us; peak bandwidth %.0f GB/s -> %.2f us. At this size most of\n"
                "   the time goes to kernel launches and latency)\n",
                flops / 1e6, bytes / 1024, g.peak_fp32_tflops, flops / (g.peak_fp32_tflops * 1e12) * 1e6, g.peak_gbs,
                bytes / g.peak_gbs / 1e3);
    run_occupancy(b, g, warm_ms);
    b.poison_output();
    if (!call_solve(b)) return false;
    if (compare(b.out.read(), ref).mismatches) {
        std::printf("FAIL  output after timing runs is wrong (state leaking between calls?)\n");
        return false;
    }
    return true;
}

void print_gpu() {
    GpuInfo g = gpu_info();
    std::printf("GPU: %s, %d SMs, L2 %d MB, peak memory bandwidth %.0f GB/s, FP32 peak %.1f TFLOP/s\n", g.prop.name,
                g.prop.multiProcessorCount, g.prop.l2CacheSize >> 20, g.peak_gbs, g.peak_fp32_tflops);
}

bool run_all(const char* label, const std::vector<Test>& tests) {
    int passed = 0;
    for (const auto& t : tests) passed += run_test(t, false);
    std::printf("%s: %d/%zu passed\n", label, passed, tests.size());
    return passed == static_cast<int>(tests.size());
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);  // keep stdout and stderr in order when piped
    std::string mode = argc > 1 ? argv[1] : "submit";
    if (const char* e = std::getenv("HARNESS_GUARDS")) g_guards = std::strcmp(e, "0") != 0;
    print_gpu();
    if (!g_guards) std::printf("Out-of-bounds guards off (HARNESS_GUARDS=0)\n");
    if (mode == "example") return run_test(example_test(), true) ? 0 : 1;
    if (mode == "position") return run_position() ? 0 : 1;
    if (mode == "extra") {
        std::printf("Extra tests (not run by LeetGPU): larger and odd shapes within the constraints\n");
        return run_all("Extra tests", extra_tests()) ? 0 : 1;
    }
    bool ok = true;
    if (mode == "functional" || mode == "submit") {
        ok = run_all("Functional tests", functional_tests());
        if (!ok) return 1;
    }
    if (mode == "perf" || mode == "submit") ok = run_perf();
    return ok ? 0 : 1;
}
