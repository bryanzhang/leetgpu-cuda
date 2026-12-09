// Local stand-in for the LeetGPU "MoE Top-K Gating" judge (challenges/medium/67_moe_topk_gating).
//
// Mirrors challenge.py:
//   signature   extern "C" void solve(const float* logits, float* topk_weights, int* topk_indices, int M, int E, int k)
//   reference   vals, indices = torch.topk(logits, k, dim=-1); weights = torch.softmax(vals, dim=-1)
//               Each row of the M x E logits gives its k largest values in descending order; topk_indices holds
//               their expert indices and topk_weights the softmax of those k values, in the same order.
//   tolerance   atol = rtol = 1e-5 (torch.allclose): every weight |got - ref| <= 1e-5 + 1e-5 * |ref|, and every
//               index must be the expected one. Here the reference softmax is computed in double and rounded once.
//               torch.topk does not specify the order of equal logits, so an index is also accepted when its logit
//               equals the expected one (and no expert appears twice in the row). Random normal logits almost
//               never tie; the extra test many_ties exercises this.
//   outputs     LeetGPU allocates them with torch.zeros. Here topk_weights is filled with NaN and topk_indices with -1
//               before every call, so an output that is never written fails.
//   tests       the example, the 7 functional tests (same sizes and fixed values as challenge.py; the random ones
//               are N(0, 1) from std::mt19937_64, not torch, so the numbers differ) and the performance test
//               (M = 1,024, E = 64, k = 2). "extra" adds larger and odd shapes within the constraints
//               (M <= 10,000, E <= 256, k <= E); LeetGPU does not run those.
//
// Out-of-bounds guards (turned off by ./debug.sh so compute-sanitizer sees the real bounds):
//   - logits has 1 MB of +inf before and after it. A kernel that reads past either end and compares the value picks
//     +inf as a top value, so the index or the weight comes out wrong. Reads into a neighbouring row stay inside the
//     buffer and are not caught here: ./debug.sh cannot see them either, but the tests usually do.
//   - topk_weights and topk_indices each have 255 sentinel words before and after them, checked after every call.
//
// Usage: harness example | functional | perf | submit | extra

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
#include <map>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <vector>

extern "C" void solve(const float* logits, float* topk_weights, int* topk_indices, int M, int E, int k);

namespace {

constexpr double kAtol = 1e-5;
constexpr double kRtol = 1e-5;
constexpr int kPerfM = 1024, kPerfE = 64, kPerfK = 2;
constexpr int kWarmup = 5;                    // at least this many warmup calls ...
constexpr int kWarmupMs = 300;                // ... and at least this long, so the GPU clocks ramp up from idle
constexpr int kRuns = 20;
constexpr size_t kInputGuard = (1 << 20) / sizeof(float);  // +inf floats before and after logits
constexpr size_t kOutputGuard = 255;                       // sentinel words before and after each output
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
    int M = 0, E = 0, k = 0;
    std::vector<float> logits;  // M x E, row-major
};

Test make(const char* name, int M, int E, int k, std::vector<float> logits) {
    char full[128];
    std::snprintf(full, sizeof full, "%s (M=%d, E=%d, k=%d)", name, M, E, k);
    return {full, M, E, k, std::move(logits)};
}

std::vector<float> randn(size_t n, uint64_t seed) {
    std::mt19937_64 gen(seed);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<float> v(n);
    for (auto& x : v) x = dist(gen);
    return v;
}

// Small integers: many equal logits in every row.
std::vector<float> small_ints(size_t n, int values, uint64_t seed) {
    std::mt19937_64 gen(seed);
    std::uniform_int_distribution<int> dist(0, values - 1);
    std::vector<float> v(n);
    for (auto& x : v) x = static_cast<float>(dist(gen));
    return v;
}

Test example_test() { return make("example", 2, 4, 2, {1, 2, 3, 4, 4, 3, 2, 1}); }

std::vector<Test> functional_tests() {
    std::vector<Test> t;
    t.push_back(make("basic_example", 2, 4, 2, {1, 2, 3, 4, 4, 3, 2, 1}));
    t.push_back(make("k_equals_1", 3, 3, 1, {5, 1, 3, 2, 8, 4, 6, 2, 9}));
    t.push_back(make("k_equals_E", 2, 3, 3, {1, 2, 3, 3, 1, 2}));
    t.push_back(make("typical_moe", 4, 8, 2, randn(4 * 8, 42)));
    t.push_back(make("larger_E", 8, 64, 2, randn(8 * 64, 123)));
    t.push_back(make("negative_logits", 2, 4, 2, {-1, -2, -3, -4, -4, -1, -2, -3}));
    t.push_back(make("medium", 100, 16, 4, randn(100 * 16, 456)));
    return t;
}

std::vector<Test> extra_tests() {
    std::vector<Test> t;
    t.push_back(make("max_size", 10000, 256, 2, randn(10000 * 256, 1001)));
    t.push_back(make("E8_k2", 10000, 8, 2, randn(10000 * 8, 1002)));
    t.push_back(make("E128_k8", 4096, 128, 8, randn(4096 * 128, 1003)));
    t.push_back(make("E256_k8", 4096, 256, 8, randn(4096 * 256, 1004)));
    t.push_back(make("odd_E", 1000, 37, 3, randn(1000 * 37, 1005)));
    t.push_back(make("k_equals_E_256", 64, 256, 256, randn(64 * 256, 1006)));
    t.push_back(make("E1", 5, 1, 1, randn(5, 1007)));
    t.push_back(make("many_ties", 256, 64, 4, small_ints(256 * 64, 4, 1008)));
    t.push_back(make("perf_shape_seed2", kPerfM, kPerfE, kPerfK, randn(size_t(kPerfM) * kPerfE, 1009)));
    return t;
}

struct Expected {
    std::vector<float> weights;  // M x k
    std::vector<int> indices;    // M x k
};

// Per row: the k largest logits, descending (equal logits by ascending index), softmax over them in double.
Expected reference(const Test& t) {
    Expected r;
    r.weights.resize(size_t(t.M) * t.k);
    r.indices.resize(size_t(t.M) * t.k);
    std::vector<int> order(t.E);
    for (int m = 0; m < t.M; ++m) {
        const float* row = t.logits.data() + size_t(m) * t.E;
        std::iota(order.begin(), order.end(), 0);
        std::partial_sort(order.begin(), order.begin() + t.k, order.end(),
                          [&](int a, int b) { return row[a] > row[b] || (row[a] == row[b] && a < b); });
        const double mx = row[order[0]];
        double sum = 0;
        for (int j = 0; j < t.k; ++j) sum += std::exp(double(row[order[j]]) - mx);
        for (int j = 0; j < t.k; ++j) {
            r.indices[size_t(m) * t.k + j] = order[j];
            r.weights[size_t(m) * t.k + j] = static_cast<float>(std::exp(double(row[order[j]]) - mx) / sum);
        }
    }
    return r;
}

struct Check {
    size_t weight_mismatches = 0, index_mismatches = 0, ties_accepted = 0;
    size_t worst = 0;  // position (m * k + j) of the weight closest to (or furthest past) its tolerance
    double worst_diff = 0, worst_allowed = 0, worst_ratio = -1;
    long first_bad_index = -1;
};

Check compare(const Test& t, const std::vector<float>& got_w, const std::vector<int>& got_i, const Expected& ref) {
    Check c;
    for (int m = 0; m < t.M; ++m) {
        const float* row = t.logits.data() + size_t(m) * t.E;
        for (int j = 0; j < t.k; ++j) {
            const size_t p = size_t(m) * t.k + j;
            const double allowed = kAtol + kRtol * std::fabs(double(ref.weights[p]));
            const double diff = std::isfinite(got_w[p]) ? std::fabs(double(got_w[p]) - ref.weights[p]) : INFINITY;
            if (!(diff <= allowed)) ++c.weight_mismatches;
            if (diff / allowed > c.worst_ratio) {
                c.worst_ratio = diff / allowed;
                c.worst = p, c.worst_diff = diff, c.worst_allowed = allowed;
            }
            const int g = got_i[p], e = ref.indices[p];
            const bool tie = g != e && g >= 0 && g < t.E && row[g] == row[e];
            bool ok = g == e || tie;
            for (int jj = 0; ok && jj < j; ++jj) ok = got_i[size_t(m) * t.k + jj] != g;  // no expert twice
            if (ok && tie) ++c.ties_accepted;
            if (!ok) {
                ++c.index_mismatches;
                if (c.first_bad_index < 0) c.first_bad_index = static_cast<long>(p);
            }
        }
    }
    return c;
}

// A device output with sentinel words before and after it. The front guard is rounded up to 256 words, so the
// output itself stays 1 KB aligned.
template <class T>
struct GuardedOutput {
    static_assert(sizeof(T) == 4, "sentinels are 32-bit");
    T* alloc = nullptr;
    T* p = nullptr;
    size_t n = 0, front = 0, back = 0;
    void init(size_t count, const char* what) {
        n = count;
        front = g_guards ? 256 : 0;
        back = g_guards ? kOutputGuard : 0;
        check(cudaMalloc(&alloc, (front + n + back) * sizeof(T)), what);
        p = alloc + front;
        if (g_guards) {
            std::vector<uint32_t> s(std::max(front, back), kSentinel);
            check(cudaMemcpy(alloc, s.data(), front * sizeof(T), cudaMemcpyHostToDevice), what);
            check(cudaMemcpy(p + n, s.data(), back * sizeof(T), cudaMemcpyHostToDevice), what);
        }
    }
    ~GuardedOutput() { cudaFree(alloc); }
    void poison() { check(cudaMemsetAsync(p, 0xff, n * sizeof(T)), "poison output"); }  // NaN / -1
    std::vector<T> read() {
        std::vector<T> v(n);
        check(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost), "read output");
        return v;
    }
    int guard_overwritten() {
        if (!g_guards) return 0;
        std::vector<uint32_t> s(front + back);
        check(cudaMemcpy(s.data(), alloc, front * sizeof(T), cudaMemcpyDeviceToHost), "output guard");
        check(cudaMemcpy(s.data() + front, p + n, back * sizeof(T), cudaMemcpyDeviceToHost), "output guard");
        return static_cast<int>(std::count_if(s.begin(), s.end(), [](uint32_t x) { return x != kSentinel; }));
    }
};

struct DeviceBuffers {
    float* in_alloc = nullptr;
    float* logits = nullptr;  // what solve() gets
    GuardedOutput<float> weights;
    GuardedOutput<int> indices;
    int M, E, k;
    explicit DeviceBuffers(const Test& t) : M(t.M), E(t.E), k(t.k) {
        const size_t n = size_t(M) * E, guard = g_guards ? kInputGuard : 0;
        check(cudaMalloc(&in_alloc, (n + 2 * guard) * sizeof(float)), "cudaMalloc(logits)");
        logits = in_alloc + guard;  // 1 MB offset: still 256-byte aligned
        check(cudaMemcpy(logits, t.logits.data(), n * sizeof(float), cudaMemcpyHostToDevice), "copy logits");
        if (guard) {
            std::vector<float> g(guard, INFINITY);
            check(cudaMemcpy(in_alloc, g.data(), guard * sizeof(float), cudaMemcpyHostToDevice), "logits guard");
            check(cudaMemcpy(logits + n, g.data(), guard * sizeof(float), cudaMemcpyHostToDevice), "logits guard");
        }
        weights.init(size_t(M) * k, "cudaMalloc(topk_weights)");
        indices.init(size_t(M) * k, "cudaMalloc(topk_indices)");
    }
    ~DeviceBuffers() { cudaFree(in_alloc); }
    void poison_outputs() {
        weights.poison();
        indices.poison();
    }
};

// Calls solve() and surfaces launch and execution errors, which LeetGPU also reports.
bool call_solve(DeviceBuffers& b) {
    solve(b.logits, b.weights.p, b.indices.p, b.M, b.E, b.k);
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
    const int over_w = b.weights.guard_overwritten(), over_i = b.indices.guard_overwritten();
    if (over_w || over_i) {
        std::printf("  solve() wrote outside its outputs: %d sentinel words around topk_weights and %d around\n"
                    "  topk_indices changed. Tip: ./debug.sh <solution.cu> <test mode> shows the faulting line.\n",
                    over_w, over_i);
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

void print_rows(const char* label, const int* v, int rows, int cols) {
    std::printf("  %s: [", label);
    for (int r = 0; r < rows; ++r) {
        std::printf(r ? ", [" : "[");
        for (int c = 0; c < cols; ++c) std::printf(c ? ", %d" : "%d", v[size_t(r) * cols + c]);
        std::printf("]");
    }
    std::printf("]\n");
}

// Prints one PASS/FAIL line (plus details on failure). Returns whether both outputs match.
bool report(const Test& t, const std::vector<float>& got_w, const std::vector<int>& got_i, const Expected& ref) {
    const Check c = compare(t, got_w, got_i, ref);
    const bool ok = c.weight_mismatches == 0 && c.index_mismatches == 0;
    const size_t w = c.worst;
    std::printf("%s  %-38s worst weight[%zu][%zu]: got=%.7g expected=%.7g |diff|=%.3g allowed=%.3g", ok ? "PASS" : "FAIL",
                t.name.c_str(), w / t.k, w % t.k, got_w[w], ref.weights[w], c.worst_diff, c.worst_allowed);
    if (c.weight_mismatches) std::printf("  weight mismatches=%zu/%zu", c.weight_mismatches, ref.weights.size());
    if (c.ties_accepted) std::printf("  (%zu equal logits in another order, accepted)", c.ties_accepted);
    std::printf("\n");
    if (c.index_mismatches) {
        const size_t p = static_cast<size_t>(c.first_bad_index);
        const int m = static_cast<int>(p / t.k), g = got_i[p], e = ref.indices[p];
        const float* row = t.logits.data() + size_t(m) * t.E;
        std::printf("      index mismatches=%zu/%zu, first at [%d][%zu]: got %d", c.index_mismatches, ref.indices.size(), m,
                    p % t.k, g);
        const int* got_row = got_i.data() + size_t(m) * t.k;
        if (g < 0 || g >= t.E) std::printf(" (not an expert index)");
        else if (std::find(got_row, got_row + p % t.k, g) != got_row + p % t.k)
            std::printf(" (logit %.7g, already chosen earlier in this row)", row[g]);
        else std::printf(" (logit %.7g)", row[g]);
        std::printf(", expected %d (logit %.7g)\n", e, row[e]);
    }
    static bool hint_shown = false;
    const bool unwritten = std::any_of(got_w.begin(), got_w.end(), [](float x) { return std::isnan(x); }) ||
                           std::any_of(got_i.begin(), got_i.end(), [](int x) { return x == -1; });
    if (!ok && !hint_shown && unwritten) {
        hint_shown = true;
        std::printf("  NaN weights or -1 indices: some outputs were never written (both are set so before each call)%s.\n",
                    g_guards ? ", or a NaN came from reading outside logits (+inf guard; ./debug.sh <solution.cu> "
                               "functional finds the line)"
                             : "");
    }
    return ok;
}

bool run_test(const Test& t, bool verbose) {
    DeviceBuffers b(t);
    b.poison_outputs();
    if (!call_solve(b)) {
        std::printf("FAIL  %s\n", t.name.c_str());
        return false;
    }
    const std::vector<float> got_w = b.weights.read();
    const std::vector<int> got_i = b.indices.read();
    const Expected ref = reference(t);
    const bool ok = report(t, got_w, got_i, ref);
    if (verbose && t.logits.size() <= 64) {
        print_rows("logits          ", t.logits.data(), t.M, t.E);
        print_rows("topk_weights    ", got_w.data(), t.M, t.k);
        print_rows("expected weights", ref.weights.data(), t.M, t.k);
        print_rows("topk_indices    ", got_i.data(), t.M, t.k);
        print_rows("expected indices", ref.indices.data(), t.M, t.k);
    }
    return ok;
}

struct GpuInfo {
    cudaDeviceProp prop{};
    double peak_gbs = 0;
};

GpuInfo gpu_info() {
    GpuInfo g;
    check(cudaGetDeviceProperties(&g.prop, 0), "cudaGetDeviceProperties");
    int mem_clock_khz = 0;
    cudaDeviceGetAttribute(&mem_clock_khz, cudaDevAttrMemoryClockRate, 0);
    g.peak_gbs = 2.0 * mem_clock_khz * 1e3 * (g.prop.memoryBusWidth / 8) / 1e9;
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
        b.poison_outputs();
        call_solve(b);
    }
    std::vector<float> ms;
    for (int i = 0; i < kRuns; ++i) {
        b.poison_outputs();
        if (cold) check(cudaMemsetAsync(flush, i & 0xff, flush_bytes), "flush L2");
        check(cudaEventRecord(start), "record");
        solve(b.logits, b.weights.p, b.indices.p, b.M, b.E, b.k);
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
// rented containers usually do not allow. Launch tracing through CUPTI (what nsys uses) does
// work, so for every kernel that solve() launches this records the launch configuration and the
// GPU time, then asks the CUDA occupancy API for the theoretical occupancy.

struct Launch {
    const void* func = nullptr;
    std::string name;
    dim3 grid, block;
    size_t dyn_smem = 0;
    uint32_t correlation = 0;
};

std::vector<Launch> g_launches;
std::map<uint32_t, uint64_t> g_kernel_ns;  // CUPTI correlation id -> kernel GPU time

void CUPTIAPI on_runtime_api(void*, CUpti_CallbackDomain, CUpti_CallbackId cbid, const void* data) {
    const auto* cb = static_cast<const CUpti_CallbackData*>(data);
    if (cb->callbackSite != CUPTI_API_ENTER) return;
    Launch l;
    l.correlation = cb->correlationId;
    switch (cbid) {
        case CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernel_v7000:
        case CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernel_ptsz_v7000: {
            const auto* a = static_cast<const cudaLaunchKernel_v7000_params*>(cb->functionParams);
            l.func = a->func, l.grid = a->gridDim, l.block = a->blockDim, l.dyn_smem = a->sharedMem;
            break;
        }
        case CUPTI_RUNTIME_TRACE_CBID_cudaLaunchCooperativeKernel_v9000:
        case CUPTI_RUNTIME_TRACE_CBID_cudaLaunchCooperativeKernel_ptsz_v9000: {
            const auto* a = static_cast<const cudaLaunchCooperativeKernel_v9000_params*>(cb->functionParams);
            l.func = a->func, l.grid = a->gridDim, l.block = a->blockDim, l.dyn_smem = a->sharedMem;
            break;
        }
        case CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernelExC_v11060:
        case CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernelExC_ptsz_v11060: {
            const auto* a = static_cast<const cudaLaunchKernelExC_v11060_params*>(cb->functionParams);
            l.func = a->func, l.grid = a->config->gridDim, l.block = a->config->blockDim;
            l.dyn_smem = a->config->dynamicSmemBytes;
            break;
        }
        default:
            return;
    }
    l.name = cb->symbolName ? cb->symbolName : "?";  // only valid for launch callbacks
    g_launches.push_back(l);
}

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
            g_kernel_ns[k->correlationId] = k->end - k->start;
        }
    }
    std::free(buffer);
}

std::string kernel_name(const std::string& mangled) {
    int status = 0;
    std::unique_ptr<char, void (*)(void*)> d(abi::__cxa_demangle(mangled.c_str(), nullptr, nullptr, &status), std::free);
    std::string n = status == 0 && d ? d.get() : mangled;
    if (n.rfind("void ", 0) == 0) n = n.substr(5);  // template kernels demangle with the return type
    size_t paren = n.find('(');
    return paren == std::string::npos ? n : n.substr(0, paren);
}

std::string dims(dim3 d) {
    if (d.y == 1 && d.z == 1) return std::to_string(d.x);
    if (d.z == 1) return std::to_string(d.x) + "x" + std::to_string(d.y);
    return std::to_string(d.x) + "x" + std::to_string(d.y) + "x" + std::to_string(d.z);
}

void run_occupancy(DeviceBuffers& b, const GpuInfo& g, double solve_ms) {
    constexpr int kCalls = 5;
    g_launches.clear();
    g_kernel_ns.clear();
    CUpti_SubscriberHandle sub;
    CUptiResult r = cuptiSubscribe(&sub, on_runtime_api, nullptr);
    if (r == CUPTI_SUCCESS) r = cuptiActivityRegisterCallbacks(buffer_requested, buffer_completed);
    if (r != CUPTI_SUCCESS) {
        const char* why = nullptr;
        cuptiGetResultString(r, &why);
        std::printf("\nOccupancy report skipped: CUPTI unavailable (%s)\n", why ? why : "?");
        return;
    }
    cuptiEnableDomain(1, sub, CUPTI_CB_DOMAIN_RUNTIME_API);
    cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL);
    for (int i = 0; i < kCalls; ++i) {
        b.poison_outputs();
        call_solve(b);
    }
    cuptiActivityFlushAll(1);
    cuptiActivityDisable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL);
    cuptiEnableDomain(0, sub, CUPTI_CB_DOMAIN_RUNTIME_API);
    cuptiUnsubscribe(sub);

    // Group identical launches (same kernel and configuration), in launch order.
    struct Group {
        Launch l;
        std::vector<float> us;
        int launches = 0;
    };
    std::vector<Group> groups;
    for (const Launch& l : g_launches) {
        auto it = std::find_if(groups.begin(), groups.end(), [&](const Group& x) {
            return x.l.func == l.func && x.l.grid.x == l.grid.x && x.l.grid.y == l.grid.y && x.l.grid.z == l.grid.z &&
                   x.l.block.x == l.block.x && x.l.block.y == l.block.y && x.l.block.z == l.block.z &&
                   x.l.dyn_smem == l.dyn_smem;
        });
        if (it == groups.end()) it = groups.insert(groups.end(), Group{l, {}, 0});
        it->launches++;
        auto t = g_kernel_ns.find(l.correlation);
        if (t != g_kernel_ns.end()) it->us.push_back(t->second / 1e3f);
    }

    const cudaDeviceProp& p = g.prop;
    const int max_warps = p.maxThreadsPerMultiProcessor / 32;
    std::printf("\nOccupancy (theoretical: launch configuration + CUDA occupancy API; achieved occupancy needs\n"
                "Nsight Compute performance counters, which rented containers usually do not allow; GPU time is L2 warm)\n");
    std::printf("%-26s %6s %9s %6s %8s %5s %9s %-17s %10s %7s %8s %11s\n", "Kernel", "Calls", "Grid", "Block",
                "DynSmem", "Regs", "Blocks/SM", "Limited by", "Occupancy", "Waves", "GPU fill", "GPU time");
    double kernel_ms_per_call = 0;
    for (const Group& x : groups) {
        cudaFuncAttributes a{};
        cudaFuncGetAttributes(&a, x.l.func);
        const int threads = x.l.block.x * x.l.block.y * x.l.block.z;
        const int warps = (threads + 31) / 32;
        int per_sm = 0;
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, x.l.func, threads, x.l.dyn_smem);

        // Each resource on its own, to name the limiter.
        const int by_blocks = p.maxBlocksPerMultiProcessor;
        const int by_threads = p.maxThreadsPerMultiProcessor / (warps * 32);
        const int regs_per_warp = (a.numRegs * 32 + 255) / 256 * 256;
        const int by_regs = a.numRegs ? p.regsPerMultiprocessor / regs_per_warp / warps : INT_MAX;
        const size_t smem_block = (a.sharedSizeBytes + x.l.dyn_smem + p.reservedSharedMemPerBlock + 127) / 128 * 128;
        const int by_smem = static_cast<int>(p.sharedMemPerMultiprocessor / smem_block);
        std::string limiter;
        auto add = [&](int v, const char* what) {
            if (v == per_sm) limiter += limiter.empty() ? what : std::string("+") + what;
        };
        add(by_threads, "threads");
        add(by_regs, "registers");
        add(by_smem, "shared mem");
        add(by_blocks, "block cap");
        if (per_sm == 0) limiter = "cannot launch";
        if (limiter.empty()) limiter = "?";

        const long long total_blocks = 1LL * x.l.grid.x * x.l.grid.y * x.l.grid.z;
        const long long capacity = 1LL * per_sm * p.multiProcessorCount;
        const double occupancy = 100.0 * per_sm * warps / max_warps;
        const double waves = capacity ? double(total_blocks) / capacity : 0;
        const double fill = capacity ? 100.0 * std::min(total_blocks, capacity) / capacity : 0;
        std::vector<float> us = x.us;
        double med_us = us.empty() ? 0 : stats(us).median;
        kernel_ms_per_call += med_us * 1e-3 * x.launches / kCalls;

        std::string name = kernel_name(x.l.name);
        if (name.size() > 26) name = name.substr(0, 23) + "...";
        std::printf("%-26s %6.0f %9s %6s %6zu B %5d %9d %-17s %9.0f%% %7.2f %7.1f%% %8.4f ms\n", name.c_str(),
                    double(x.launches) / kCalls, dims(x.l.grid).c_str(), dims(x.l.block).c_str(), x.l.dyn_smem,
                    a.numRegs, per_sm, limiter.c_str(), occupancy, waves, fill, med_us * 1e-3);
    }
    if (groups.empty()) {
        std::printf("(no kernel launches recorded)\n");
        return;
    }
    std::printf("Calls = launches per solve() call. Occupancy = resident warps per SM / %d when the SM is full.\n"
                "Waves = blocks / (Blocks/SM x %d SMs). GPU fill = share of the first wave's block slots that are used,\n"
                "so a small grid shows up as low GPU fill even when Occupancy is high.\n",
                max_warps, p.multiProcessorCount);
    std::printf("Kernel GPU time per solve() call: %.4f ms; solve() as timed above (L2 warm): %.4f ms;\n"
                "the difference is launch, memset and synchronization overhead.\n",
                kernel_ms_per_call, solve_ms);
}

bool run_perf() {
    GpuInfo g = gpu_info();
    std::printf("Performance test: M = 1,024, E = 64, k = 2, N(0, 1)  (at least %d warmup calls and %d ms, then %d timed "
                "calls each)\n",
                kWarmup, kWarmupMs, kRuns);
    Test t = make("performance", kPerfM, kPerfE, kPerfK, randn(size_t(kPerfM) * kPerfE, 789));
    if (!run_test(t, false)) return false;
    const Expected ref = reference(t);
    DeviceBuffers b(t);
    // Read the logits once, write k weights and k indices per row: 256 KB + 16 KB.
    const double bytes = 4.0 * kPerfM * kPerfE + 8.0 * kPerfM * kPerfK;
    const char* label[2] = {"L2 warm (repeated calls)", "L2 cold (L2 flushed)  "};
    double warm_ms = 0;
    for (int cold = 0; cold < 2; ++cold) {
        Stats s = time_solve(b, cold, g.prop.l2CacheSize);
        if (!cold) warm_ms = s.median;
        std::printf("  %s  median %.4f ms  (min %.4f, mean %.4f, max %.4f)  effective %.0f GB/s = %.1f%% of peak\n",
                    label[cold], s.median, s.min, s.mean, s.max, bytes / (s.median * 1e-3) / 1e9,
                    100.0 * bytes / (s.median * 1e-3) / 1e9 / g.peak_gbs);
    }
    std::printf("  (effective bandwidth counts %.0f KB: reading the logits once and writing both outputs once, %.2f us at\n"
                "   peak bandwidth. At this size the time goes to kernel launch and latency, not bandwidth)\n",
                bytes / 1024, bytes / g.peak_gbs / 1e3);
    run_occupancy(b, g, warm_ms);
    b.poison_outputs();
    if (!call_solve(b)) return false;
    const Check c = compare(t, b.weights.read(), b.indices.read(), ref);
    if (c.weight_mismatches || c.index_mismatches) {
        std::printf("FAIL  output after timing runs is wrong (state leaking between calls?)\n");
        return false;
    }
    return true;
}

void print_gpu() {
    GpuInfo g = gpu_info();
    std::printf("GPU: %s, %d SMs, L2 %d MB, peak memory bandwidth %.0f GB/s\n", g.prop.name, g.prop.multiProcessorCount,
                g.prop.l2CacheSize >> 20, g.peak_gbs);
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
