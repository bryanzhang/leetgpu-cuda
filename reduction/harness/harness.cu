// Local stand-in for the LeetGPU "Reduction" judge (challenges/medium/4_reduction).
//
// Mirrors challenge.py:
//   signature   extern "C" void solve(const float* input, float* output, int N)
//   reference   output[0] = float(sum(double(input)))
//   tolerance   |got - ref| <= atol + rtol * |ref|, atol = rtol = 1e-5 (torch.allclose)
//   output      allocated with torch.empty(1): never assume it starts at 0.
//               Here it is filled with NaN before every call so a missing init fails loudly.
//   tests       the 8 functional tests and the performance test (N = 4,194,304, U[0, 1000)).
//               Random values come from std::mt19937_64, not torch, so they differ from
//               LeetGPU's exact numbers but follow the same distributions and sizes.
//
// Usage: harness example | functional | perf | submit

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

extern "C" void solve(const float* input, float* output, int N);

namespace {

constexpr double kAtol = 1e-5;
constexpr double kRtol = 1e-5;
constexpr int kPerfN = 4194304;
constexpr int kWarmup = 5;
constexpr int kRuns = 20;

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error in %s: %s\n", what, cudaGetErrorString(e));
        std::exit(2);
    }
}

struct Test {
    std::string name;
    std::vector<float> data;
};

std::vector<float> uniform(size_t n, float lo, float hi, uint64_t seed) {
    std::mt19937_64 gen(seed);
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<float> v(n);
    for (auto& x : v) x = dist(gen);
    return v;
}

std::vector<Test> functional_tests() {
    std::vector<Test> t;
    t.push_back({"basic_example", {1, 2, 3, 4, 5, 6, 7, 8}});
    t.push_back({"negative_numbers", {-2.5f, 1.5f, -1.0f, 2.0f}});
    t.push_back({"single_element", {42.0f}});
    t.push_back({"all_zeros (N=1024)", std::vector<float>(1024, 0.0f)});
    t.push_back({"all_ones (N=1024)", std::vector<float>(1024, 1.0f)});
    t.push_back({"non_power_of_two (N=5)", {1, 2, 3, 4, 5}});
    t.push_back({"large_random (N=10,000, U[-1000,1000))", uniform(10000, -1000.0f, 1000.0f, 1)});
    t.push_back({"large_random_2 (N=15,000,000, U[0,1000))", uniform(15000000, 0.0f, 1000.0f, 2)});
    return t;
}

float reference(const std::vector<float>& v) {
    double s = 0.0;
    for (float x : v) s += x;
    return static_cast<float>(s);
}

bool allclose(float got, float ref, double* allowed) {
    *allowed = kAtol + kRtol * std::fabs(static_cast<double>(ref));
    return std::isfinite(got) && std::fabs(static_cast<double>(got) - ref) <= *allowed;
}

struct DeviceBuffers {
    float* in = nullptr;
    float* out = nullptr;
    int n = 0;
    explicit DeviceBuffers(const std::vector<float>& host) : n(static_cast<int>(host.size())) {
        check(cudaMalloc(&in, host.size() * sizeof(float)), "cudaMalloc(input)");
        check(cudaMalloc(&out, sizeof(float)), "cudaMalloc(output)");
        check(cudaMemcpy(in, host.data(), host.size() * sizeof(float), cudaMemcpyHostToDevice), "copy input");
    }
    ~DeviceBuffers() {
        cudaFree(in);
        cudaFree(out);
    }
    void poison_output() {
        const float nan = std::nanf("");
        check(cudaMemcpy(out, &nan, sizeof(float), cudaMemcpyHostToDevice), "poison output");
    }
    float read_output() {
        float v;
        check(cudaMemcpy(&v, out, sizeof(float), cudaMemcpyDeviceToHost), "read output");
        return v;
    }
};

// Calls solve() and surfaces launch and execution errors, which LeetGPU also reports.
bool call_solve(DeviceBuffers& b) {
    solve(b.in, b.out, b.n);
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
    return true;
}

bool run_test(const Test& t, bool verbose) {
    DeviceBuffers b(t.data);
    b.poison_output();
    if (!call_solve(b)) {
        std::printf("FAIL  %s\n", t.name.c_str());
        return false;
    }
    float got = b.read_output();
    float ref = reference(t.data);
    double allowed;
    bool ok = allclose(got, ref, &allowed);
    std::printf("%s  %-44s got=%.9g  expected=%.9g  |diff|=%.3g  allowed=%.3g\n", ok ? "PASS" : "FAIL",
                t.name.c_str(), got, ref, std::fabs(static_cast<double>(got) - ref), allowed);
    if (verbose && t.data.size() <= 16) {
        std::printf("  input: [");
        for (size_t i = 0; i < t.data.size(); ++i) std::printf(i ? ", %g" : "%g", t.data[i]);
        std::printf("]\n");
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
    for (int i = 0; i < kWarmup; ++i) {
        b.poison_output();
        call_solve(b);
    }
    std::vector<float> ms;
    for (int i = 0; i < kRuns; ++i) {
        b.poison_output();
        if (cold) check(cudaMemsetAsync(flush, i & 0xff, flush_bytes), "flush L2");
        check(cudaEventRecord(start), "record");
        solve(b.in, b.out, b.n);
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

bool run_perf() {
    GpuInfo g = gpu_info();
    std::printf("Performance test: N = 4,194,304, U[0, 1000)  (%d warmup + %d timed calls each)\n", kWarmup, kRuns);
    Test t{"performance (N=4,194,304)", uniform(kPerfN, 0.0f, 1000.0f, 3)};
    if (!run_test(t, false)) return false;
    DeviceBuffers b(t.data);
    const double bytes = 4.0 * kPerfN;
    const char* label[2] = {"L2 warm (repeated calls)", "L2 cold (L2 flushed)  "};
    for (int cold = 0; cold < 2; ++cold) {
        Stats s = time_solve(b, cold, g.prop.l2CacheSize);
        std::printf("  %s  median %.4f ms  (min %.4f, mean %.4f, max %.4f)  effective %.0f GB/s = %.0f%% of peak\n",
                    label[cold], s.median, s.min, s.mean, s.max, bytes / (s.median * 1e-3) / 1e9,
                    100.0 * bytes / (s.median * 1e-3) / 1e9 / g.peak_gbs);
    }
    b.poison_output();
    call_solve(b);
    float got = b.read_output();
    double allowed;
    if (!allclose(got, reference(t.data), &allowed)) {
        std::printf("FAIL  result after timing runs is wrong: %.9g (state leaking between calls?)\n", got);
        return false;
    }
    return true;
}

void print_gpu() {
    GpuInfo g = gpu_info();
    std::printf("GPU: %s, %d SMs, L2 %d MB, peak memory bandwidth %.0f GB/s\n", g.prop.name,
                g.prop.multiProcessorCount, g.prop.l2CacheSize >> 20, g.peak_gbs);
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);  // keep stdout and stderr in order when piped
    std::string mode = argc > 1 ? argv[1] : "submit";
    print_gpu();
    if (mode == "example") {
        Test t{"example", {1, 2, 3, 4, 5, 6, 7, 8}};
        return run_test(t, true) ? 0 : 1;
    }
    bool ok = true;
    if (mode == "functional" || mode == "submit") {
        auto tests = functional_tests();
        int passed = 0;
        for (const auto& t : tests) passed += run_test(t, false);
        std::printf("Functional tests: %d/%zu passed\n", passed, tests.size());
        ok = passed == static_cast<int>(tests.size());
        if (!ok) return 1;
    }
    if (mode == "perf" || mode == "submit") ok = run_perf();
    return ok ? 0 : 1;
}
