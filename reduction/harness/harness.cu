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

#include <climits>
#include <cupti.h>
#include <cxxabi.h>
#include <map>
#include <memory>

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
        b.poison_output();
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
                "Nsight Compute performance counters, which this machine does not allow; GPU time is L2 warm)\n");
    std::printf("%-26s %6s %8s %6s %8s %5s %9s %-14s %10s %7s %8s %11s\n", "Kernel", "Calls", "Grid", "Block",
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
        std::printf("%-26s %6.0f %8s %6s %6zu B %5d %9d %-14s %9.0f%% %7.2f %7.1f%% %8.4f ms\n", name.c_str(),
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
    std::printf("Performance test: N = 4,194,304, U[0, 1000)  (%d warmup + %d timed calls each)\n", kWarmup, kRuns);
    Test t{"performance (N=4,194,304)", uniform(kPerfN, 0.0f, 1000.0f, 3)};
    if (!run_test(t, false)) return false;
    DeviceBuffers b(t.data);
    const double bytes = 4.0 * kPerfN;
    const char* label[2] = {"L2 warm (repeated calls)", "L2 cold (L2 flushed)  "};
    double warm_ms = 0;
    for (int cold = 0; cold < 2; ++cold) {
        Stats s = time_solve(b, cold, g.prop.l2CacheSize);
        if (!cold) warm_ms = s.median;
        std::printf("  %s  median %.4f ms  (min %.4f, mean %.4f, max %.4f)  effective %.0f GB/s = %.0f%% of peak\n",
                    label[cold], s.median, s.min, s.mean, s.max, bytes / (s.median * 1e-3) / 1e9,
                    100.0 * bytes / (s.median * 1e-3) / 1e9 / g.peak_gbs);
    }
    run_occupancy(b, g, warm_ms);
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
