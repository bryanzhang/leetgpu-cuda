// Reuse the challenge's test vectors, CPU reference, guards and CUDA-event timing.
#define main challenge_main
#include "harness.cu"
#undef main

// Defined in the candidate's translation unit. Never infer occupancy from SMEM alone.
extern "C" const void* tuning_kernel(int* threads, int* dynamic_bytes);

int main() {
    int threads, bytes;
    const void* kernel = tuning_kernel(&threads, &bytes);
    cudaFuncAttributes f{};
    check(cudaFuncGetAttributes(&f, kernel), "cudaFuncGetAttributes");
    int limit = 0;
    check(cudaDeviceGetAttribute(&limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, 0), "opt-in limit");
    if (threads > f.maxThreadsPerBlock || bytes + f.sharedSizeBytes > size_t(limit)) {
        std::fprintf(stderr, "Resource limit: block=%d/%d, smem=%zu/%d\n",
                     threads, f.maxThreadsPerBlock, bytes + f.sharedSizeBytes, limit);
        return 3;
    }
    if (bytes > f.maxDynamicSharedSizeBytes || bytes > 48 * 1024)
        check(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes), "SMEM opt-in");
    int blocks = 0;
    check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kernel, threads, bytes), "occupancy");
    if (!blocks) {
        std::fprintf(stderr, "No resident block possible\n");
        return 3;
    }
    Test t = random_test("performance", kPerfM, kPerfN, kPerfD, -0.1f, 0.1f, 789);
    if (!run_position() || !run_test(t, false)) return 1;
    DeviceBuffers b(t);
    Stats s = time_solve(b, false, 0);
    std::printf("TUNE %.6f %.6f %.6f %d %zu %zu %d %d\n",
                s.median * 1e3, s.min * 1e3, s.max * 1e3, f.numRegs,
                f.localSizeBytes, f.sharedSizeBytes, blocks, bytes);
    return 0;
}
