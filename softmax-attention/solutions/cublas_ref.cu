// cuBLAS baseline, for local comparison only: LeetGPU does not allow external libraries.
//
// Materializes the scores, like the textbook formula:
//   S = Q K^T / sqrt(d)   cublasSgemm
//   P = softmax(S)        one block per row, in place
//   O = P V               cublasSgemm
// Rows of Q are processed in chunks so that S never exceeds 64 Mi floats (256 MB): at the limits
// (M = N = 100,000) the full S would be 40 GB.
//
// The handle and the S buffer are created on the first call and reused, so the timed calls do not pay for them.
// CUBLAS_TF32=1 makes both GEMMs use TF32 Tensor Cores (cublasSetMathMode); the default is plain FP32, which is what
// torch.matmul does on float32 unless TF32 is enabled. TF32 rounds the inputs to a 10-bit mantissa and misses the 1e-4
// tolerance on basic_example (V up to 12: error 1.5e-3), so time it with the perf mode:
//   CUBLAS_TF32=1 ./submit.sh solutions/cublas_ref.cu perf
#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {

constexpr int kSoftmaxThreads = 256;
constexpr size_t kMaxScores = size_t(64) << 20;  // floats in one chunk of S

void cublas_check(cublasStatus_t s, const char* what) {
    if (s != CUBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "cuBLAS error in %s: %d\n", what, static_cast<int>(s));
        std::exit(3);
    }
}

__device__ float block_reduce(float v, bool is_max) {
    __shared__ float partial[kSoftmaxThreads / 32];
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    for (int o = 16; o > 0; o /= 2) {
        const float other = __shfl_xor_sync(0xffffffff, v, o);
        v = is_max ? fmaxf(v, other) : v + other;
    }
    if (lane == 0) partial[warp] = v;
    __syncthreads();
    v = lane < kSoftmaxThreads / 32 ? partial[lane] : (is_max ? -INFINITY : 0.f);
    for (int o = 16; o > 0; o /= 2) {
        const float other = __shfl_xor_sync(0xffffffff, v, o);
        v = is_max ? fmaxf(v, other) : v + other;
    }
    __syncthreads();  // partial is reused by the next call
    return v;
}

// One block per row of S (N columns): subtract the row max, exponentiate, normalize, in place.
__global__ void softmax_rows(float* S, int N) {
    float* row = S + size_t(blockIdx.x) * N;
    float mx = -INFINITY;
    for (int j = threadIdx.x; j < N; j += blockDim.x) mx = fmaxf(mx, row[j]);
    mx = block_reduce(mx, true);
    float sum = 0.f;
    for (int j = threadIdx.x; j < N; j += blockDim.x) {
        const float e = __expf(row[j] - mx);
        row[j] = e;
        sum += e;
    }
    sum = block_reduce(sum, false);
    const float inv = 1.f / sum;
    for (int j = threadIdx.x; j < N; j += blockDim.x) row[j] *= inv;
}

}  // namespace

// Q, K, V, output are device pointers
extern "C" void solve(const float* Q, const float* K, const float* V, float* output, int M, int N, int d) {
    static cublasHandle_t handle = [] {
        cublasHandle_t h;
        cublas_check(cublasCreate(&h), "cublasCreate");
        const char* tf32 = std::getenv("CUBLAS_TF32");
        if (tf32 && std::strcmp(tf32, "0") != 0) cublas_check(cublasSetMathMode(h, CUBLAS_TF32_TENSOR_OP_MATH), "TF32");
        return h;
    }();
    static float* S = nullptr;
    static size_t capacity = 0;

    const int rows = static_cast<int>(std::min<size_t>(M, std::max<size_t>(1, kMaxScores / N)));
    const size_t need = size_t(rows) * N;
    if (need > capacity) {
        cudaFree(S);
        cudaMalloc(&S, need * sizeof(float));
        capacity = need;
    }
    const float scale = 1.f / std::sqrt(static_cast<float>(d)), one = 1.f, zero = 0.f;
    for (int r0 = 0; r0 < M; r0 += rows) {
        const int mb = std::min(rows, M - r0);
        const float* q = Q + size_t(r0) * d;
        float* o = output + size_t(r0) * d;
        // cuBLAS is column-major; a row-major matrix is its transpose in column-major order.
        // Row-major S (mb x N) = Q K^T is column-major S^T (N x mb) = K Q^T: op(K) = T, op(Q) = N.
        cublas_check(cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, N, mb, d, &scale, K, d, q, d, &zero, S, N), "S = QK^T");
        softmax_rows<<<mb, kSoftmaxThreads>>>(S, N);
        // Row-major O (mb x d) = P V is column-major O^T (d x mb) = V^T P^T: both stored as needed, no transposes.
        cublas_check(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, d, mb, N, &one, V, d, S, N, &zero, o, d), "O = PV");
    }
}
