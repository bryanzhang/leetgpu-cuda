// Local FP16 FlashAttention 2.8.3.post2 baseline for the FP32 challenge interface.
// Build with ./submit.sh solutions/v0-flashattention-lib.cu perf
// The official forward and Split-KV translation units are built by harness/flash_attention.sh.
// One batch, one head, non-causal, no dropout. No custom attention kernel or FP32 fallback.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cutlass/half.h>
#include "flash.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace fa_reference {
constexpr int width = 128;
constexpr int threads = 256;
using Params = FLASH_NAMESPACE::Flash_fwd_params;

void checked(cudaError_t result, const char* what) {
    if (result != cudaSuccess) {
        std::fprintf(stderr, "%s failed: %s\n", what, cudaGetErrorString(result));
        std::abort();
    }
}

// Match flash_api.cpp's no-dropout split heuristic for a single head with padded d=128.
// Each split spans whole K/V blocks. At M=512, N=256 on A100 this selects two splits.
int splits_for(int m, int n) {
    int device, sms;
    checked(cudaGetDevice(&device), "cudaGetDevice");
    checked(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device), "SM count");
    const int slots = 2 * sms, blocks = (m + 63) / 64, kv_blocks = (n + 127) / 128;
    if (blocks >= 0.8f * slots) return 1;
    const int limit = std::min({128, slots, kv_blocks});
    float scores[129] = {}, best = 0;
    int previous = -1;
    for (int s = 1; s <= limit; ++s) {
        const int chunk = (kv_blocks + s - 1) / s;
        if (chunk == previous) continue;
        previous = chunk;
        const float waves = float(blocks * s) / slots;
        scores[s] = waves / std::ceil(waves);
        best = std::max(best, scores[s]);
    }
    for (int s = 1; s <= limit; ++s)
        if (scores[s] >= 0.85f * best) return s;
    return 1;
}

// Cache only allocations and launch metadata. Every solve converts the current input values.
struct Workspace {
    Params p{};
    __half* data = nullptr;
    size_t capacity = 0;
    int input_d = 0;
    ~Workspace() { if (data) cudaFree(data); }

    void prepare(int m, int n, int d) {
        if (p.seqlen_q == m && p.seqlen_k == n && input_d == d) return;
        if (m <= 0 || n <= 0 || d <= 0 || d > width) {
            std::fprintf(stderr, "FlashAttention baseline needs M,N > 0 and 1 <= d <= 128\n");
            std::abort();
        }
        input_d = d;
        p = {};
        p.num_splits = splits_for(m, n);
        const size_t qsize = size_t(m) * width, ksize = size_t(n) * width;
        const size_t rows = (size_t(m) + 31) / 32 * 32;
        const size_t parts = p.num_splits > 1 ? p.num_splits : 0;
        const size_t bytes = (2 * qsize + 2 * ksize) * sizeof(__half)
                           + (rows + parts * (rows + qsize)) * sizeof(float);
        if (bytes > capacity) {
            if (data) checked(cudaFree(data), "free old workspace");
            checked(cudaMalloc(&data, bytes), "FlashAttention workspace");
            capacity = bytes;
        }
        p.q_ptr = data;
        p.k_ptr = data + qsize;
        p.v_ptr = data + qsize + ksize;
        p.o_ptr = data + qsize + 2 * ksize;
        float* lse = reinterpret_cast<float*>(data + 2 * (qsize + ksize));
        p.softmax_lse_ptr = lse;
        if (parts) {
            p.softmax_lseaccum_ptr = lse + rows;
            p.oaccum_ptr = lse + rows * (1 + parts);
        }
        p.b = p.h = p.h_k = p.h_h_k_ratio = 1;
        p.d = p.d_rounded = width;
        p.seqlen_q = m;
        p.seqlen_k = n;
        p.seqlen_q_rounded = (m + 127) / 128 * 128;
        p.seqlen_k_rounded = (n + 127) / 128 * 128;
        p.q_batch_stride = p.o_batch_stride = qsize;
        p.k_batch_stride = p.v_batch_stride = ksize;
        p.q_row_stride = p.k_row_stride = p.v_row_stride = p.o_row_stride = width;
        p.q_head_stride = p.k_head_stride = p.v_head_stride = p.o_head_stride = width;
        p.scale_softmax = 1.0f / std::sqrt(float(d)); // Use the original d even with zero padding.
        p.scale_softmax_log2 = p.scale_softmax * 1.4426950408889634f;
        p.p_dropout = p.rp_dropout = 1.0f; // The CUDA API stores the probability of keeping a value.
        p.p_dropout_in_uint8_t = 255;
        p.scale_softmax_rp_dropout = p.scale_softmax;
        p.window_size_left = p.window_size_right = -1;
        p.is_seqlens_k_cumulative = true;
    }
};

// The benchmark is single-device and uses the default stream.
Workspace& workspace() {
    static Workspace w;
    return w;
}

__global__ void pack_qkv(const float* q, const float* k, const float* v, __half* dst,
                         int m, int n, int d) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    int r = i / width;
    const int c = i % width;
    if (r >= m + 2 * n) return;
    const float* src = q;
    if (r >= m) {
        r -= m;
        src = k;
        if (r >= n) { r -= n; src = v; }
    }
    dst[i] = __float2half_rn(c < d ? src[r * d + c] : 0.0f);
}

__global__ void unpack_out(const __half* src, float* dst, int size, int d) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size) dst[i] = __half2float(src[(i / d) * width + i % d]);
}

// These three calls are separate so the benchmark can time just the official FP16 path.
void prepare(const float* q, const float* k, const float* v, int m, int n, int d) {
    auto& w = workspace();
    w.prepare(m, n, d);
    pack_qkv<<<((m + 2 * n) * width + threads - 1) / threads, threads>>>(q, k, v, w.data, m, n, d);
}

void forward() {
    Params& p = workspace().p;
    if (p.num_splits > 1)
        FLASH_NAMESPACE::run_mha_fwd_splitkv_dispatch<cutlass::half_t, width, false>(p, nullptr);
    else
        FLASH_NAMESPACE::run_mha_fwd_<cutlass::half_t, width, false>(p, nullptr);
}

void export_output(float* output) {
    const auto& w = workspace();
    const int count = w.p.seqlen_q * w.input_d;
    unpack_out<<<(count + threads - 1) / threads, threads>>>(
        static_cast<const __half*>(w.p.o_ptr), output, count, w.input_d);
}
} // namespace fa_reference

extern "C" void solve(const float* Q, const float* K, const float* V, float* output,
                      int M, int N, int d) {
    fa_reference::prepare(Q, K, V, M, N, d);
    fa_reference::forward();
    fa_reference::export_output(output);
}
