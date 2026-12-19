#include <cuda_runtime.h>
#include <cfloat>
#include <cmath>
#include <cstdint>

const int NAIVE_THREADS_PER_BLOCK = 256;
const int NAIVE_WARPS_PER_BLOCK = NAIVE_THREADS_PER_BLOCK / 32;

// Maps a float to an int whose signed order matches the float order (NaN excluded): non-negative
// floats keep their bits; negative floats get their 31 low bits flipped, so a larger magnitude
// becomes a smaller int. The mapping is its own inverse.
__device__ __forceinline__ int float_to_ordered_int(float f) {
    int i = __float_as_int(f);
    return i ^ ((i >> 31) & 0x7fffffff);
}

__device__ __forceinline__ float ordered_int_to_float(int i) {
    return __int_as_float(i ^ ((i >> 31) & 0x7fffffff));
}

// __reduce_max_sync (sm_80+, a single REDUX instruction) only takes integers.
__inline__ __device__ float warp_reduce_max(float my_max) {
    return ordered_int_to_float(__reduce_max_sync(0xffffffff, float_to_ordered_int(my_max)));
}

__inline__ __device__ float warp_reduce_sum(float my_sum) {
    my_sum += __shfl_xor_sync(0xffffffff, my_sum, 16);
    my_sum += __shfl_xor_sync(0xffffffff, my_sum, 8);
    my_sum += __shfl_xor_sync(0xffffffff, my_sum, 4);
    my_sum += __shfl_xor_sync(0xffffffff, my_sum, 2);
    my_sum += __shfl_xor_sync(0xffffffff, my_sum, 1);
    return my_sum;
}

__forceinline__ __device__ int get_lane_id() {
    int lane_id;
    asm volatile("mov.s32 %0, %laneid;" : "=r"(lane_id));
    return lane_id;
}

__global__ void QK_sgemm_naive(const float* Q, const float* K, float* output, int M, int N, int d, float scale_factor) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= M || col >= N) {
        return;
    }

    float sum = 0.0f;
    for (int k = 0; k < d; ++k) {
        sum += Q[row * d + k] * K[col * d + k];  // K transposed.
    }
    output[row * N + col] = sum * scale_factor;
}

__global__ void SV_sgemm_naive(const float* S, const float* V, float* output, int M, int N, int d) {  // S stands for softmax matrix.
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= M || col >= d) {
        return;
    }

    float sum = 0.0f;
    for (int k = 0; k < N; ++k) {
        sum += S[row * N + k] * V[k * d + col];
    }
    output[row * d + col] = sum;
}

__global__ void softmax_kernel_for_perf(float* logits) {
    // 一个warp处理一行, perf一个wave内执行完
    int warp_id = threadIdx.x / 32, lane_id = get_lane_id();
    int row = blockIdx.x * NAIVE_WARPS_PER_BLOCK + warp_id;
    if (row >= 512) {
        return;
    }

    // reduce出max和sum.
    float4 vs[2];
    vs[0] = *(float4*)&logits[row * 256 + 4 * lane_id];
    vs[1] = *(float4*)&logits[row * 256 + 4 * lane_id + 128];
    // 只做一轮warp reduce，减少同步
    float max = ((float*)vs)[0];
    float sum = 1.0f;
#pragma unroll
    for (int i = 1; i < 8; ++i) {
        float x = ((float*)vs)[i];
        float m = fmaxf(max, x);
        sum = sum * __expf(max - m) + __expf(x - m);
        max = m;
    }
    float m = warp_reduce_max(max);
    sum = warp_reduce_sum(sum * __expf(max - m));
    float inv_sum = __fdividef(1.0f, sum);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float& x = ((float*)vs)[i];
        x = __expf(x - m) * inv_sum;
    }
    *(float4*)&logits[row * 256 + 4 * lane_id] = vs[0];
    *(float4*)&logits[row * 256 + 4 * lane_id + 128] = vs[1];
}

template <int STATIC_M = -1, int STATIC_N = -1>
__global__ void softmax_kernel(float* logits, int M, int N) {
    // 一个warp处理一行, perf一个wave内执行完
    const int MM = STATIC_M > 0 ? STATIC_M : M;
    const int NN = STATIC_N > 0 ? STATIC_N : N;
    int warp_id = threadIdx.x / 32, lane_id = get_lane_id();
    int row = blockIdx.x * NAIVE_WARPS_PER_BLOCK + warp_id;
    if (row >= MM) {
        return;
    }

    // reduce出max和sum.
    float sum = 0.0f, max = -FLT_MAX;
#pragma unroll
    for (int i = 0; i < (NN + 127) / 128; ++i) {
        float4 v;
        int tail = NN - 4 * lane_id - 4 * 32 * i;
        if ((MM == 512 && NN == 256) || ((NN & 0x3) == 0 && tail >= 4)) {
            v = *(float4*)&logits[row * NN + 4 * lane_id + 4 * 32 * i];
        } else {
            for (int j = 0; j < tail; ++j) {
                ((float*)&v)[j] = logits[row * NN + 4 * lane_id + 4 * 32 * i + j];
            }
            for (int j = (tail > 0 ? tail : 0); j < 4; ++j) {
                ((float*)&v)[j] = -FLT_MAX;
            }
        }


#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float my_value = ((float*)&v)[j] != -FLT_MAX ? ((float*)&v)[j] : -FLT_MAX;
            float local_max = warp_reduce_max(my_value);
            float old_max = max;
            max = fmaxf(max, local_max);
            sum *= (old_max != -FLT_MAX ? __expf(old_max - max) : 0.0f);
            float exp_val = my_value != -FLT_MAX ? __expf(my_value - max) : 0.0f;
            float local_sum = warp_reduce_sum(exp_val);
            sum += local_sum;
        }
    }
    float inv_sum = __fdividef(1.0f, sum);

#pragma unroll
    for (int i = 0; i < (NN + 127) / 128; ++i) {
        int tail = NN - 4 * lane_id - 4 * 32 * i;
        if ((MM == 512 && NN == 256) || ((NN & 0x3) == 0 && tail >= 4)) {
            float4 v;
            v = *(float4*)&logits[row * NN + 4 * lane_id + 4 * 32 * i];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float& value = ((float*)(&v))[j];
                value = __expf(value - max) * inv_sum;
            }
            *(float4*)&logits[row * NN + 4 * lane_id + 4 * 32 * i] = v;
        } else {
            for (int j = 0; j < tail; ++j) {
                float& value = logits[row * NN + 4 * lane_id + 4 * 32 * i + j];
                value = __expf(value - max) * inv_sum;
            }
        }
    }
}

void naive_solve(const float* Q, const float* K, const float* V, float* output, int M, int N, int d) {
    static float* d_C = nullptr;
    static size_t cap = 0;
    const size_t need = size_t(M) * N;
    if (need > cap) {
        cudaFree(d_C);
        cudaMalloc(&d_C, need * sizeof(float));
        cap = need;
    }

    float scale = 1.0f / sqrt(d);
    {
        dim3 block(16, 16);
        dim3 grid((N + 15) / 16, (M + 15) / 16);
        QK_sgemm_naive<<<grid, block>>>(Q, K, d_C, M, N, d, scale);
    }
    if (M == 512 && N == 256) {
        softmax_kernel_for_perf<<<(M + NAIVE_WARPS_PER_BLOCK - 1) / NAIVE_WARPS_PER_BLOCK, NAIVE_THREADS_PER_BLOCK>>>(d_C);
    } else {
        softmax_kernel<<<(M + NAIVE_WARPS_PER_BLOCK - 1) / NAIVE_WARPS_PER_BLOCK, NAIVE_THREADS_PER_BLOCK>>>(d_C, M, N);
    }
    {
        dim3 block(16, 16);
        dim3 grid((d + 15) / 16, (M + 15) / 16);
        SV_sgemm_naive<<<grid, block>>>(d_C, V, output, M, N, d);
    }
}

const int M_FOR_PERF = 512;
const int D_FOR_PERF = 128;
const int N_FOR_PERF = 256;

// 512 x 256 x 128 专用。一个 warp 负责 4 行，每个线程累加 4 x 4 个标量。
// QK 沿 d 分段，PV 沿 N 分段。两个阶段复用同一对缓冲区，分别流水线预取 K 和 V。
constexpr int WARPS = 2;
constexpr int TILE_M = 4 * WARPS;  // 每个 warp 计算 4 行，必须与 first 和 4x4 累加器一致。
constexpr int TILE_N = 128;
constexpr int STEP = 32;
constexpr int THREADS = 32 * WARPS;
constexpr int STAGE_WORDS = TILE_N * STEP;
static_assert(STEP == 32 && TILE_N == 128, "K swizzle and four columns per lane");
static_assert(TILE_N == D_FOR_PERF && N_FOR_PERF == 2 * TILE_N, "two score tiles per query");
static_assert(M_FOR_PERF % TILE_M == 0 && D_FOR_PERF % STEP == 0, "complete tiles");
constexpr int COPIES = STAGE_WORDS / (4 * THREADS);
static_assert(STAGE_WORDS % (4 * THREADS) == 0 && COPIES <= 16, "copies per thread and group");

__device__ __forceinline__ void copy16_async(float* dst, const float* src) {
    unsigned a = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(a), "l"(src) : "memory");
}

__device__ __forceinline__ void commit_copies() {
    asm volatile("cp.async.commit_group;" ::: "memory");
}

__device__ __forceinline__ void wait_copies() {
    asm volatile("cp.async.wait_group 0;" ::: "memory");
}

__device__ __forceinline__ float4 read4(const float* p) {
    return *reinterpret_cast<const float4*>(p);
}

// K 的每行有 STEP / 4 个 float4。相邻 8 个 lane 每隔 4 行取数，分别命中 8 组 bank。
__device__ __forceinline__ int k_offset(int row, int group) {
    return row * STEP + 4 * (group ^ ((row >> 2) & 7));
}

__device__ __forceinline__ void prefetch_k(float* dst, const float* K, int step, int tid) {
    constexpr int STEPS = D_FOR_PERF / STEP;
    const int base = (step / STEPS) * TILE_N * D_FOR_PERF + (step % STEPS) * STEP;
#pragma unroll
    for (int t = 0; t < COPIES; ++t) {
        const int u = tid + t * THREADS;
        const int row = u / (STEP / 4), group = u % (STEP / 4);
        copy16_async(dst + k_offset(row, group), K + base + row * D_FOR_PERF + 4 * group);
    }
    commit_copies();
}

__device__ __forceinline__ void prefetch_v(float* dst, const float* V, int step, int tid) {
#pragma unroll
    for (int t = 0; t < COPIES; ++t) {
        const int u = tid + t * THREADS;
        copy16_async(dst + 4 * u, V + step * STAGE_WORDS + 4 * u);
    }
    commit_copies();
}

// 一次外积：四个左操作数与四个右操作数分别复用四次。
__device__ __forceinline__ void outer4(float4 (&acc)[4], float a0, float a1, float a2, float a3,
                                       float4 b) {
    const float a[4] = {a0, a1, a2, a3};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        acc[i].x += a[i] * b.x;
        acc[i].y += a[i] * b.y;
        acc[i].z += a[i] * b.z;
        acc[i].w += a[i] * b.w;
    }
}

__device__ __forceinline__ float4 exp4(float4 x, float m) {
    return make_float4(__expf(x.x - m), __expf(x.y - m), __expf(x.z - m), __expf(x.w - m));
}

__device__ __forceinline__ float4 scale4(float4 x, float s) {
    return make_float4(x.x * s, x.y * s, x.z * s, x.w * s);
}

__device__ __forceinline__ float max4(float4 x) {
    return fmaxf(fmaxf(x.x, x.y), fmaxf(x.z, x.w));
}

__global__ void fused_softmax_attention(const float* Q, const float* K, const float* V, float* output) {
    __shared__ __align__(16) float q[TILE_M][D_FOR_PERF];
    __shared__ __align__(16) float p[TILE_M][N_FOR_PERF];
    // 每槽 16 KiB，QK 阶段视为 K[128][32]，PV 阶段视为 V[32][128]。
    __shared__ __align__(16) float kv[2][STAGE_WORDS];
    const int lane = threadIdx.x, warp = threadIdx.y;
    const int tid = 32 * warp + lane;
    const int block_row = blockIdx.x * TILE_M;
    const int first = 4 * warp;
    const float scale = rsqrtf(float(D_FOR_PERF));

    // 每个 warp 搬入自己的四个 query。K[0] 与 Q 使用独立的提交组。
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        copy16_async(&q[first + i][4 * lane], Q + (block_row + first + i) * D_FOR_PERF + 4 * lane);
    }
    commit_copies();
    prefetch_k(kv[0], K, 0, tid);
    constexpr int K_STEPS = D_FOR_PERF / STEP;
#pragma unroll 1
    for (int tile = 0; tile < N_FOR_PERF / TILE_N; ++tile) {
        // QK：每线程计算 4 个 query 与 4 个相邻 key 的 16 个分数。
        float4 scores[4] = {};
#pragma unroll 1
        for (int s = 0; s < K_STEPS; ++s) {
            const int step = tile * K_STEPS + s;
            // 当前槽已经就绪，另一槽的上一轮读取也在同步点前完成。
            wait_copies();
            __syncthreads();
            const int stage = step & 1;
            if (step + 1 < (N_FOR_PERF / TILE_N) * K_STEPS) {
                prefetch_k(kv[stage ^ 1], K, step + 1, tid);
            }
            const float* ksub = kv[stage];
#pragma unroll
            for (int u = 0; u < STEP / 4; ++u) {
                float4 a[4], b[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    a[i] = read4(&q[first + i][s * STEP + 4 * u]);
                    b[i] = read4(ksub + k_offset(4 * lane + i, u));
                }
                outer4(scores, a[0].x, a[1].x, a[2].x, a[3].x, make_float4(b[0].x, b[1].x, b[2].x, b[3].x));
                outer4(scores, a[0].y, a[1].y, a[2].y, a[3].y, make_float4(b[0].y, b[1].y, b[2].y, b[3].y));
                outer4(scores, a[0].z, a[1].z, a[2].z, a[3].z, make_float4(b[0].z, b[1].z, b[2].z, b[3].z));
                outer4(scores, a[0].w, a[1].w, a[2].w, a[3].w, make_float4(b[0].w, b[1].w, b[2].w, b[3].w));
            }
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float* dst = &p[first + i][tile * TILE_N + 4 * lane];
            *reinterpret_cast<float4*>(dst) = scale4(scores[i], scale);
        }
    }
    __syncthreads();
    // 覆盖 K 之前，所有 warp 都已读完 K。首块 V 的搬运与 softmax 重叠。
    prefetch_v(kv[0], V, 0, tid);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float* row = &p[first + i][4 * lane];
        float4 lo = read4(row), hi = read4(row + 128);
        float m = warp_reduce_max(fmaxf(max4(lo), max4(hi)));
        lo = exp4(lo, m);
        hi = exp4(hi, m);
        float z = warp_reduce_sum((lo.x + lo.y + lo.z + lo.w) + (hi.x + hi.y + hi.z + hi.w));
        float inv = __fdividef(1.0f, z);
        *reinterpret_cast<float4*>(row) = scale4(lo, inv);
        *reinterpret_cast<float4*>(row + 128) = scale4(hi, inv);
    }

    // PV：每线程独占 4 行和相邻 4 个输出列，V 按行搬运即可，无需转置。
    float4 out[4] = {};
#pragma unroll 1
    for (int s = 0; s < N_FOR_PERF / STEP; ++s) {
        // 各线程先等自己的拷贝，再同步整个 block，确保另一槽已读完、可以覆盖。
        wait_copies();
        __syncthreads();
        const int stage = s & 1;
        if (s + 1 < N_FOR_PERF / STEP) {
            prefetch_v(kv[stage ^ 1], V, s + 1, tid);
        }
        const float* vsub = kv[stage];
#pragma unroll
        for (int u = 0; u < STEP; u += 4) {
            float4 a[4], b[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                a[i] = read4(&p[first + i][s * STEP + u]);
                b[i] = read4(vsub + (u + i) * D_FOR_PERF + 4 * lane);
            }
            outer4(out, a[0].x, a[1].x, a[2].x, a[3].x, b[0]);
            outer4(out, a[0].y, a[1].y, a[2].y, a[3].y, b[1]);
            outer4(out, a[0].z, a[1].z, a[2].z, a[3].z, b[2]);
            outer4(out, a[0].w, a[1].w, a[2].w, a[3].w, b[3]);
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i)
        *reinterpret_cast<float4*>(output + (block_row + first + i) * D_FOR_PERF + 4 * lane) = out[i];
}

// Q, K, V, output are device pointers
extern "C" void solve(const float* Q, const float* K, const float* V, float* output, int M, int N,
                      int d) {
    // cp.async 与 float4 写回都需要 16 字节对齐。切片传入的非对齐指针走标量路径。
    const auto addresses = reinterpret_cast<std::uintptr_t>(Q) | reinterpret_cast<std::uintptr_t>(K)
                         | reinterpret_cast<std::uintptr_t>(V) | reinterpret_cast<std::uintptr_t>(output);
    if (M == M_FOR_PERF && N == N_FOR_PERF && d == D_FOR_PERF && (addresses & 15) == 0) {
        dim3 block(32, WARPS);
        fused_softmax_attention<<<M_FOR_PERF / TILE_M, block>>>(Q, K, V, output);
    } else {
        naive_solve(Q, K, V, output, M, N, d);
    }
}
