#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cfloat>
#include <cmath>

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

// TODO: 尝试改为8(y)*16(x),增加block数.
const int THREADS_XY = 16;  // D_FOR_PERF必须被4 * THREADS_XY整除!
const int TILE_M = THREADS_XY;  // 必须是THREADS_XY的倍数，且必须是WARPS_PER_THREADS的倍数.
const int TILE_N = THREADS_XY;  // 必须是THREADS_XY的倍数, 且必须是32的倍数
const int TILE_D = THREADS_XY;  // 必须是THREADS_XY的倍数.

const int THREADS_PER_BLOCK = THREADS_XY * THREADS_XY;
const int WARPS_PER_THREADS = THREADS_PER_BLOCK / 32;  // 需要被

__device__ __forceinline__ float max_float4(float4 v)
{
    return fmaxf(fmaxf(v.x, v.y),
                 fmaxf(v.z, v.w));
}

__device__ __forceinline__ void mul_scalar_float4(float4& f4, float max, float factor) {
    f4.x = __expf(f4.x - max) * factor;
    f4.y = __expf(f4.y - max) * factor;
    f4.z = __expf(f4.z - max) * factor;
    f4.w = __expf(f4.w - max) * factor;
}

__device__ __forceinline__ float sum_expf_float4(float4 f4, float max_value) {
    return __expf(f4.x - max_value) + __expf(f4.y - max_value) + __expf(f4.z - max_value) + __expf(f4.w - max_value);
}

template <int COLS>
__device__ __forceinline__ int xor_swizzle(int r, int c) {
    if (COLS < 32) {
        return (c ^ (r & 7));
    } else {
        return (((c >> 5) << 5) | ((c & 31) ^ (r & 31)));
    }
}

// sm_80+，Q/K 的每次搬运都是 16 字节对齐的 float4。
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

__global__ void fused_softmax_attention(const float* Q, const float* K, const float* V, float* output) {
    const float SCALING_FACTOR = rsqrtf(float(D_FOR_PERF));
    using MatrixKSub = float[TILE_N][D_FOR_PERF];
    using MatrixVSub = float[TILE_D][N_FOR_PERF];
    static_assert(TILE_M == 16 && TILE_D == 16 && TILE_N == 16 && THREADS_XY == 16
                  && D_FOR_PERF == 128 && N_FOR_PERF == 256, "tile geometry");
    constexpr int K_WORDS = TILE_N * D_FOR_PERF;
    constexpr int V_WORDS = TILE_D * N_FOR_PERF;
    static_assert(2 * K_WORDS == V_WORDS, "two K tiles fit in one V tile");
    __shared__ __align__(16) float kvbuf[V_WORDS];
    __shared__ __align__(16) float qsub[TILE_M][D_FOR_PERF];
    __shared__ float smsub[TILE_M][N_FOR_PERF];  // softmax sub matrix

    unsigned int tid = threadIdx.y * blockDim.x + threadIdx.x;
    int warp_id = tid / 32, lane_id = (tid % 32);

    // 每个线程搬运两个 float4。一个 V tile 的空间正好放下两个 K tile。
    const int x = threadIdx.x, y = threadIdx.y;
    auto prefetch_k = [&](int tile, int stage) {
#pragma unroll
        for (int t = 0; t < 2; ++t) {
            int c = x + t * THREADS_XY;
            copy16_async(kvbuf + stage * K_WORDS + y * D_FOR_PERF
                           + 4 * xor_swizzle<D_FOR_PERF>(y, c),
                           K + (tile*TILE_N + y)*D_FOR_PERF + 4*c);
        }
        commit_copies();
    };
#pragma unroll
    for (int t = 0; t < 2; ++t) {
        int c = x + t * THREADS_XY;
        copy16_async(&qsub[y][4*c], Q + (blockIdx.x*TILE_M + y)*D_FOR_PERF + 4*c);
    }
    // Q 和 K[0] 在第一次 commit 时一起提交。
    prefetch_k(0, 0);
#pragma unroll 1
    for (int i = 0; i < N_FOR_PERF / TILE_N; ++i) {
        // 先等本线程的异步拷贝，再等整个 block 完成上一次读取。
        // 此时另一半缓冲区可以安全地写入 K[i+1]。
        wait_copies();
        __syncthreads();
        const int stage = i & 1;
        if (i + 1 < N_FOR_PERF / TILE_N) prefetch_k(i + 1, stage ^ 1);
        MatrixKSub& ksub = *reinterpret_cast<MatrixKSub*>(kvbuf + stage * K_WORDS);
        // 计算logits
#pragma unroll
        for (int j = 0; j < TILE_M / THREADS_XY; ++j) {
#pragma unroll
            for (int k = 0; k < TILE_N / THREADS_XY; ++k) {
                float sum = 0.0f;
#pragma unroll
                for (int m = 0; m < D_FOR_PERF / 4; ++m) {
                    float4 qstripe, kstripe;
                    qstripe = *(float4*)&qsub[j * THREADS_XY + threadIdx.y][4 * m];
		    int r = k * THREADS_XY + threadIdx.x;
		    kstripe = *(float4*)&ksub[r][4 * xor_swizzle<D_FOR_PERF>(r, m)];
                    // NOTE: 查看ptx代码是否做了向量化乘法加速？
                    sum += qstripe.x * kstripe.x; 
                    sum += qstripe.y * kstripe.y;
                    sum += qstripe.z * kstripe.z;
                    sum += qstripe.w * kstripe.w;
                }
		int r = j * THREADS_XY + threadIdx.y; 
                int c = i * TILE_N + k * THREADS_XY + threadIdx.x;
		// smsub[r][c] = sum * SCALING_FACTOR;
		smsub[r][c ^ ((r & 1) << 4)] = sum * SCALING_FACTOR;
            }
        }
    }
    __syncthreads();
    // 每四个相邻线程读一行的 16 列。全 block 每轮覆盖 64 行，四轮读完。
    const int vc = tid & 3;
    const int vr = tid >> 2;
    auto load_v = [&](int tile, int t) {
        return *reinterpret_cast<const float4*>(V + (vr + 64*t)*D_FOR_PERF + tile*TILE_D + 4*vc);
    };
    // standard softmax.
    // reduce出max和sum, 一个warp处理一行.
#pragma unroll
    for (int j = 0; j < TILE_M / WARPS_PER_THREADS; ++j) {
        float4 f4[2];
        f4[0] = *(float4*)&smsub[j * WARPS_PER_THREADS + warp_id][4 * lane_id];
        f4[1] = *(float4*)&smsub[j * WARPS_PER_THREADS + warp_id][128 + 4 * lane_id];
        float lane_max = fmaxf(max_float4(f4[0]), max_float4(f4[1]));
        float max = warp_reduce_max(lane_max);
        float lane_sum = sum_expf_float4(f4[0], max) + sum_expf_float4(f4[1], max);
        float inverse_sum = __fdividef(1.0f, warp_reduce_sum(lane_sum));
        mul_scalar_float4(f4[0], max, inverse_sum);
        mul_scalar_float4(f4[1], max, inverse_sum);
        *(float4*)&smsub[j * WARPS_PER_THREADS + warp_id][4 * lane_id] = f4[0];
        *(float4*)&smsub[j * WARPS_PER_THREADS + warp_id][128 + 4 * lane_id] = f4[1];
    }
    __syncthreads();
    // QK 和 softmax 均已结束，V 复用整块 kvbuf。
    MatrixVSub& vsub = *reinterpret_cast<MatrixVSub*>(kvbuf);
#pragma unroll 1
    for (int i = 0; i < D_FOR_PERF / TILE_D; ++i) {
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            int row = vr + 64*t;
            float4 f = load_v(i,t);
            int base = row ^ (vc << 4) ^ (vc << 2);
            vsub[4*vc    ][base     ] = f.x;
            vsub[4*vc + 1][base ^  4] = f.y;
            vsub[4*vc + 2][base ^  8] = f.z;
            vsub[4*vc + 3][base ^ 12] = f.w;
        }
        __syncthreads();
        // 分块计算softmax * vsub，并直接写入output.
#pragma unroll
        for (int j = 0; j < TILE_M / THREADS_XY; ++j) {
#pragma unroll
            for (int k = 0; k < TILE_D / THREADS_XY; ++k) {
		float sum = 0.0f;
#pragma unroll
                for (int l = 0; l < N_FOR_PERF / 4; ++l) {
                    float4 smstripe, vstripe;
		    int r = j * THREADS_XY + threadIdx.y;
		    smstripe = *(float4*)&smsub[r][(4 * l) ^ ((r & 1) << 4)];
		    int rr = k * THREADS_XY + threadIdx.x;
		    vstripe = *(float4*)&vsub[rr][4 * (l ^ rr ^ (rr >> 2))];
                    sum += smstripe.x * vstripe.x;
                    sum += smstripe.y * vstripe.y;
                    sum += smstripe.z * vstripe.z;
                    sum += smstripe.w * vstripe.w;
                }
                output[(blockIdx.x * TILE_M + j * THREADS_XY + threadIdx.y) * D_FOR_PERF + i * TILE_D + k * THREADS_XY + threadIdx.x] = sum;
            }
        }
        __syncthreads();
    }
}

// Q, K, V, output are device pointers
extern "C" void solve(const float* Q, const float* K, const float* V, float* output, int M, int N,
                      int d) {
    if (M == M_FOR_PERF && N == N_FOR_PERF && d == D_FOR_PERF) {
        dim3 block(THREADS_XY, THREADS_XY);
        fused_softmax_attention<<<(M_FOR_PERF + TILE_M - 1) / TILE_M, block>>>(Q, K, V, output);
    } else {
        naive_solve(Q, K, V, output, M, N, d);
    }
}
