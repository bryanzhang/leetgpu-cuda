#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <cuda/pipeline>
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

// ==== 以下为可调优项目 ====
// NOTE(junhaozhang): 约束条件:
// 1.TILE_M * D_FOR_PERF最好是THREADS_PER_BLOCK*4的倍数以全block工作 (Q加载)
// 2.TILE_N * D_FOR_PERF最好是THREADS_PER_BLOCK*4的倍数以全block工作 (K加载)
// 3.TILE_M * TILE_N最好是THREADS_PER_BLOCK*4的倍数以全block工作 (Q*K计算)
// 4.TILE_D * N_FOR_PERF最好能被16*THREADS_PER_BLOCK整除以全block工作 (V加载)
// 5.TILE_M * TILE_D最好是THREADS_PER_BLOCK的倍数以全block工作 (P*V计算)
// 6.TILE_M必须是WARPS_PER_THREADS的倍数以满足softmax计算效率
// 7.M_FOR_PERF % TILE_M == 0
// 8.N_FOR_PERF % TILE_N == 0
// 9.D_FOR_PERF % TILE_D == 0
// 10.THREADS_PER_BLOCK % 32 == 0
// 11.TILE_D % 4 == 0
const int THREADS_PER_BLOCK = 64;
const int TILE_M = 16;
const int TILE_N = 64;
const int TILE_D = 16;
// ==========================

const int WARPS_PER_THREADS = THREADS_PER_BLOCK / 32;

// 当前实现支持的固定矩阵维度
static_assert(D_FOR_PERF == 128);
static_assert(N_FOR_PERF == 256);
// Block 参数
static_assert(THREADS_PER_BLOCK >= 32);
static_assert(THREADS_PER_BLOCK <= 1024);
static_assert(THREADS_PER_BLOCK % 32 == 0);
// Tile 参数
static_assert(TILE_M > 0 && TILE_N > 0 && TILE_D > 0);
static_assert(M_FOR_PERF % TILE_M == 0);
static_assert(N_FOR_PERF % TILE_N == 0);
static_assert(D_FOR_PERF % TILE_D == 0);
static_assert(TILE_D % 4 == 0);
// Softmax
static_assert(TILE_M % WARPS_PER_THREADS == 0);
// Q 加载
static_assert(
		    TILE_M * D_FOR_PERF % (4 * THREADS_PER_BLOCK) == 0);
// K 加载
static_assert(
		    TILE_N * D_FOR_PERF % (4 * THREADS_PER_BLOCK) == 0);
// Q × K
static_assert(
		    TILE_M * TILE_N % (4 * THREADS_PER_BLOCK) == 0);
// V 加载
static_assert(
		    TILE_D * N_FOR_PERF % (4 * THREADS_PER_BLOCK) == 0);
// P × V
static_assert(
		    TILE_M * TILE_D % THREADS_PER_BLOCK == 0);

// for swizzle
static_assert(TILE_D <= N_FOR_PERF / 4);

//TODO: dynamic shared memory supporting!
// 静态共享内存容量
constexpr int K_WORDS = 2 * TILE_N * D_FOR_PERF;
constexpr int V_WORDS = TILE_D * N_FOR_PERF;
constexpr int SMEM_BYTES = sizeof(float) * (
		    TILE_M * (D_FOR_PERF + N_FOR_PERF)
		        + (K_WORDS > V_WORDS ? K_WORDS : V_WORDS)
		);
static_assert(SMEM_BYTES <= 163 * 1024);
static_assert(SMEM_BYTES % 16 == 0);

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

// 类似于Apex FMHA做法.
__global__ void fused_softmax_attention(const float* Q, const float* K, const float* V, float* output) {
    extern __shared__ __align__(16) char dyn_sm[];
    const float SCALING_FACTOR = rsqrtf(float(D_FOR_PERF));
    using MatrixKSub = float[2][TILE_N][D_FOR_PERF];
    using MatrixVSub = float[TILE_D][N_FOR_PERF];
    using MatrixQSub = float[TILE_M][D_FOR_PERF];
    using MatrixSMSub = float[TILE_M][N_FOR_PERF];
    MatrixQSub& qsub = *reinterpret_cast<MatrixQSub*>(dyn_sm);
    char* kvbuf = dyn_sm + sizeof(MatrixQSub);
    MatrixKSub& ksub = *reinterpret_cast<MatrixKSub*>(kvbuf);
    MatrixVSub& vsub = *reinterpret_cast<MatrixVSub*>(kvbuf);
    MatrixSMSub& smsub = *reinterpret_cast<MatrixSMSub*>(kvbuf + sizeof(float) * (K_WORDS > V_WORDS ? K_WORDS : V_WORDS));  // softmax sub matrix

    unsigned int tid = threadIdx.x;
    int warp_id = tid / 32, lane_id = (tid % 32);

    auto pipe = cuda::make_pipeline();

    auto prefetch_qksub = [&](int i, int slot) {
        pipe.producer_acquire();
        if (i == 0) {  // load qsub, 不转置.
            // 使用grid-stride loop.TILE_M * D_FOR_PERF最好能被THREADS_PER_BLOCK * 4整除.
#pragma unroll
            for (int i = 0; i < TILE_M * D_FOR_PERF; i += THREADS_PER_BLOCK * 4) {
                int id_1d = 4 * tid + i;
	        int r = (id_1d / D_FOR_PERF), c = (id_1d % D_FOR_PERF);
		cuda::memcpy_async(
                    &qsub[r][c],
		    &Q[(blockIdx.x * TILE_M + r) * D_FOR_PERF + c],
		    cuda::aligned_size_t<16>(sizeof(float4)),
                    pipe
		);
            }
        }

        // load ksub，不转置
        // 使用grid-stride loop,能天然适配多个参数 (TILE_N * D_FOR_PERF被THREADS_PER_BLOCK * 4整除最好)
#pragma unroll
        for (int j = 0; j < TILE_N * D_FOR_PERF; j += THREADS_PER_BLOCK * 4) {
            int id_1d = 4 * tid + j;
            int r = (id_1d / D_FOR_PERF), c = (id_1d % D_FOR_PERF);
            cuda::memcpy_async(
                &ksub[slot][r][4 * xor_swizzle<D_FOR_PERF>(r, c / 4)],  // shared memroy
                &K[(i * TILE_N + r) * D_FOR_PERF + c],  // global memory
                cuda::aligned_size_t<16>(sizeof(float4)),
                pipe
            );
        }
        pipe.producer_commit();
    };

    // 流水线prologue: 第一次加载ksub
    int cur = 0;
    prefetch_qksub(0, cur);

// #pragma unroll
    for (int i = 0; i < N_FOR_PERF / TILE_N; ++i, cur ^= 1) {
	cuda::pipeline_consumer_wait_prior<0>(pipe);
	__syncthreads();
        if (i + 1 < N_FOR_PERF / TILE_N) {
            prefetch_qksub(i + 1, cur ^ 1);
        }

        // 计算logits
#pragma unroll
	for (int id_1d = tid; id_1d < (TILE_M / 4) * (TILE_N / 4); id_1d += THREADS_PER_BLOCK) {  // grid-stride loop,TILE_M * TILE_N最好能被THREADS_PER_BLOCK*4整除.
	    int r = 4 * (id_1d / (TILE_N / 4)), c = 4 * (id_1d % (TILE_N / 4));
            float4 sums[4] = {};
#pragma unroll
            for (int m = 0; m < D_FOR_PERF / 4; ++m) {
                float4 kstripe[4], qstripe[4];
#pragma unroll
      	        for (int n = 0; n < 4; ++n) {
                    qstripe[n] = *(float4*)&qsub[r + n][4 * m];
      		    int cc = c + n;
                    kstripe[n] = *(float4*)&ksub[cur][cc][4 * xor_swizzle<D_FOR_PERF>(cc, m)];
                }
#pragma unroll
		for (int n =0; n < 4; ++n) {
                    sums[n].x += qstripe[n].x * kstripe[0].x;
                    sums[n].y += qstripe[n].x * kstripe[1].x;
                    sums[n].z += qstripe[n].x * kstripe[2].x;
                    sums[n].w += qstripe[n].x * kstripe[3].x;
                    sums[n].x += qstripe[n].y * kstripe[0].y;
                    sums[n].y += qstripe[n].y * kstripe[1].y;
                    sums[n].z += qstripe[n].y * kstripe[2].y;
                    sums[n].w += qstripe[n].y * kstripe[3].y;
                    sums[n].x += qstripe[n].z * kstripe[0].z;
                    sums[n].y += qstripe[n].z * kstripe[1].z;
                    sums[n].z += qstripe[n].z * kstripe[2].z;
                    sums[n].w += qstripe[n].z * kstripe[3].z;
                    sums[n].x += qstripe[n].w * kstripe[0].w;
                    sums[n].y += qstripe[n].w * kstripe[1].w;
                    sums[n].z += qstripe[n].w * kstripe[2].w;
                    sums[n].w += qstripe[n].w * kstripe[3].w;
		}
            }
#pragma unroll
	    for (int m = 0; m < 4; ++m) {
		int row = r + m;
		int col = (i * TILE_N + c) ^ ((row & 1) << 4);
                smsub[row][col] = sums[m].x * SCALING_FACTOR;
                smsub[row][col + 1] = sums[m].y * SCALING_FACTOR;
                smsub[row][col + 2] = sums[m].z * SCALING_FACTOR;
                smsub[row][col + 3] = sums[m].w * SCALING_FACTOR;
	    }
	}
        pipe.consumer_release();
    }
    __syncthreads();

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

// #pragma unroll
    for (int i = 0; i < D_FOR_PERF / TILE_D; ++i) {
        // load tile v,转置
#pragma unroll
	for (int j = 0; j < N_FOR_PERF * TILE_D; j += 4 * THREADS_PER_BLOCK) {  // grid-stride loop, N_FOR_PERF * TILE_D最好能被4*THREADS_PER_BLOCK整除.
	    int id_1d = 4 * tid + j;
	    int r = (id_1d / TILE_D), c = (id_1d % TILE_D);
            float4 f4 = *(float4*)&V[r * D_FOR_PERF + i * TILE_D + c];
            int base = r ^ (c << 2) ^ c;
            vsub[c    ][base     ] = f4.x;
            vsub[c + 1][base ^  4] = f4.y;
            vsub[c + 2][base ^  8] = f4.z;
            vsub[c + 3][base ^ 12] = f4.w;
	}
        __syncthreads();

        // 分块计算softmax * vsub，并直接写入output.
#pragma unroll
	for (int j = 0; j < TILE_M * TILE_D; j += THREADS_PER_BLOCK) {  // grid-stride loop. TILE_M*TILE_D最好能整除THREADS_PER_BLOCK
	    int id_1d = tid + j;
	    int r = (id_1d / TILE_D), c = (id_1d % TILE_D);
	    float sum = {};
#pragma unroll
	    for (int l = 0; l  < N_FOR_PERF / 4; ++l) {
                float4 smstripe, vstripe;
                smstripe = *(float4*)&smsub[r][(4 * l) ^ ((r & 1) << 4)];
                vstripe = *(float4*)&vsub[c][4 * (l ^ c ^ (c >> 2))];
                sum += smstripe.x * vstripe.x;
                sum += smstripe.y * vstripe.y;
                sum += smstripe.z * vstripe.z;
                sum += smstripe.w * vstripe.w;
            }
            output[(blockIdx.x * TILE_M + r) * D_FOR_PERF + i * TILE_D + c] = sum;
	}
        __syncthreads();
    }
}

// Q, K, V, output are device pointers
extern "C" void solve(const float* Q, const float* K, const float* V, float* output, int M, int N,
                      int d) {
    if (M == M_FOR_PERF && N == N_FOR_PERF && d == D_FOR_PERF) {
        if (SMEM_BYTES > 48 * 1024) {
	    cudaError_t err = cudaFuncSetAttribute(
	        fused_softmax_attention,
	        cudaFuncAttributeMaxDynamicSharedMemorySize,
	        SMEM_BYTES
            );
	    if (err != cudaSuccess) {
	        naive_solve(Q, K, V, output, M, N, d);
	        return;
	    }
        }
        dim3 block(THREADS_PER_BLOCK);
        fused_softmax_attention<<<(M_FOR_PERF + TILE_M - 1) / TILE_M, block, SMEM_BYTES>>>(Q, K, V, output);
    } else {
        naive_solve(Q, K, V, output, M, N, d);
    }
}
