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

__global__ void softmax_attention(const float* Q, const float* K, const float* V, float* output, int M, int N, int d) {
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

const int THREADS_XY = 16;  // D_FOR_PERF必须被4 * THREADS_XY整除!
const int TILE_M = THREADS_XY * 4;  // 64, 必须是4 * THREADS_XY的倍数，且必须是WARPS_PER_THREADS的倍数.
const int TILE_N = THREADS_XY * 4;  // 64, 必须是4 * THREADS_XY的倍数, 且必须是32的倍数
const int TILE_D = THREADS_XY * 4;  // 64, 必须是4 * THREADS_XY的倍数.

const int THREADS_PER_BLOCK = THREADS_XY * THREADS_XY;
const int WARPS_PER_THREADS = THREADS_PER_BLOCK / 32;

__device__ __forceinline__ float max_float4(float4 v)
{
    return fmaxf(fmaxf(v.x, v.y),
                 fmaxf(v.z, v.w));
}

__device__ __forceinline__ void mul_scalar_float4(float4& f4, float factor) {
    f4.x *= factor;
    f4.y *= factor;
    f4.z *= factor;
    f4.w *= factor;
}

__device__ __forceinline__ float sum_expf_float4(float4 f4, float max_value) {
    return __expf(f4.x - max_value) + __expf(f4.y - max_value) + __expf(f4.z - max_value) + __expf(f4.w - max_value);
}

// 类似于Apex FMHA做法.
__global__ void fused_softmax_attention(const float* Q, const float* K, const float* V, float* output) {
    __shared__ float qsub[TILE_M][D_FOR_PERF];
    __shared__ float ksub[TILE_N][D_FOR_PERF];
    __shared__ float vsub[D_FOR_PERF][TILE_N];
    __shared__ float smsub[TILE_M][TILE_N];  // softmax sub matrix

    int tid = threadIdx.y * blockDim.x + threadIdx.x;
    int warp_id = tid / 32, lane_id = get_lane_id();

    // load qsub, 不转置.
#pragma unroll
    for (int i = 0; i < (D_FOR_PERF / (4 * THREADS_XY)); ++i) {
#pragma unroll
        for (int j = 0; j < TILE_M / THREADS_XY; ++j) {
            float4 f4 = *(float4*)&Q[(blockIdx.x + j * THREADS_XY + threadIdx.y) * D_FOR_PERF + i * 4 * THREADS_XY + 4 * threadIdx.x];
            *(float4*)&qsub[j * THREADS_XY + threadIdx.y][i * 4 * THREADS_XY + 4 * threadIdx.x] = f4;
            // TODO: reduce bank-conflicts.
            vsub[i * 4 * THREADS_XY + 4 * threadIdx.x][j * THREADS_XY + threadIdx.y] = f4.x;
            vsub[i * 4 * THREADS_XY + 4 * threadIdx.x][j * THREADS_XY + threadIdx.y] = f4.y;
            vsub[i * 4 * THREADS_XY + 4 * threadIdx.x][j * THREADS_XY + threadIdx.y] = f4.z;
            vsub[i * 4 * THREADS_XY + 4 * threadIdx.x][j * THREADS_XY + threadIdx.y] = f4.w;
        }
    }

// #pragma unroll
    for (int i = 0; i < N_FOR_PERF / TILE_N; ++i) {
        // TODO: cp.commit
        // load ksub，不转置; load vsub, 转置
#pragma unroll
        for (int j = 0; j < TILE_N / THREADS_XY; ++j) {
#pragma unroll
            for (int k = 0; k < TILE_D / (4 * THREADS_XY); ++k) {
                float4 f4 = *(float4*)&K[(i * TILE_N + j * THREADS_XY) * TILE_N + k * 4 * THREADS_XY + 4 * threadIdx.x];
                *(float4*)&ksub[j * THREADS_XY + threadIdx.y][k * 4 * THREADS_XY + 4 * threadIdx.x] = f4;
                f4 = *(float4*)&V[(i * TILE_N + j * THREADS_XY) * TILE_N + k * 4 * THREADS_XY + 4 * threadIdx.x];
                
            }
        }
        __syncthreads();

        // 计算logits
#pragma unroll
        for (int j = 0; j < TILE_M / (4 * THREADS_XY); ++j) {
#pragma unroll
            for (int k = 0; k < TILE_N / (4 * THREADS_XY); ++j) {
                float4 sums[4] = {};
#pragma unroll
                for (int m = 0; m < D_FOR_PERF / 4; ++m) {
                    float4 qstripe[4], kstripe[4];
#pragma unroll
                    for (int l = 0; l < 4; ++l) {
                        qstripe[l] = *(float4*)&qsub[j * 4 * THREADS_XY + 4 * threadIdx.y + l][4 * m];
                        // TODO: reduce bank-conflicts.
                        kstripe[l] = *(float4*)&ksub[k * 4 * THREADS_XY + 4 * threadIdx.x + l][4 * m];
                    }
#pragma unroll
                    for (int l = 0; l < 4; ++l) {
                        // NOTE: 查看ptx代码是否做了向量化乘法加速？
                        sums[l].x += qstripe[l].x * kstripe[0].x;  // [l][0]
                        sums[l].x += qstripe[l].y * kstripe[0].y;
                        sums[l].x += qstripe[l].z * kstripe[0].z;
                        sums[l].x += qstripe[l].w * kstripe[0].w;

                        sums[l].y += qstripe[l].x * kstripe[1].x;  // [l][1]
                        sums[l].y += qstripe[l].y * kstripe[1].y;
                        sums[l].y += qstripe[l].z * kstripe[1].z;
                        sums[l].y += qstripe[l].w * kstripe[1].w;

                        sums[l].z += qstripe[l].x * kstripe[2].x;  // [l][2]
                        sums[l].z += qstripe[l].y * kstripe[2].y;
                        sums[l].z += qstripe[l].z * kstripe[2].z;
                        sums[l].z += qstripe[l].w * kstripe[2].w;

                        sums[l].w += qstripe[l].x * kstripe[3].x;  // [l][3]
                        sums[l].w += qstripe[l].y * kstripe[3].y;
                        sums[l].w += qstripe[l].z * kstripe[3].z;
                        sums[l].w += qstripe[l].w * kstripe[3].w;
                    }
                }
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    *(float4*)&smsub[j * 4 * THREADS_XY + 4 * threadIdx.y + l][k * 4 * THREADS_XY + 4 * threadIdx.x] = sums[l];
                }
            }
        }
        __syncthreads();

        // standard softmax.
        // reduce出max和sum, 一个warp处理一行.
#pragma unroll
        for (int j = 0; j < M_FOR_PERF / WARPS_PER_THREADS; ++j) {
            float4 f4[2];
            f4[0] = *(float4*)&smsub[j * WARPS_PER_THREADS + warp_id][4 * lane_id];
            f4[1] = *(float4*)&smsub[j * WARPS_PER_THREADS + warp_id][128 + 4 * lane_id];
            float lane_max = fmaxf(max_float4(f4[0]), max_float4(f4[1]));
            float max = warp_reduce_max(lane_max);
            float lane_sum = sum_expf_float4(f4[0], max) + sum_expf_float4(f4[1], max);
            float inverse_sum = __fdividef(1.0f, warp_reduce_sum(lane_sum));
            mul_scalar_float4(f4[0], inverse_sum);
            mul_scalar_float4(f4[1], inverse_sum);
            *(float4*)&smsub[j * WARPS_PER_THREADS + warp_id][4 * lane_id] = f4[0];
            *(float4*)&smsub[j * WARPS_PER_THREADS + warp_id][128 + 4 * lane_id] = f4[1];
        }
        __syncthreads();

        // 分块计算softmax * vsub，并直接写入output.
#pragma unroll
        for (int j = 0; j < TILE_M / (4 * THREADS_XY); ++j) {
#pragma unroll
            for (int k = 0; k < TILE_D / (4 * THREADS_XY); ++k) {
                float4 sums[4] = {};
#pragma unroll
                for (int l = 0; l < TILE_N / 4; ++l) {
                    float4 smstripe[4], vstripe[4];
#pragma unroll
                    for (int m = 0; m < 4; ++m) {
                        smstripe[m] = *(float4*)&smsub[j * 4 * THREADS_XY + 4 * threadIdx.y][4 * m];
                        // TODO: reduce bank-conflicts.
                        vstripe[m] = *(float4*)&vsub[k * 4 * THREADS_XY + 4 * threadIdx.x][4 * m];
                    }

#pragma unroll
                    for (int m = 0; m < 4; ++m) {
                        sums[m].x += smstripe[0].x * vstripe[0].x;  // [m][0]
                        sums[m].x += smstripe[0].y * vstripe[0].y;
                        sums[m].x += smstripe[0].z * vstripe[0].z;
                        sums[m].x += smstripe[0].w * vstripe[0].w;

                        sums[m].y += smstripe[0].x * vstripe[1].x;  // [m][1]
                        sums[m].y += smstripe[0].y * vstripe[1].y;
                        sums[m].y += smstripe[0].z * vstripe[1].z;
                        sums[m].y += smstripe[0].w * vstripe[1].w;

                        sums[m].z += smstripe[0].x * vstripe[2].x;  // [m][2]
                        sums[m].z += smstripe[0].y * vstripe[2].y;
                        sums[m].z += smstripe[0].z * vstripe[2].z;
                        sums[m].z += smstripe[0].w * vstripe[2].w;

                        sums[m].w += smstripe[0].x * vstripe[3].x;  // [m][3]
                        sums[m].w += smstripe[0].y * vstripe[3].y;
                        sums[m].w += smstripe[0].z * vstripe[3].z;
                        sums[m].w += smstripe[0].w * vstripe[3].w;
                    }
                }

#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    *(float4*)&output[(blockIdx.x * TILE_M + j * 4 * THREADS_XY + 4 * threadIdx.y + l) * TILE_D + k * 4 * THREADS_XY + 4 * threadIdx.x] = sums[l];
                }
            }
        }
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
