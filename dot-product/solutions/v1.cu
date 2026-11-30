#include <cuda_runtime.h>
#include <cooperative_groups.h>
namespace cg = cooperative_groups;

const int NUM_THREADS = 512;
const int LOAD_VS = 2;

__inline__ __device__ float warp_reduce_sum(float my_sum) {
    my_sum += __shfl_xor_sync(0xffffffff, my_sum, 16);
    my_sum += __shfl_xor_sync(0xffffffff, my_sum, 8);
    my_sum += __shfl_xor_sync(0xffffffff, my_sum, 4);
    my_sum += __shfl_xor_sync(0xffffffff, my_sum, 2);
    my_sum += __shfl_xor_sync(0xffffffff, my_sum, 1);
    return my_sum;
}

__device__ float g_partial[1024];
__device__ unsigned int g_done = 0;
__global__ void reduce_dotproduct(const float* A, const float* B, float* result, int N) {
    __shared__ float tile_sums1[NUM_THREADS / 32];

    // reduce when loading
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    float4* A4 = (float4*)A, *B4 = (float4*)B;
    float4 a4v[LOAD_VS], b4v[LOAD_VS];
#pragma unroll
    for (int i = 0; i < LOAD_VS; ++i) {  // load
        auto pos = idx + i * (N / (4 * LOAD_VS));
        a4v[i] = A4[pos];
        b4v[i] = B4[pos];
    }
    float my_sum = 0.0;  // calc
#pragma unroll
    for (int i = 0; i < LOAD_VS; ++i) {
        my_sum += a4v[i].x * b4v[i].x + a4v[i].y * b4v[i].y + a4v[i].z * b4v[i].z + a4v[i].w * b4v[i].w;
    }

    // reduce in every warp
    auto warp_id = (threadIdx.x / 32);
    auto lane_id = (threadIdx.x % 32);
    my_sum = warp_reduce_sum(my_sum);
    if (lane_id == 0) [[unlikely]] {
        tile_sums1[warp_id] = my_sum;
    }
    __syncthreads();
    
    __shared__ bool is_last;
    // reduce in the first warp
    if (warp_id == 0) [[unlikely]] {
        const auto WARP_COUNT = NUM_THREADS / 32;
        float sum = tile_sums1[lane_id];
        if constexpr (WARP_COUNT / 2 >= 16) {
            sum += __shfl_xor_sync(0xffffffff, sum, 16);
        }
        if constexpr (WARP_COUNT / 2 >= 8) {
            sum += __shfl_xor_sync(0xffffffff, sum, 8);
        }
        if constexpr (WARP_COUNT / 2 >= 4) {
            sum += __shfl_xor_sync(0xffffffff, sum, 4);
        }
        if constexpr (WARP_COUNT / 2 >= 2) {
            sum += __shfl_xor_sync(0xffffffff, sum, 2);
        }
        if constexpr (WARP_COUNT / 2 >= 1) {
            sum += __shfl_xor_sync(0xffffffff, sum, 1);
        }
        if (lane_id == 0) [[unlikely]] {
            g_partial[blockIdx.x] = sum;
	    __threadfence();
	    is_last = (atomicAdd(&g_done, 1) == gridDim.x - 1);
        }
    }

    // 2nd-stage reduction
    __syncthreads();
    if (is_last) {
	float sum = g_partial[(idx % NUM_THREADS)] + g_partial[(idx % NUM_THREADS) + NUM_THREADS];
	sum = warp_reduce_sum(sum);
        if (lane_id == 0) [[unlikely]] {
	    tile_sums1[warp_id] = sum;
	}
	__syncthreads();
	if (warp_id == 0) [[unlikely]] {
	    float sum = tile_sums1[lane_id];
	    sum += __shfl_xor_sync(0xffffffff, sum, 8);
	    sum += __shfl_xor_sync(0xffffffff, sum, 4);
	    sum += __shfl_xor_sync(0xffffffff, sum, 2);
	    sum += __shfl_xor_sync(0xffffffff, sum, 1);
            if (lane_id == 0) {
	        *result = sum;
		g_done = 0;
	    }
	}
    }
}

__global__ void reduce_dotproduct_naive(const float* A, const float* B, float* result, int N) {
    __shared__ float tile_sums[NUM_THREADS];
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    float a = (idx < N ? A[idx] : 0.0), b = (idx < N ? B[idx] : 0.0);
    tile_sums[threadIdx.x] = a * b;
    __syncthreads();
    
    // reduce in block
    #pragma unroll
    for (int stride = 1; stride < NUM_THREADS; stride *= 2) {
        auto mask = (stride * 2 - 1);
        if ((idx & mask) == 0) [[unlikely]] {
            tile_sums[threadIdx.x] += tile_sums[threadIdx.x + stride];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        atomicAdd(result, tile_sums[0]);
    }
}

// A, B, result are device pointers
extern "C" void solve(const float* A, const float* B, float* result, int N) {
    if (N != 4 * 1024 * 1024) {
        cudaMemsetAsync(result, 0, sizeof(float));
        int blocks = (N + NUM_THREADS - 1) / NUM_THREADS;
        reduce_dotproduct_naive<<<blocks, NUM_THREADS>>>(A, B, result, N);
    } else {
        int blocks = (N / (4 * LOAD_VS) + NUM_THREADS - 1) / NUM_THREADS;
        reduce_dotproduct<<<blocks, NUM_THREADS>>>(A, B, result, N);
    }
}
