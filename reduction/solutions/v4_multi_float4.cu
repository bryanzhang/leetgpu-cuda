#include <cuda_runtime.h>

const int NUM_THREADS = 1024;
const int LOAD_VS = 16;

__inline__ __device__ float warp_reduce_sum(float my_sum) {
    my_sum += __shfl_xor_sync(0xffffffff, my_sum, 16);
    my_sum += __shfl_xor_sync(0xffffffff, my_sum, 8);
    my_sum += __shfl_xor_sync(0xffffffff, my_sum, 4);
    my_sum += __shfl_xor_sync(0xffffffff, my_sum, 2);
    my_sum += __shfl_xor_sync(0xffffffff, my_sum, 1);
    return my_sum;
}

__global__ void reduce_sum(const float* input, float* output, int N) {
    __shared__ float tile_sums1[NUM_THREADS / 32];

    // reduce when loading
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    float4* input4 = (float4*)input;
    float4 vs[LOAD_VS];
#pragma unroll
    for (int i = 0; i < LOAD_VS; ++i) {
        vs[i] = input4[idx + i * (N / (4 * LOAD_VS))];
    }
    float my_sum = 0.0;
#pragma unroll
    for (int i = 0; i < LOAD_VS; ++i) {
        my_sum += vs[i].x + vs[i].y + vs[i].z + vs[i].w;
    }

    // reduce in every warp
    auto warp_id = (threadIdx.x / 32);
    auto lane_id = (threadIdx.x % 32);
    my_sum = warp_reduce_sum(my_sum);
    if (lane_id == 0) [[unlikely]] {
        tile_sums1[warp_id] = my_sum;
    }
    __syncthreads();
    
    // reduce in the first warp
    if (warp_id == 0) {
        const auto WARP_COUNT = NUM_THREADS / 32;
	if (WARP_COUNT == 32 || lane_id < WARP_COUNT) {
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
	        atomicAdd(output, sum);
	    }
	}
    }
}

__global__ void reduce_sum_naive(const float* input, float* output, int N) {
    __shared__ float tile_sums[NUM_THREADS];
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    tile_sums[threadIdx.x] = (idx < N ? input[idx] : 0.0);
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
        atomicAdd(output, tile_sums[0]);
    }
}

// input, output are device pointers
extern "C" void solve(const float* input, float* output, int N) {
    int num_threads = NUM_THREADS;
    if ((N % (4 * LOAD_VS * NUM_THREADS)) != 0) {
        int blocks = (N + num_threads - 1) / num_threads;
        cudaMemsetAsync(output, 0, sizeof(float));
        reduce_sum_naive<<<blocks, num_threads>>>(input, output, N);
    } else {
	    int blocks = (N / (4 * LOAD_VS) + num_threads - 1) / num_threads;
	    cudaMemsetAsync(output, 0, sizeof(float));
	    reduce_sum<<<blocks, num_threads>>>(input, output, N);
    }
    // cudaDeviceSynchronize();
}
