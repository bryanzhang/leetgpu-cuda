#include <cuda_runtime.h>
#include <cooperative_groups.h>

namespace cg = cooperative_groups;

const int NUM_THREADS = 256;

__global__ void reduce_sum_tree_in_block(const float* input, float* output, int N) {
    __shared__ float tile_sums[NUM_THREADS];
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) [[likely]] {
        tile_sums[idx] = input[idx];
    }
    __syncthreads();
    
    // reduce in block
    auto upper = min(N, (blockIdx.x + 1) * blockDim.x);
    #pragma unroll
    for (int stride = 1; idx + stride < upper; stride *= 2) {
        auto mask = (stride * 2 - 1);
        if ((idx & mask) == 0) {
            tile_sums[idx] += tile_sums[idx + stride];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0 && blockIdx.x == 0) [[unlikely]] {
        *output = 0.0;
    }
    __threadfence();
    if (threadIdx.x == 0) {
        atomicAdd(output, tile_sums[0]);
	__threadfence();
    }
}

// input, output are device pointers
extern "C" void solve(const float* input, float* output, int N) {
    int num_threads = NUM_THREADS;
    int blocks = (N + num_threads - 1) / num_threads;
    reduce_sum_tree_in_block<<<blocks, num_threads>>>(input, output, N);
    cudaDeviceSynchronize();
}
