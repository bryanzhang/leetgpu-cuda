#include <cuda_runtime.h>
#include <cooperative_groups.h>

namespace cg = cooperative_groups;

const int NUM_THREADS = 256;

__global__ void reduce_sum(const float* input, float* output, int N) {
    __shared__ float4 tile_sums[NUM_THREADS];
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    float4* input4 = (float4*)input;
    tile_sums[threadIdx.x] = input4[idx];
    __syncthreads();

    // reduce in block
#pragma unroll
    for (int stride = 1; stride < NUM_THREADS; stride *= 2) {
        auto mask = (stride * 2 - 1);
	if ((idx & mask) == 0) [[unlikely]] {
	    tile_sums[threadIdx.x].x += tile_sums[threadIdx.x + stride].x;
            tile_sums[threadIdx.x].y += tile_sums[threadIdx.x + stride].y;
            tile_sums[threadIdx.x].z += tile_sums[threadIdx.x + stride].z;
            tile_sums[threadIdx.x].w += tile_sums[threadIdx.x + stride].w;
	}
	__syncthreads();
    }
    if (threadIdx.x == 0) {
	float4 v = tile_sums[0];
        atomicAdd(output, v.x + v.y + v.z + v.w);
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
    if ((N % 1024) != 0) {
        int blocks = (N + num_threads - 1) / num_threads;
        cudaMemsetAsync(output, 0, sizeof(float));
        reduce_sum_naive<<<blocks, num_threads>>>(input, output, N);
    } else {
	int blocks = (N / 4 + num_threads - 1) / num_threads;
	cudaMemsetAsync(output, 0, sizeof(float));
	reduce_sum<<<blocks, num_threads>>>(input, output, N);
    }
    // cudaDeviceSynchronize();
}
