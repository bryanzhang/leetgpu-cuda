#include <cuda_runtime.h>

const int NUM_THREADS = 256;

__global__ void reduce_sum(const float* input, float* output, int N) {
    __shared__ float4 tile_sums[NUM_THREADS / 4];
    float* tile_sums1 = (float*)tile_sums;

    // reduce when loading
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    float4* input4 = (float4*)input;
    float4 v = input4[idx];
    // tile_sums[threadIdx.x] =v;
    tile_sums1[threadIdx.x] = v.x + v.y + v.z + v.w;
    __syncthreads();

    // reduce in warp
    if (threadIdx.x < 32) [[unlikely]] {
	float sum = 0.0f, v[NUM_THREADS / 32];
        #pragma unroll
        for (int i = 0; i < NUM_THREADS / 32; ++i) {  // interleave to reduce bank conflicts.
            v[i] = tile_sums1[threadIdx.x + i * 32];
        }
#pragma unroll
	for (int i = 0; i < NUM_THREADS / 32; ++i) {
	    sum += v[i];
	}
	tile_sums1[threadIdx.x] = sum;

        if (threadIdx.x == 0) [[unlikely]] {
	    float4 v[8];
	    float sum = 0.0f;
	    #pragma unroll
	    for (int i = 0; i < 8; ++i) {
	        v[i] = tile_sums[i];
	    }
#pragma unroll
	    for (int i = 0; i < 8; ++i) {
                sum += v[i].x + v[i].y + v[i].z + v[i].w;
	    }
            atomicAdd(output, sum);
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
