#include <cuda_runtime.h>
#include <cuda/atomic>

using device_atomic = cuda::atomic_ref<int, cuda::thread_scope_device>;

const int MAX_BINS = 1024;
const int N_FLOAT = 64;
const int THREADS_PER_BLOCK = 1024;
const int SPECIALIZED_N = 50000000;
const int SPECIALIZED_BINS = 256;

// for naive
__device__ unsigned int g_done_blocks[MAX_BINS] = { 0, };
__device__ int g_histogram[MAX_BINS] = { 0,};

// for specialized
__device__ int g_block_histogram[(SPECIALIZED_N + N_FLOAT * THREADS_PER_BLOCK - 1) /(N_FLOAT * THREADS_PER_BLOCK)][SPECIALIZED_BINS];

__inline__ __device__ void update_histogram(int idx, unsigned int s_bin, int* histogram) {
    device_atomic(g_histogram[idx]).fetch_add(s_bin, cuda::memory_order_release);
    if (atomicAdd(&g_done_blocks[idx], 1) == gridDim.x - 1) {  // the last block
        histogram[idx] = g_histogram[idx];
        g_done_blocks[idx] = 0;
        g_histogram[idx] = 0;
    }
}

__global__ void histogram_naive(const int* input, int* histogram, int N, int num_bins) {
    __shared__ unsigned int s_bins[MAX_BINS];
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (num_bins <= blockDim.x) {
        if (threadIdx.x < num_bins) {
            s_bins[threadIdx.x] = 0;
        }
    } else {
        int k = (num_bins + blockDim.x - 1) / blockDim.x;
        for (int i = 0; i < k; ++i) {
            int idx = threadIdx.x + i * blockDim.x;
            if (idx < num_bins) {
                s_bins[idx] = 0;
            }
        }
    }
    __syncthreads();
    
    if (tid < N) {
        int value = input[tid];
        atomicAdd(&s_bins[value], 1);
    }
    __syncthreads();

    if (num_bins <= blockDim.x) {
        if (threadIdx.x < num_bins) {
            update_histogram(threadIdx.x, s_bins[threadIdx.x], histogram);
        }
    } else {
        int k = (num_bins + blockDim.x - 1) / blockDim.x;
        for (int i = 0; i < k; ++i) {
            int idx = threadIdx.x + i * blockDim.x;
            if (idx < num_bins) {
                update_histogram(idx, s_bins[idx], histogram);
            }
        }
    }
}

__inline__ __device__ int warp_reduce_sum(int my_sum) {
    my_sum += __shfl_xor_sync(0xffffffff, my_sum, 16);
    my_sum += __shfl_xor_sync(0xffffffff, my_sum, 8);
    my_sum += __shfl_xor_sync(0xffffffff, my_sum, 4);
    my_sum += __shfl_xor_sync(0xffffffff, my_sum, 2);
    my_sum += __shfl_xor_sync(0xffffffff, my_sum, 1);
    return my_sum;
}

__global__ void histogram_specialized(const int* input, int* histogram) {
    uint32_t tl_histogram[SPECIALIZED_BINS] = {};  // TODO(junhaozhang): thread local, a little bit large
    __shared__ int s_histogram[THREADS_PER_BLOCK / 32][SPECIALIZED_BINS];  // shared per-warp
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    
    int warp_id = (threadIdx.x / 32), lane_id = (threadIdx.x % 32);
// #pragma unroll
    for (int i = 0; i < N_FLOAT; ++i) {
        int idx = N_FLOAT * blockIdx.x * blockDim.x + threadIdx.x + i * blockDim.x;
	if (idx < SPECIALIZED_N) {
            ++tl_histogram[input[idx]];
	}
    }

    // reduce in per warp.
// #pragma unroll
    for (int i = 0; i < SPECIALIZED_BINS; ++i) {
        int sum = warp_reduce_sum(tl_histogram[i]);
        if (lane_id == 0) {
            s_histogram[warp_id][i] = sum;
        }
    }
    __syncthreads();

    // reduce in per block.
    if (warp_id == 0) {
// #pragma unroll
        for (int i = 0; i < SPECIALIZED_BINS; ++i) {
            int my_sum = lane_id < THREADS_PER_BLOCK / 32 ? s_histogram[lane_id][i] : 0;
            int sum = warp_reduce_sum(my_sum);
            if (lane_id == 0) {
		update_histogram(i, (unsigned int)sum, histogram);
                // g_block_histogram[blockIdx.x][i] = sum;
            }
        }
    }
}

// input, histogram are device pointers
extern "C" void solve(const int* input, int* histogram, int N, int num_bins) {
    const int num_threads = THREADS_PER_BLOCK;
    if (N == SPECIALIZED_N && num_bins == SPECIALIZED_BINS) {
        histogram_specialized<<<(N + num_threads * N_FLOAT - 1) / (num_threads * N_FLOAT), num_threads>>>(input, histogram);
    } else {
        histogram_naive<<<(N + num_threads - 1) / num_threads, num_threads>>>(input, histogram, N, num_bins);
    }
}
