#include <cuda_runtime.h>
#include <cuda/atomic>

const int MAX_BINS = 1024;
const int N_INT4 = 4;

__device__ unsigned int g_done_blocks[MAX_BINS] = { 0, };
__device__ int g_histogram[MAX_BINS] = { 0,};

using device_atomic = cuda::atomic_ref<int, cuda::thread_scope_device>;

__inline__ __device__ void update_histogram(int idx, unsigned int s_bin, int* histogram) {
    device_atomic(g_histogram[idx]).fetch_add(s_bin, cuda::memory_order_release);
    if (atomicAdd(&g_done_blocks[idx], 1) == gridDim.x - 1) {  // the last block
        histogram[idx] = g_histogram[idx];
        g_done_blocks[idx] = 0;
        g_histogram[idx] = 0;
    }
}

__inline__ __device__ void warp_add(unsigned int* bins, int active, int key, int lane_id) {
    const unsigned peers = __match_any_sync(active, key);
    if (lane_id == __ffs(peers) - 1) {          // __ffs 从 1 开始数
        atomicAdd(&bins[key], __popc(peers));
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

    const int total_threads = blockDim.x * gridDim.x;
    const int n4 = N / 4;
    int lane_id = threadIdx.x % 32;
#pragma unroll
    for (int i = 0; i < N_INT4; ++i) {
        const int k = tid + i * total_threads;
        const unsigned active = __ballot_sync(0xffffffff, k < n4);
        if (k < n4) [[likely]] {
            int4 value = reinterpret_cast<const int4*>(input)[k];
            warp_add(s_bins, active, value.x, lane_id);
            warp_add(s_bins, active, value.y, lane_id);
            warp_add(s_bins, active, value.z, lane_id);
            warp_add(s_bins, active, value.w, lane_id);
        }
    }
    if (tid < N % 4) [[unlikely]] {
        atomicAdd(&s_bins[input[4 * n4 + tid]], 1);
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

// input, histogram are device pointers
extern "C" void solve(const int* input, int* histogram, int N, int num_bins) {
    const int num_threads = 1024;
    histogram_naive<<<(N + 4 * N_INT4 * num_threads - 1) / (num_threads * 4 * N_INT4), num_threads>>>(input, histogram, N, num_bins);
}
