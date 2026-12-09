#include <cuda_runtime.h>
#include <cfloat>
#include <utility>
#include <cstdint>
#include <cstdio>

const int MAX_M = 10000;
const int MAX_E = 256;
const int THREADS_PER_BLOCK = 256;

__device__ float g_sums[MAX_M] = { 0.0f, };
__device__ float g_maxes[MAX_M] = { -FLT_MAX, };

__inline__ __device__ int float_to_ordered_int(float f_val) {
    int i = __float_as_int(f_val);
    return (i ^ ((i >> 31) & 0x7fffffff));
}

__inline__ __device__ float ordered_int_to_float(int i_val) {
    return __int_as_float(i_val ^ ((i_val >> 31) & 0x7fffffff));
}

__inline__ __device__ void warp_reduce_max_and_lane(float my_value, float& max, int& lane_id) {
    int my_int_value = float_to_ordered_int(my_value);
    max = ordered_int_to_float(__reduce_max_sync(0xffffffff, my_int_value));
    unsigned mask = __ballot_sync(0xffffffff, max == my_value);
    lane_id = __ffs(mask) - 1;
}

__inline__ __device__ float warp_reduce_sum(float my_value) {
    my_value += __shfl_xor_sync(0xffffffff, my_value, 16);  // 蝶形reduce
    my_value += __shfl_xor_sync(0xffffffff, my_value, 8);
    my_value += __shfl_xor_sync(0xffffffff, my_value, 4);
    my_value += __shfl_xor_sync(0xffffffff, my_value, 2);
    my_value += __shfl_xor_sync(0xffffffff, my_value, 1);
    return my_value;
}

__device__ __forceinline__ int load_int_from_shared(const int* generic_ptr) {
    // 1. 将通用指针转换为共享内存地址（32位）
    uint32_t shared_addr = static_cast<uint32_t>(__cvta_generic_to_shared(generic_ptr));
    
    int value;
    // 2. 此时 shared_addr 是32位整数，可以安全地使用 "r" 约束
    asm volatile("ld.shared.u32 %0, [%1];"
                 : "=r"(value)
                 : "r"(shared_addr)
                 : "memory");
    return value;
}

__device__ __forceinline__ float load_float_from_shared(const float* generic_ptr) {
    uint32_t shared_addr = static_cast<uint32_t>(__cvta_generic_to_shared(generic_ptr));
    float value;
    asm volatile("ld.shared.f32 %0, [%1];"
                 : "=f"(value)          // 浮点寄存器用 "=f"
                 : "r"(shared_addr)     // 32位共享地址
                 : "memory");
    return value;
}

template <typename T>
__device__ __forceinline__ void device_swap(T& a, T& b) {
    T tmp = a;
    a = b;
    b = tmp;
}

// TODO: optimize for the specified shape.
template <int STATIC_E = -1, int STATIC_M = -1, int STATIC_K = -1>
__global__ void topk_gating(const float* logits, float* topk_weights, int* topk_indices,
        int M, int E, int k) {
    extern __shared__ __align__(16) unsigned char smm[];
    float* s_maxes = (float*)smm;  // [THREADS_PER_BLOCK / 32][min(k, 32)]
    int* s_indices = (int*)(s_maxes + THREADS_PER_BLOCK / 32 * min(k, 32));  // [THREADS_PER_BLOCK / 32][min(k, 32)];
    int* s_sums = (int*)(s_indices + THREADS_PER_BLOCK / 32 * min(k, 32));  // [THREADS_PER_BLOCK / 32]

    // reduce in per warp, to produce topk elements and corresponding lane ids.
    int lane_id = (threadIdx.x % 32), warp_id = threadIdx.x / 32, max_lane_id;
    if (lane_id < min(k, 32)) {
        s_maxes[warp_id * min(k, 32) + lane_id] = -FLT_MAX;
    }
    float max, my_ballot_value;
    float my_value = threadIdx.x < E ? logits[blockIdx.x * E + threadIdx.x] : -FLT_MAX;
    warp_reduce_max_and_lane(my_value, max, max_lane_id);
    float my_sum = threadIdx.x < E ? exp(my_value - max) : 0.0f;
    my_sum = warp_reduce_sum(my_sum);
    bool promoted = false;
    if (max_lane_id == lane_id) {
	    printf("block=%d, warp=%d, max=%f, lane=%d, my_sum=%f\n", blockIdx.x, warp_id, max, lane_id, my_sum);
        s_maxes[warp_id * min(k, 32) + 0] = my_value;
        s_indices[warp_id * min(k, 32) + 0] = threadIdx.x;
        s_sums[warp_id] = my_sum;
        promoted = true;
    }
    for (int i = 1; i < min(k, 32); ++i) {
        my_ballot_value = (!promoted ? my_value : -FLT_MAX);
        warp_reduce_max_and_lane(my_ballot_value, max, max_lane_id);
        if (max_lane_id == lane_id) {
            s_maxes[warp_id * min(k, 32) + i] = my_value;  // [warp_id][i]
            s_indices[warp_id * min(k, 32) + i] = threadIdx.x;
            promoted = true;
        }
    }
    __syncthreads();

    // reduce in per block
    // first: pick every warp's i-th max value.
    // second: one by one: max out, next value up to select the next, output weights and indices at the mean time.
    my_value = lane_id * 32 + warp_id < E ? s_maxes[lane_id * min(k, 32) + warp_id] : -FLT_MAX;
    warp_reduce_max_and_lane(my_value, max, max_lane_id);
    // TODO(junhaozhang): 要跟最后一个换
    if (lane_id * 32 + warp_id < E && max_lane_id == lane_id) {
        device_swap(s_indices[lane_id * min(k, 32) + warp_id], s_indices[lane_id * min(k, 32) + 0]);
        device_swap(s_maxes[lane_id * min(k, 32) + warp_id], s_maxes[lane_id * min(k, 32) + 0]);
    }
    __syncthreads();

    float block_max = s_maxes[0], block_sum = 0.0f;
    if (warp_id == 0) {
        my_sum = lane_id < THREADS_PER_BLOCK / 32 ? s_sums[lane_id] * __expf(-block_max + my_value): 0.0f;
        block_sum = warp_reduce_sum(my_sum);
        if (threadIdx.x == 0) {
	    // printf("%d: %f, %f\n", blockIdx.x, block_max, block_sum);
            topk_indices[blockIdx.x * k + 0] = s_indices[0];  // [0][0]
            topk_weights[blockIdx.x * k + 0] = __fdividef(1.0, block_sum);
	}
    }

    for (int i = 1; i < k; ++i) {
        if (warp_id == 0) {
            if (lane_id + 1 < min(k, 32)) {
                int tmp_indice = s_indices[lane_id + 1];
                float tmp_value = s_maxes[lane_id + 1];
		__syncwarp();
                s_indices[lane_id] = tmp_indice;
                s_maxes[lane_id] = tmp_value;
            }
        }
        __syncthreads();

        my_value = lane_id * 32 + warp_id < E ? s_maxes[lane_id * min(k, 32) + warp_id] : -FLT_MAX;
        warp_reduce_max_and_lane(my_value, max, max_lane_id);
	// TODO(junhaozhang): 要跟最后一个换
        if (lane_id * 32 + warp_id < E && max_lane_id == lane_id) {
            device_swap(s_indices[lane_id * min(k, 32) + warp_id], s_indices[lane_id * min(k, 32) + 0]);
            device_swap(s_maxes[lane_id * min(k, 32) + warp_id], s_maxes[lane_id * min(k, 32) + 0]);
        }
        __syncthreads();

        if (threadIdx.x == 0) {
            topk_indices[blockIdx.x * k + i] = s_indices[0];
            topk_weights[blockIdx.x * k + i] = __fdividef(__expf(s_maxes[0] - block_max), block_sum);
        }
    }
}

// logits, topk_weights, topk_indices are device pointers
extern "C" void solve(const float* logits, float* topk_weights, int* topk_indices, int M, int E,
                      int k) {
    // 一个threadblock负责一个token的softmax
    topk_gating<<<M, THREADS_PER_BLOCK, (sizeof(float) + sizeof(int)) * THREADS_PER_BLOCK / 32 * min(k, 32) + sizeof(int) * THREADS_PER_BLOCK / 32>>>(logits, topk_weights, topk_indices, M, E, k);
}
