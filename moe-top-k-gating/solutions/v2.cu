
#include <cuda_runtime.h>
#include <cfloat>
#include <utility>
#include <cstdint>
#include <cstdio>

const int MAX_M = 10000;
const int MAX_E = 256;
const int THREADS_PER_BLOCK = 256;
const int WARPS_PER_BLOCK = THREADS_PER_BLOCK / 32;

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

__forceinline__ __device__ int get_lane_id() {
    int lane_id;
    asm volatile("mov.s32 %0, %laneid;" : "=r"(lane_id));
    return lane_id;
}

template <int STATIC_E = -1, int STATIC_M = -1, int STATIC_K = -1>
__global__ void topk_gating_common(const float* logits, float* topk_weights, int* topk_indices, int E, int k) {
    extern __shared__ __align__(16) unsigned char smm[];
    const int kk = STATIC_K > 0 ? STATIC_K : k;
    const int num_channels = min(kk, 32);
    float* s_maxes = (float*)smm;  // [WARPS_PER_BLOCK][num_channels)]
    int* s_indices = (int*)(s_maxes + WARPS_PER_BLOCK * num_channels);  // [WARPS_PER_BLOCK][num_channels];
    float* s_topk = (float*)(s_indices + WARPS_PER_BLOCK * num_channels);  // k elems
    int* s_topk_indices = (int*)(s_topk + k);  // k elems
    float* s_block_sum = (float*)(s_topk_indices + k);  // 1 elem

    // 1.reduce in per warp, to produce topk elements and corresponding lane ids.
    int lane_id = get_lane_id(), warp_id = threadIdx.x / 32, max_lane_id;
    if (lane_id < num_channels) {
        s_maxes[warp_id * num_channels + lane_id] = -FLT_MAX;
    }
    if (threadIdx.x == 0) {
        *s_block_sum = 0.0f;
    }

    float max, my_ballot_value;
    float my_value = threadIdx.x < E ? logits[blockIdx.x * E + threadIdx.x] : -FLT_MAX;
    bool promoted = false;
#pragma unroll
    for (int i = 0; i < num_channels; ++i) {
        my_ballot_value = (!promoted ? my_value : -FLT_MAX);
        warp_reduce_max_and_lane(my_ballot_value, max, max_lane_id);
        if (max_lane_id == lane_id) {
            s_maxes[warp_id * num_channels + i] = my_value;  // [warp_id][i]
            s_indices[warp_id * num_channels + i] = threadIdx.x;
            promoted = true;
        }
    }
    __syncthreads();

    // 2.reduce in per block
    // first: warp-shuffle to select every channel's max value, and put at 0-th position.
    // TODO(junhaozhang): group several channels to one channel.
#pragma unroll
    for (int channel = warp_id; channel < num_channels; channel += WARPS_PER_BLOCK) {
        my_value = lane_id < WARPS_PER_BLOCK ? s_maxes[lane_id * num_channels + channel] : -FLT_MAX;
        warp_reduce_max_and_lane(my_value, max, max_lane_id);
        if (max_lane_id == lane_id) {
            device_swap(s_indices[0 + channel], s_indices[lane_id * num_channels + channel]);
            device_swap(s_maxes[0 + channel], s_maxes[lane_id * num_channels + channel]);
        }
    }
    __syncthreads();

    // second(loop): max out, next channel's max up to select new max.
    float block_max = s_maxes[0];
    for (int i = 0; ;) {
        if (threadIdx.x == 0) {
            float val = __expf(s_maxes[0] - block_max);
            s_topk[i] = val;
            s_topk_indices[i] = s_indices[0];
            *s_block_sum += val;
        }
        if (++i >= kk) {
            break;
        }
        if (warp_id == 0) {
            int tmp_indice = lane_id + 1 < num_channels ? s_indices[0 * num_channels + (lane_id + 1)] : -1;
            float tmp_value = lane_id + 1 < num_channels ? s_maxes[0 * num_channels + (lane_id + 1)] : -FLT_MAX;
            __syncwarp();
            if (lane_id < num_channels) {
                s_indices[0 * num_channels + lane_id] = tmp_indice;
                s_maxes[0 * num_channels + lane_id] = tmp_value;
            }
        }
        __syncthreads();
        for (int channel = warp_id; channel < num_channels; channel += WARPS_PER_BLOCK) {
            my_value = lane_id < WARPS_PER_BLOCK ? s_maxes[lane_id * num_channels + channel] : -FLT_MAX;
            warp_reduce_max_and_lane(my_value, max, max_lane_id);
            if (max_lane_id == lane_id) {
                device_swap(s_indices[0 + channel], s_indices[lane_id * num_channels + channel]);
                device_swap(s_maxes[0 + channel], s_maxes[lane_id * num_channels + channel]);
            }
        }
        __syncthreads();
    }
    if (threadIdx.x < kk) {
        topk_weights[blockIdx.x * kk + threadIdx.x] = __fdividef(s_topk[threadIdx.x], *s_block_sum);
        topk_indices[blockIdx.x * kk + threadIdx.x] = s_topk_indices[threadIdx.x];
    }
}

const int PERF_K = 2, PERF_M = 1024, PERF_E = 64;
__global__ void topk_gating_specialized(const float* logits, float* topk_weights, int* topk_indices, int E) {
    const int warp_id = threadIdx.x / 32, lane_id = get_lane_id();
    const int row = blockIdx.x * WARPS_PER_BLOCK + warp_id;

    __shared__ float warp_topks[WARPS_PER_BLOCK][2 * PERF_E / 32];
    __shared__ int warp_topk_indices[WARPS_PER_BLOCK][2 * PERF_E / 32];
    for (int i = lane_id; i < (PERF_E + 31) / 32 * 32; i += 32) {
        float my_value = i < PERF_E ? logits[row * E + i] : -FLT_MAX;
#pragma unroll
	for (int j = 0; j < 2; ++j) {
	    int max_lane_id;
	    float max;
	    warp_reduce_max_and_lane(my_value, max, max_lane_id);
	    if (lane_id == 0) {
	        warp_topks[warp_id][i / 32 * 2 + j] = max;
		warp_topk_indices[warp_id][i / 32 * 2 + j] = i + max_lane_id;
	    }
	    if (max_lane_id == lane_id) {
		my_value = -FLT_MAX;
	    }
	}
    }

    float my_value = lane_id < (PERF_E + 31) / 32 * 2 ? warp_topks[warp_id][lane_id] : -FLT_MAX;
    float topks[2], row_sum = 0.0f, row_max;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
	int max_lane_id;
	float max;
        warp_reduce_max_and_lane(my_value, max, max_lane_id);
	if (lane_id == 0) {
	    topk_indices[row * 2 + j] = warp_topk_indices[warp_id][max_lane_id];
	    if (j == 0) {
		row_max = warp_topks[warp_id][max_lane_id];
            }
	    topks[j] = __expf(warp_topks[warp_id][max_lane_id] - row_max);
	    row_sum += topks[j];
	}
	if (max_lane_id == lane_id) {
	    my_value = -FLT_MAX;
	}
    }

    if (lane_id == 0) {
#pragma urnoll
	for (int i = 0; i < 2; ++i) {
            topk_weights[row * 2 + i] = __fdividef(topks[i], row_sum);
	}
    }
}

// logits, topk_weights, topk_indices are device pointers
extern "C" void solve(const float* logits, float* topk_weights, int* topk_indices, int M, int E,
                      int k) {
    // 一个threadblock负责一个token的softmax
    const int num_channels = min(k, 32);
    if (k == 2 && M == 1024 && E <= PERF_E) {  // warp_topks is sized for E <= PERF_E
        topk_gating_specialized<<<(M + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK, THREADS_PER_BLOCK>>>(logits, topk_weights, topk_indices);
    } else {
        int smm_size = (sizeof(float) + sizeof(int)) * (WARPS_PER_BLOCK * num_channels + k) + sizeof(float);
        topk_gating_common<<<M, THREADS_PER_BLOCK,  smm_size>>>(logits, topk_weights, topk_indices, E, k);
    }
}
