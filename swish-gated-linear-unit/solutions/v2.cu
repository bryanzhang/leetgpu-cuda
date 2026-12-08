#include <cuda_runtime.h>

__global__ void swiglu_kernel(const float* input, float* output, int halfN) {
    auto idx = blockIdx.x * blockDim.x + threadIdx.x;
    auto n32 = halfN / 32;
    const float4* i4_left = (float4*)input;
    const float4* i4_right = (float4*)(input + halfN);
    float4* o4 = (float4*)output;
    
    if (idx < n32) {
        float4 x1[8], x2[8];

        // load, coalesce reads.
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            x1[i] = i4_left[i * n32 + idx];
            x2[i] = i4_right[i * n32 + idx];
        }

        // calc
        float4 res[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            res[i].x = __fdividef(x1[i].x, 1 + __expf(-x1[i].x)) * x2[i].x;
            res[i].y = __fdividef(x1[i].y, 1 + __expf(-x1[i].y)) * x2[i].y;
            res[i].z = __fdividef(x1[i].z, 1 + __expf(-x1[i].z)) * x2[i].z;
            res[i].w = __fdividef(x1[i].w, 1 + __expf(-x1[i].w)) * x2[i].w;
        }

        // store
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            o4[i * n32 + idx] = res[i];
        }
    } else {
        idx = idx + 31 * n32;  // -n32 + 32 * n32;
        if (idx < halfN) {
            auto x1 = input[idx], x2 = input[idx + halfN];
            output[idx] = x1 / (1 + __expf(-x1)) * x2;
        }
    }
}

__global__ void swiglu_kernel_naive(const float* input, float* output, int halfN) {
    auto idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < halfN) {
        auto x1 = input[idx], x2 = input[idx + halfN];
        output[idx] = x1 / (1 + __expf(-x1)) * x2;
    }
}
// input, output are device pointers
extern "C" void solve(const float* input, float* output, int N) {
    int halfN = N / 2;
    int threadsPerBlock = 256;
    if ((N % 2) != 0 || (halfN % 4) != 0) [[unlikely]] {
        int blocksPerGrid = (halfN + threadsPerBlock - 1) / threadsPerBlock;
        swiglu_kernel_naive<<<blocksPerGrid, threadsPerBlock>>>(input, output, halfN);
    } else {
        int n32 = halfN / 32;
        int blocksPerGrid = (n32 + (halfN % 32) + threadsPerBlock - 1) / threadsPerBlock;
        swiglu_kernel<<<blocksPerGrid, threadsPerBlock>>>(input, output, halfN);
    }
    cudaDeviceSynchronize();
}
