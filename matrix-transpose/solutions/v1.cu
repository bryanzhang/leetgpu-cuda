#include <cuda_runtime.h>
#include <cstdio>

const int STRIDE_XY = 2;
const int THREADS_XY = 16;

const int TILE_XY = STRIDE_XY * THREADS_XY;

__global__ void matrix_transpose_kernel(const float* input, float* output, int rows, int cols) {
    __shared__ float tile[TILE_XY][TILE_XY + 2];  // padding to reduce bank conflicts.
    int row_block_start = blockIdx.y * TILE_XY;
    int col_block_start = blockIdx.x * TILE_XY;

    int rows_remaining = rows - row_block_start, cols_remaining = cols - col_block_start;
    if (rows_remaining < TILE_XY  || cols_remaining < TILE_XY) [[unlikely]] {
#pragma unroll
        for (int i = 0; i < min((rows_remaining - threadIdx.y + THREADS_XY - 1) / THREADS_XY, STRIDE_XY); ++i) {
#pragma unroll
            for (int j = 0; j < min((cols_remaining - threadIdx.x + THREADS_XY - 1) / THREADS_XY, STRIDE_XY); ++j) {
                auto c = threadIdx.x + j * THREADS_XY;
                auto r = threadIdx.y + i * THREADS_XY;
                tile[c][r] = input[(row_block_start + r) * cols + (col_block_start + c)];
            }
        }
        __syncthreads();

        #pragma unroll
        for (int i = 0; i < min((cols_remaining - threadIdx.y + THREADS_XY - 1) / THREADS_XY, STRIDE_XY); ++i) {
#pragma unroll
            for (int j = 0; j < min((rows_remaining - threadIdx.x + THREADS_XY - 1) / THREADS_XY, STRIDE_XY); ++j) {
                auto c = threadIdx.x + j * THREADS_XY;
                auto r = threadIdx.y + i * THREADS_XY;
                output[(col_block_start + r) * rows + (row_block_start + c)] = tile[r][c];
            }
        }
    } else {
#pragma unroll
        for (int i = 0; i < STRIDE_XY; ++i) {
#pragma unroll
            for (int j = 0; j < STRIDE_XY; ++j) {
                auto c = threadIdx.x + j * THREADS_XY;
                auto r = threadIdx.y + i * THREADS_XY;
                tile[c][r] = input[(row_block_start + r) * cols + (col_block_start + c)];
            }
        }
        __syncthreads();

#pragma unroll
        for (int i = 0; i < STRIDE_XY; ++i) {
#pragma unroll
            for (int j = 0; j < STRIDE_XY; ++j) {
                auto c = threadIdx.x + j * THREADS_XY;
                auto r = threadIdx.y + i * THREADS_XY;
                output[(col_block_start + r) * rows + (row_block_start + c)] = tile[r][c];
            }
        }
    }
}

// input, output are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(const float* input, float* output, int rows, int cols) {
    dim3 threadsPerBlock(THREADS_XY, THREADS_XY);
    dim3 blocksPerGrid((cols + TILE_XY - 1) / TILE_XY,
                       (rows + TILE_XY - 1) / TILE_XY);

    matrix_transpose_kernel<<<blocksPerGrid, threadsPerBlock>>>(input, output, rows, cols);
    // cudaDeviceSynchronize();
}
