// Harness self-check only, not a GPU solution: copies the matrix to the host and transposes it
// there. It must pass every functional test; its timing is meaningless.
#include <cuda_runtime.h>

#include <vector>

extern "C" void solve(const float* input, float* output, int rows, int cols) {
    const size_t n = static_cast<size_t>(rows) * cols;
    std::vector<float> a(n), t(n);
    cudaMemcpy(a.data(), input, n * sizeof(float), cudaMemcpyDeviceToHost);
    for (int i = 0; i < rows; ++i)
        for (int j = 0; j < cols; ++j) t[static_cast<size_t>(j) * rows + i] = a[static_cast<size_t>(i) * cols + j];
    cudaMemcpy(output, t.data(), n * sizeof(float), cudaMemcpyHostToDevice);
}
