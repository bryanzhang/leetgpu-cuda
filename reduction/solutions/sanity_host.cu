// Harness self-check only, not a GPU solution: copies the input to the host and sums it there.
// It must pass every functional test; its timing is meaningless.
#include <cuda_runtime.h>

#include <vector>

extern "C" void solve(const float* input, float* output, int N) {
    std::vector<float> h(N);
    cudaMemcpy(h.data(), input, N * sizeof(float), cudaMemcpyDeviceToHost);
    double s = 0.0;
    for (float x : h) s += x;
    float r = static_cast<float>(s);
    cudaMemcpy(output, &r, sizeof(float), cudaMemcpyHostToDevice);
}
