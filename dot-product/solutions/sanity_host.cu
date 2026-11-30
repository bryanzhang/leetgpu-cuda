// Harness self-check only, not a GPU solution: copies A and B to the host and computes the
// dot product there in double precision. It must pass every functional test; its timing is
// meaningless.
#include <cuda_runtime.h>

#include <vector>

extern "C" void solve(const float* A, const float* B, float* result, int N) {
    std::vector<float> a(N), b(N);
    cudaMemcpy(a.data(), A, N * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(b.data(), B, N * sizeof(float), cudaMemcpyDeviceToHost);
    double s = 0.0;
    for (int i = 0; i < N; ++i) s += static_cast<double>(a[i]) * b[i];
    float r = static_cast<float>(s);
    cudaMemcpy(result, &r, sizeof(float), cudaMemcpyHostToDevice);
}
