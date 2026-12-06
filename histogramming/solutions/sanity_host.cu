// Harness self-check only, not a GPU solution: copies the input to the host and counts it there.
// It must pass every test; its timing is meaningless.
#include <cuda_runtime.h>

#include <vector>

extern "C" void solve(const int* input, int* histogram, int N, int num_bins) {
    std::vector<int> a(N), h(num_bins, 0);
    cudaMemcpy(a.data(), input, N * sizeof(int), cudaMemcpyDeviceToHost);
    for (int v : a)
        if (v >= 0 && v < num_bins) ++h[v];
    cudaMemcpy(histogram, h.data(), num_bins * sizeof(int), cudaMemcpyHostToDevice);
}
