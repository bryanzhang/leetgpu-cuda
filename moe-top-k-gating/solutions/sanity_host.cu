// Harness self-check only, not a GPU solution: copies the logits to the host and computes the top-k gating there
// (selection by value, equal logits by ascending index; softmax in double). It must pass every test; its timing is
// meaningless.
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <numeric>
#include <vector>

extern "C" void solve(const float* logits, float* topk_weights, int* topk_indices, int M, int E, int k) {
    std::vector<float> x(size_t(M) * E), w(size_t(M) * k);
    std::vector<int> idx(size_t(M) * k), order(E);
    cudaMemcpy(x.data(), logits, x.size() * sizeof(float), cudaMemcpyDeviceToHost);
    for (int m = 0; m < M; ++m) {
        const float* row = x.data() + size_t(m) * E;
        std::iota(order.begin(), order.end(), 0);
        std::partial_sort(order.begin(), order.begin() + k, order.end(),
                          [&](int a, int b) { return row[a] > row[b] || (row[a] == row[b] && a < b); });
        double sum = 0;
        for (int j = 0; j < k; ++j) sum += std::exp(double(row[order[j]]) - row[order[0]]);
        for (int j = 0; j < k; ++j) {
            idx[size_t(m) * k + j] = order[j];
            w[size_t(m) * k + j] = static_cast<float>(std::exp(double(row[order[j]]) - row[order[0]]) / sum);
        }
    }
    cudaMemcpy(topk_weights, w.data(), w.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(topk_indices, idx.data(), idx.size() * sizeof(int), cudaMemcpyHostToDevice);
}
