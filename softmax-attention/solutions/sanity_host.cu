// Harness self-check only, not a GPU solution: copies Q, K and V to the host and computes softmax(Q K^T / sqrt(d)) V
// there in double. It must pass every test; its timing is meaningless.
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <vector>

extern "C" void solve(const float* Q, const float* K, const float* V, float* output, int M, int N, int d) {
    std::vector<float> q(size_t(M) * d), k(size_t(N) * d), v(size_t(N) * d), out(size_t(M) * d);
    cudaMemcpy(q.data(), Q, q.size() * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(k.data(), K, k.size() * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(v.data(), V, v.size() * sizeof(float), cudaMemcpyDeviceToHost);
    std::vector<double> s(N), acc(d);
    const double scale = std::sqrt(double(d));
    for (int i = 0; i < M; ++i) {
        double mx = -INFINITY;
        for (int j = 0; j < N; ++j) {
            double dot = 0;
            for (int c = 0; c < d; ++c) dot += double(q[size_t(i) * d + c]) * k[size_t(j) * d + c];
            s[j] = dot / scale;
            mx = std::max(mx, s[j]);
        }
        double sum = 0;
        std::fill(acc.begin(), acc.end(), 0.0);
        for (int j = 0; j < N; ++j) {
            const double p = std::exp(s[j] - mx);
            sum += p;
            for (int c = 0; c < d; ++c) acc[c] += p * v[size_t(j) * d + c];
        }
        for (int c = 0; c < d; ++c) out[size_t(i) * d + c] = static_cast<float>(acc[c] / sum);
    }
    cudaMemcpy(output, out.data(), out.size() * sizeof(float), cudaMemcpyHostToDevice);
}
