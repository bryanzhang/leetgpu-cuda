# Swish-Gated Linear Unit

My solutions to the LeetGPU [Swish-Gated Linear Unit](https://leetgpu.com/challenges/swish-gated-linear-unit)
challenge, from 2026-11-27. Unlike the other directories, this one has no local judge: I solved it
directly on LeetGPU before I started building them. `solutions/` holds the versions I submitted,
unchanged, and the times below are what LeetGPU reported on an A100 80GB.

## The challenge

Taken from the challenge definition (`challenges/easy/54_swiglu/challenge.py` in
[AlphaGPU/leetgpu-challenges](https://github.com/AlphaGPU/leetgpu-challenges)):

- Signature `extern "C" void solve(const float* input, float* output, int N)`, N even. With
  `x1 = input[0, N/2)` and `x2 = input[N/2, N)`, `output[i] = SiLU(x1[i]) * x2[i]`, where
  `SiLU(x) = x * sigmoid(x)`.
- Every element must pass `torch.allclose` with atol 1e-4 and rtol 1e-5.
- The 6 functional tests: N = 2, 42 (all zeros), 6 (negative values), 4 (mixed signs), 1,024 (uniform
  in [-100, 100]) and 2,048 (uniform in [-50, 50]).
- Performance test: N = 100,000, uniform in [-100, 100]. That is 400 KB read and 200 KB written, which
  fits in L2 and takes about 0.3 us at an A100's peak bandwidth, so the time is mostly fixed overhead
  (launch, synchronization), not memory bandwidth.

## Versions

| Version | Change | Registers | LeetGPU | Percentile |
|---|---|---|---|---|
| [v0](solutions/v0.cu) | One float per thread, 256 threads per block (196 blocks), IEEE division, `cudaDeviceSynchronize()` in `solve()` | not recorded | 0.05 ms | 2.2 |
| [v1](solutions/v1.cu) | 8 `float4` per thread with interleaved (coalesced) access, 256 threads per block (7 blocks), still IEEE division | 94 | 0.04 ms | 45.3 |
| [v2](solutions/v2.cu) | `__fdividef` instead of `/` | 64 | 0.04 ms | 13.6 |
| [v3](solutions/v3.cu) | Reuse `x2` instead of a separate `res` array; `cudaDeviceSynchronize()` commented out | 64 | 0.03 ms | 86.9 |

- v1 to v2: the registers dropped from 94 to 64 but the time did not change. With only 7 blocks for
  108 SMs, occupancy is not what limits this test.
- v2 to v3 changed two things and the register count stayed at 64, so the speedup most likely comes
  from dropping `cudaDeviceSynchronize()`, not from reusing `x2`. I have not confirmed this with a
  separate submission.
- At this size the percentile is noisy: v1 and v2 both show 0.04 ms, at the 45.3rd and the 13.6th
  percentile.
