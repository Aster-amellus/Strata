#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdexcept>
#include <cstdint>
#include <cmath>
namespace strata::prefill {
namespace {
__device__ inline float sigmoid_cf(float x) { return 1.f / (1.f + __expf(-x)); }
__device__ inline uint16_t bf_cf(float f) {
    unsigned u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u)
        return (uint16_t)((u >> 16) | 64u);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
__device__ inline uint16_t hf_cf(uint16_t b) {
    float f = __uint_as_float(unsigned(b) << 16);
    if (f > 65504.f && !isinf(f))
        f = 65504.f;
    else if (f < -65504.f && !isinf(f))
        f = -65504.f;
    return __half_as_ushort(__float2half_rn(f));
}
template <int H>
__global__ void __launch_bounds__(256 * H)
    combine_write_norm_kernel(const float* __restrict__ dm, const int* __restrict__ slot,
                              const float* __restrict__ weight, const float* __restrict__ shared,
                              const float* __restrict__ gate, float* __restrict__ R, const float* __restrict__ inj,
                              const float* __restrict__ norm, float eps, float* __restrict__ rsout,
                              uint16_t* __restrict__ hi, uint16_t* __restrict__ low, int ld, bool f16) {
    constexpr int N = 2048, C = 4, K = 8;
    const int t = blockIdx.x, x = threadIdx.x, y = threadIdx.y;
    __shared__ __align__(16) float bo[N];
    __shared__ float red[H][8];
    const auto* dm4 = reinterpret_cast<const float4*>(dm);
    for (int i = y * 256 + x; i < N / 4; i += 256 * H) {
        float4 s = {};
#pragma unroll
        for (int k = 0; k < K; ++k) {
            float w = weight[t * K + k];
            const float4 a = dm4[(size_t)slot[t * K + k] * (N / 4) + i];
            s.x = fmaf(w, a.x, s.x);
            s.y = fmaf(w, a.y, s.y);
            s.z = fmaf(w, a.z, s.z);
            s.w = fmaf(w, a.w, s.w);
        }
        const float g = sigmoid_cf(gate[t]);
        const auto sh = reinterpret_cast<const float4*>(shared)[(size_t)t * N / 4 + i];
        reinterpret_cast<float4*>(bo)[i] = make_float4(s.x + sh.x * g, s.y + sh.y * g, s.z + sh.z * g, s.w + sh.w * g);
    }
    __syncthreads();
    for (int c = y; c < C; c += H) {
        float vals[N / 256], ss = 0.f;
        const float sc = 2.f * sigmoid_cf(inj[t * C + c] / float(C));
        float* row = R + ((size_t)t * C + c) * N;
#pragma unroll
        for (int j = 0; j < N / 256; ++j) {
            const int i = j * 256 + x;
            const float v = fmaf(bo[i], sc, row[i]);
            row[i] = v;
            vals[j] = v;
            ss += v * v;
        }
#pragma unroll
        for (int o = 16; o; o >>= 1)
            ss += __shfl_xor_sync(0xffffffffu, ss, o);
        if ((x & 31) == 0)
            red[y][x / 32] = ss;
        __syncthreads();
        float sum = x < 8 ? red[y][x] : 0.f;
        if (x < 32) {
#pragma unroll
            for (int o = 16; o; o >>= 1)
                sum += __shfl_xor_sync(0xffffffffu, sum, o);
        }
        if (!x) {
            const float rs = rsqrtf(sum / float(N) + eps);
            red[y][0] = rs;
            rsout[(size_t)t * C + c] = rs;
        }
        __syncthreads();
        const float rs = red[y][0];
#pragma unroll
        for (int j = 0; j < N / 256; ++j) {
            const int i = j * 256 + x;
            const float v = vals[j] * rs * norm[c * N + i];
            const uint16_t b = bf_cf(v);
            const size_t at = (size_t)t * ld + c * N + i;
            hi[at] = f16 ? hf_cf(b) : b;
            if (low)
                low[at] = bf_cf(v - __uint_as_float(unsigned(b) << 16));
        }
        if constexpr (H < C)
            __syncthreads();
    }
}
} // namespace
void combine_write_norm(int mode, const float* dm, const int* slot, const float* w, const float* shared,
                        const float* sg, float* R, const float* inj, const float* norm, float eps, float* rs,
                        uint16_t* hi, uint16_t* low, int ld, int T, bool fp16, void* stream) {
#define RUN(H)                                                                                                         \
    combine_write_norm_kernel<H><<<T, dim3(256, H), 0, (cudaStream_t)stream>>>(dm, slot, w, shared, sg, R, inj, norm,  \
                                                                               eps, rs, hi, low, ld, fp16)
    if (mode == 4) {
        RUN(4);
    } else if (mode == 2) {
        RUN(2);
    } else {
        RUN(1);
    }
#undef RUN
    auto e = cudaGetLastError();
    if (e != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(e));
}
} // namespace strata::prefill
