// Check the three-dispatch shared expert against shared_expert_multi's separate operations,
// including the BF16 scalar gate, original Q8_1 block bytes, and reuse of the input scratch.
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/shared_expert.hpp"

#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = strata::kernels;
namespace {

void check(hipError_t status) {
    if (status != hipSuccess) {
        std::fprintf(stderr, "HIP: %s\n", hipGetErrorString(status));
        std::exit(1);
    }
}

}  // namespace

int main() {
    int devices = 0;
    const hipError_t status = hipGetDeviceCount(&devices);
    if (status == hipErrorNoDevice || (status == hipSuccess && devices == 0)) return 77;
    check(status);
    constexpr int N = 2048, FF = 512;
    constexpr size_t matrix_bytes = N * FF / 256 * 210;   // Q6_K
    std::mt19937 rng(9070);
    std::vector<uint8_t> raw(3 * matrix_bytes);
    for (auto& b : raw) b = static_cast<uint8_t>(rng());
    for (size_t i = 0; i < raw.size(); i += 210) {
        const uint16_t d = (rng() & 1) ? 0x1400 : 0x9400;   // finite signed fp16 block scales
        std::memcpy(&raw[i + 208], &d, sizeof(d));
    }
    std::vector<uint16_t> scalar_weights(N);
    for (auto& w : scalar_weights) w = static_cast<uint16_t>((rng() & 0x807f) | 0x3c00);
    uint8_t *weights, *xq, *hq;
    uint16_t* scalar;
    float *x, *outputs;
    const size_t xbytes = k::native_q8_1_bytes(N), hbytes = k::native_q8_1_bytes(FF);
    const size_t floats = 2 * FF + N + 1;
    check(hipMalloc(&weights, raw.size()));
    check(hipMalloc(&scalar, N * sizeof(*scalar)));
    check(hipMalloc(&xq, xbytes));
    check(hipMalloc(&hq, xbytes));
    check(hipMalloc(&x, N * sizeof(*x)));
    check(hipMalloc(&outputs, floats * sizeof(*outputs)));
    check(hipMemcpy(weights, raw.data(), raw.size(), hipMemcpyHostToDevice));
    check(hipMemcpy(scalar, scalar_weights.data(), N * sizeof(*scalar), hipMemcpyHostToDevice));
    hipStream_t stream;
    check(hipStreamCreate(&stream));
    k::NativeSharedWeights nw;
    nw.gate_type = nw.up_type = nw.down_type = 14;
    nw.gate_data = weights;
    nw.up_data = weights + matrix_bytes;
    nw.down_data = weights + 2 * matrix_bytes;
    nw.q8_1 = hq;
    k::shared_expert_set_native_bf16(true);
    float *gate = outputs, *up = gate + FF, *out = up + FF, *g = out + N;
    for (bool alias : {false, true}) {
        std::vector<float> input(N);
        for (auto& value : input) value = std::uniform_real_distribution<float>(-1, 1)(rng);
        check(hipMemcpy(x, input.data(), N * sizeof(float), hipMemcpyHostToDevice));
        uint8_t* image = alias ? hq : xq;
        std::vector<uint8_t> reference(floats * sizeof(float) + hbytes);
        for (bool fused : {false, true}) {
            check(hipMemsetAsync(outputs, fused ? 0xff : 0, floats * sizeof(float), stream));
            k::native_quantize_q8_1(x, image, N, 1, stream);
            if (fused) {
                if (!k::native_shared_q6_one(nw.gate_data, nw.up_data, nw.down_data, x, image, scalar,
                                             gate, up, g, hq, out, stream)) return 1;
            } else {
                k::shared_expert_multi(1, x, nullptr, nw, scalar, gate, up, g, out, N, FF, stream, image);
            }
            check(hipStreamSynchronize(stream));
            std::vector<uint8_t> result(reference.size());
            check(hipMemcpy(result.data(), outputs, floats * sizeof(float), hipMemcpyDeviceToHost));
            check(hipMemcpy(result.data() + floats * sizeof(float), hq, hbytes, hipMemcpyDeviceToHost));
            if (!fused) reference.swap(result);
            else if (result != reference) {
                std::fprintf(stderr, "shared Q6 differs (aliased scratch: %d)\n", alias);
                return 1;
            }
        }
    }
    check(hipStreamDestroy(stream));
    check(hipFree(outputs)); check(hipFree(x)); check(hipFree(hq)); check(hipFree(xq));
    check(hipFree(scalar)); check(hipFree(weights));
    std::puts("shared Q6 projections, SwiGLU image, scalar gate and output match bit for bit");
}
