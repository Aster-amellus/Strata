#include "strata/kernels/native_mmvq.hpp"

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
    constexpr size_t matrix_bytes = N * FF / 32 * 34;   // Q8_0
    std::mt19937 rng(9070);
    std::vector<uint8_t> raw(2 * matrix_bytes);
    for (auto& b : raw) b = static_cast<uint8_t>(rng());
    for (size_t i = 0; i < raw.size(); i += 34) {
        const uint16_t d = (rng() & 1) ? 0x1400 : 0x9400;   // finite signed fp16 block scales
        std::memcpy(&raw[i], &d, sizeof(d));
    }
    constexpr int max_cols = 4;
    uint8_t *weights, *xq;
    float *x, *outputs;
    check(hipMalloc(&weights, raw.size()));
    check(hipMalloc(&xq, k::native_q8_1_bytes(N, max_cols)));
    check(hipMalloc(&x, max_cols * N * sizeof(float)));
    check(hipMalloc(&outputs, 2 * max_cols * FF * sizeof(float)));
    check(hipMemcpy(weights, raw.data(), raw.size(), hipMemcpyHostToDevice));
    hipStream_t stream;
    check(hipStreamCreate(&stream));
    for (int cols = 1; cols <= max_cols; ++cols) {
        std::vector<float> input(cols * N);
        for (auto& value : input) value = std::uniform_real_distribution<float>(-1, 1)(rng);
        check(hipMemcpy(x, input.data(), input.size() * sizeof(float), hipMemcpyHostToDevice));
        k::native_quantize_q8_1(x, xq, N, cols, stream);
        for (int second_rows : {FF, FF / 2}) {
            float* second = outputs + cols * FF;
            std::vector<float> ref(cols * (FF + second_rows)), result(ref.size());
            k::native_q8_0_mmvq(weights, xq, outputs, N, FF, cols, stream);
            k::native_q8_0_mmvq(weights + matrix_bytes, xq, second, N, second_rows, cols, stream);
            check(hipStreamSynchronize(stream));
            check(hipMemcpy(ref.data(), outputs, ref.size() * sizeof(float), hipMemcpyDeviceToHost));
            check(hipMemsetAsync(outputs, 0xff, ref.size() * sizeof(float), stream));
            if (!k::native_q8_projection_pair(weights, FF, outputs, weights + matrix_bytes, second_rows,
                                              second, xq, cols, stream)) return 77;
            check(hipStreamSynchronize(stream));
            check(hipMemcpy(result.data(), outputs, result.size() * sizeof(float), hipMemcpyDeviceToHost));
            if (std::memcmp(result.data(), ref.data(), ref.size() * sizeof(float)) != 0) {
                std::fprintf(stderr, "paired Q8 projections differ at width %d\n", cols);
                return 1;
            }
        }
    }
    check(hipStreamDestroy(stream));
    check(hipFree(outputs)); check(hipFree(x)); check(hipFree(xq)); check(hipFree(weights));
    std::puts("Q8 paired projections match the individual projections at widths 1..4");
}
