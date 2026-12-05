// Compare the actual tiled Q8 weight/scale layout and two output pitches with a double-precision oracle.
#include "strata/kernels/dflash2.hpp"
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {
void check(hipError_t status) {
    if (status != hipSuccess) {
        std::fprintf(stderr, "%s\n", hipGetErrorString(status));
        std::exit(1);
    }
}
template<class T> struct Buffer {
    T* p = nullptr;
    explicit Buffer(size_t n) { check(hipMalloc(&p, n * sizeof(T))); }
    ~Buffer() { hipFree(p); }
    void upload(const std::vector<T>& v) { check(hipMemcpy(p, v.data(), v.size()*sizeof(T), hipMemcpyHostToDevice)); }
};
}

int main() {
    namespace k = strata::kernels;
    int devices = 0;
    const auto status = hipGetDeviceCount(&devices);
    if (status == hipErrorNoDevice || (status == hipSuccess && !devices)) return 77;
    check(status);
    hipDeviceProp_t prop{};
    check(hipGetDeviceProperties(&prop, 0));
    if (std::strncmp(prop.gcnArchName, "gfx1201", 7) != 0) return 77;

    std::mt19937 rng(107);
    hipStream_t stream;
    check(hipStreamCreate(&stream));
    for (int width : {2048, 10240}) for (int cols : {9, 16, 31, 64}) {
        constexpr int rows[] = {80, 144};
        const int blocks = width / 32;
        std::vector<int8_t> x(width * cols);
        std::vector<float> scales(blocks * cols);
        for (auto& v : x) v = static_cast<int>(rng() % 255) - 127;
        for (auto& v : scales) v = std::ldexp(float(rng() % 127 + 1), -14);
        Buffer<int8_t> input(x.size());
        Buffer<float> input_scales(scales.size());
        input.upload(x);
        input_scales.upload(scales);
        k::Df2Mat mats[2];
        std::vector<int8_t> codes[2];
        std::vector<uint16_t> weight_scales[2];
        const size_t segment_bytes = width + 2 * blocks;
        Buffer<uint8_t> weights((rows[0]+rows[1])*segment_bytes);
        Buffer<float> outputs((rows[0]+rows[1])*cols);
        for (int seg = 0; seg < 2; ++seg) {
            auto& q = codes[seg];
            auto& ds = weight_scales[seg];
            q.resize(rows[seg]*width);
            ds.resize(rows[seg]*blocks);
            for (auto& v : q) v = static_cast<int>(rng() % 255) - 127;
            for (auto& v : ds) v = static_cast<uint16_t>(0x2000 + rng() % 1024);
            uint8_t* w = weights.p + (seg ? rows[0]*segment_bytes : 0);
            check(hipMemcpy(w, q.data(), q.size(), hipMemcpyHostToDevice));
            check(hipMemcpy(w+q.size(), ds.data(), ds.size()*sizeof(uint16_t), hipMemcpyHostToDevice));
            mats[seg] = {w, outputs.p + (seg ? rows[0]*cols : 0), rows[seg], false};
        }
        k::df2_gemm(mats, 2, input.p, input_scales.p, width, cols, stream);
        check(hipStreamSynchronize(stream));
        double error = 0, energy = 0;
        for (int seg = 0; seg < 2; ++seg) {
            std::vector<float> got(cols*rows[seg]);
            check(hipMemcpy(got.data(), mats[seg].y, got.size()*sizeof(float), hipMemcpyDeviceToHost));
            for (int row = 0; row < rows[seg]; row += 7) for (int col = 0; col < cols; ++col) {
                double reference = 0;
                for (int blk = 0; blk < blocks; ++blk) {
                    const int tile = ((row / 8)*(blocks / 16) + blk / 16)*8 + row % 8;
                    const int idx = 16*tile + blk % 16;
                    int dot = 0;
                    for (int j = 0; j < 32; ++j) dot += int(codes[seg][idx*32+j]) * x[col*width+blk*32+j];
                    // All generated half scales have exponent -7 and a random ten-bit mantissa.
                    const double dw = std::ldexp(1.0 + double(weight_scales[seg][idx] & 1023)/1024.0, -7);
                    reference += dot * dw * scales[col*blocks+blk];
                }
                const double diff = double(got[col*rows[seg]+row]) - reference;
                error += diff*diff;
                energy += reference*reference;
            }
        }
        const double relative = std::sqrt(error / energy);
        std::printf("%d x %d, relative RMS %.3g\n", width, cols, relative);
        if (!(relative < 2e-6)) return 1;
    }
    check(hipStreamDestroy(stream));
}
