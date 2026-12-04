// Compare all intermediates used by decode or commit against the separate HIP kernels.
#include "strata/kernels/megakernel.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/verify_kernels.hpp"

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

struct Fixture {
    std::vector<void*> allocations;
    std::mt19937 rng{9070};

    template<typename T>
    T* upload(const std::vector<T>& data) {
        T* p;
        check(hipMalloc(&p, data.size() * sizeof(T)));
        check(hipMemcpy(p, data.data(), data.size() * sizeof(T), hipMemcpyHostToDevice));
        allocations.push_back(p);
        return p;
    }
    float* floats(int n) {
        std::vector<float> data(n);
        for (auto& x : data) x = std::uniform_real_distribution<float>(-0.5f, 0.5f)(rng);
        return upload(data);
    }
    uint16_t* bf16(int n) {
        std::vector<uint16_t> data(n);
        for (auto& x : data) x = uint16_t(0x3b00 | (rng() & 0x807f));
        return upload(data);
    }
    uint8_t* q5(int rows, int cols) {
        std::vector<uint8_t> data(size_t(rows) * (cols / 256) * 176);
        for (auto& b : data) b = uint8_t(rng());
        for (size_t i = 0; i < data.size(); i += 176) {
            uint16_t scales[] = {0x1400, 0x1400};
            std::memcpy(data.data() + i, scales, sizeof(scales));
        }
        return upload(data);
    }
    ~Fixture() { for (auto p : allocations) check(hipFree(p)); }
};

std::vector<uint8_t> snapshot(k::MkGdnArgs a, bool poison_outputs) {
    std::vector<uint8_t> result;
    auto append = [&](void* data, size_t bytes, bool output = true) {
        const size_t offset = result.size();
        result.resize(offset + bytes);
        check(hipMemcpy(result.data() + offset, data, bytes, hipMemcpyDeviceToHost));
        if (poison_outputs && output) check(hipMemset(data, 0xff, bytes));
    };
    append(a.qkv, 8192*4); append(a.z, 4096*4); append(a.h, 8192*4);
    append(a.gate, 32*4); append(a.beta, 32*4); append(a.y, 4096*4);
    append(a.yq, k::native_q8_1_bytes(4096)); append(a.bo, 2048*4);
    append(a.state, 32*128*128*4, false); append(a.hist, 8192*3*4, false);
    return result;
}
}  // namespace

int main() {
    int n = 0;
    const auto status = hipGetDeviceCount(&n);
    if (status == hipErrorNoDevice || (status == hipSuccess && !n)) return 77;
    check(status);
    Fixture f;
    hipStream_t stream;
    check(hipStreamCreate(&stream));
    k::MkGdnArgs a;
    a.n_embd = 2048; a.conv_channels = 8192; a.value_dim = 4096; a.h_k = 16; a.h_v = 32;
    a.x = f.floats(2048); a.w_qkv = f.q5(8192,2048); a.w_z = f.q5(4096,2048); a.w_out = f.q5(2048,4096);
    a.state = f.floats(32*128*128); a.hist = f.floats(3*8192); a.w_conv = f.floats(4*8192);
    a.w_alpha = f.bf16(32*2048); a.w_beta = f.bf16(32*2048); a.dt = f.floats(32);
    a.ssm_a = f.floats(32); a.gamma = f.floats(128);
    a.qkv = f.floats(8192); a.z = f.floats(4096); a.h = f.floats(8192);
    a.gate = f.floats(32); a.beta = f.floats(32); a.y = f.floats(4096); a.bo = f.floats(2048);
    a.yq = a.xq = f.upload(std::vector<uint8_t>(k::native_q8_1_bytes(4096)));
    for (bool ready : {false,true}) {
        a.diag = ready ? 32 : 0;
        k::native_quantize_q8_1(a.x, a.xq, 2048, 1, stream);
        k::native_q5_k_gdn_qkvz(a.w_qkv,a.w_z,a.xq,a.qkv,a.z,stream);
        k::gdn_conv_l2_multi(a.hist,a.qkv,a.w_conv,a.h,8192,32,a.eps,1,stream);
        k::gdn_ab_multi(a.x,a.w_alpha,a.w_beta,a.dt,a.ssm_a,a.gate,a.beta,2048,32,1,stream);
        k::gdn_step_norm_multi(a.state,a.h,8192,a.gate,a.beta,a.z,a.gamma,a.eps,a.y,16,32,1,nullptr,stream);
        k::native_quantize_q8_1(a.y,a.yq,4096,1,stream);
        k::native_q5_k_mmvq(a.w_out,a.yq,a.bo,4096,2048,1,stream);
        check(hipStreamSynchronize(stream));
        auto ref = snapshot(a, true);
        if (ready) k::native_quantize_q8_1(a.x, a.xq, 2048, 1, stream);
        k::q4_gdn_one(a,stream);
        check(hipStreamSynchronize(stream));
        if (snapshot(a, false) != ref) { std::fprintf(stderr,"Q5 GDN mismatch, ready=%d\n",ready); return 1; }
    }
    check(hipStreamDestroy(stream));
    std::puts("Q5 GDN intermediates, output, history and state match");
}
