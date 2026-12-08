// Compare the local Qwen4 draft attention with a causal, double-precision reference,
// including expired epoch tags, masked NaNs, ring wrap and the planar output for o_proj.
#include <hip/hip_runtime.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>
namespace strata::kernels {
void df2_qwen4_attention(const float*, const float*, const float*, const float*, const float*, const int32_t*,
                         int, int, float*, void*, float*, void*, const int64_t*, const int32_t*);
}
namespace {
void check(hipError_t error) {
    if (error == hipSuccess) return;
    std::fprintf(stderr, "HIP: %s\n", hipGetErrorString(error));
    std::exit(1);
}
template<class T> struct Device {
    T* p = nullptr;
    explicit Device(size_t n) { check(hipMalloc(&p, n * sizeof(T))); }
    ~Device() { check(hipFree(p)); }
    void put(const std::vector<T>& v) { check(hipMemcpy(p, v.data(), v.size()*sizeof(T), hipMemcpyHostToDevice)); }
    void read(std::vector<T>& v) { check(hipMemcpy(v.data(), p, v.size()*sizeof(T), hipMemcpyDeviceToHost)); }
};
}
int main() {
    int count = 0;
    auto status = hipGetDeviceCount(&count);
    if (status == hipErrorNoDevice || (status == hipSuccess && !count)) return 77;
    check(status);
    hipDeviceProp_t prop{};
    check(hipGetDeviceProperties(&prop, 0));
    if (std::strncmp(prop.gcnArchName, "gfx1201", 7)) return 77;
    constexpr int ring = 2064, window = 2048, width = 128, values = 8*16*width;
    constexpr int64_t epoch = 7;
    std::mt19937 rng(32439);
    std::normal_distribution<float> dist(0, 0.5f);
    auto random = [&](int n) { std::vector<float> v(n); for (float& x : v) x = dist(rng); return v; };
    const auto q = random(values), kb = random(8*2*width), vb = random(kb.size());
    const auto kr = random(2*ring*width), vr = random(kr.size());
    Device<float> dq(values), dk(kb.size()), dv(vb.size()), dkr(kr.size()), dvr(vr.size());
    Device<int> anchor(1), ep(1);
    Device<int64_t> tags(ring);
    Device<float> scratch(values + 8*16*16*130), scales(values/32);
    Device<int8_t> quant(values);
    dq.put(q); dk.put(kb); dv.put(vb); ep.put({epoch});
    hipStream_t stream; check(hipStreamCreate(&stream));
    double worst = 0;
    for (int s : {0, 1, 19, 385, 2046, 2047, 2105, 6150}) for (bool tagged : {false, true}) {
        std::vector<int64_t> stamp(ring, -1);
        auto keys = kr, vals = vr;
        for (int pos = std::max(0, s-window+1); pos < s; ++pos) {
            const bool stale = tagged && pos%9 == 4;
            stamp[pos%ring] = ((epoch - int(stale)) << 32) | pos;
            if (stale) for (int kh = 0; kh < 2; ++kh) {
                size_t base = (kh*ring+pos%ring)*width;
                std::fill_n(keys.begin()+base, width, std::numeric_limits<float>::quiet_NaN());
                std::fill_n(vals.begin()+base, width, std::numeric_limits<float>::quiet_NaN());
            }
        }
        anchor.put({s}); tags.put(stamp); dkr.put(keys); dvr.put(vals);
        strata::kernels::df2_qwen4_attention(dq.p,dkr.p,dvr.p,dk.p,dv.p,anchor.p,ring,window,scratch.p,
                                              quant.p,scales.p,stream,tagged ? tags.p : nullptr,tagged ? ep.p : nullptr);
        check(hipStreamSynchronize(stream));
        std::vector<float> actual(values), scale(values/32);
        std::vector<int8_t> code(values);
        scratch.read(actual); scales.read(scale); quant.read(code);
        for (int r = 0; r < 8; ++r) for (int h = 0; h < 16; ++h) {
            const int qi = (r*16+h)*width;
            std::array<double,width> sum{};
            double z = 0;
            for (int pos = std::max(0, s+r-window+1); pos <= s+r; ++pos) {
                if (pos < s && tagged && stamp[pos%ring] != ((epoch<<32)|pos)) continue;
                const int i = (pos < s ? (h/8)*ring+pos%ring : (pos-s)*2+h/8)*width;
                const float* k = (pos < s ? keys : kb).data()+i;
                const float* v = (pos < s ? vals : vb).data()+i;
                double dot = 0;
                for (int j = 0; j < width; ++j) dot += double(k[j])*q[qi+j];
                const double w = std::exp(dot/std::sqrt(double(width)));
                z += w;
                for (int j = 0; j < width; ++j) sum[j] += w*v[j];
            }
            for (int j = 0; j < width; ++j) {
                const int i = qi+j;
                const double ref = sum[j]/z, diff = std::abs(actual[i]-ref);
                if (!(diff < 1e-5) || !(scale[i/32] >= 0) ||
                    !(std::abs(code[i]*double(scale[i/32])-ref) <= 0.5001*scale[i/32]+1e-5)) {
                    std::fprintf(stderr, "pos=%d tagged=%d row=%d head=%d dim=%d ref=%g actual=%g\n",
                                 s,tagged,r,h,j,ref,actual[i]); return 1;
                }
                worst = std::max(worst,diff);
            }
        }
    }
    check(hipStreamDestroy(stream));
    std::printf("16 cases, all 128 query rows per case, max abs error %.9g\n",worst);
}
