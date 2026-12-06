#include <hip/hip_runtime.h>
#include "strata/prefill/kernels.hpp"
#include <cstdio>
#include <stdexcept>
#include <vector>
#include <random>
#include <algorithm>
#include <numeric>
#include <cstring>
namespace strata::prefill {
void combine_write_norm(int, const float*, const int*, const float*, const float*, const float*, float*, const float*,
                        const float*, float, float*, uint16_t*, uint16_t*, int, int, bool, void*);
}
using namespace strata::prefill;
void ck(hipError_t e) {
    if (e != hipSuccess)
        throw std::runtime_error(hipGetErrorString(e));
}
template <class U> struct Arr {
    U* p;
    size_t n;
    Arr(size_t a) : n(a) {
        ck(hipMalloc(&p, n * sizeof(U)));
        ck(hipMemset(p, 0x51, n * sizeof(U)));
    }
    ~Arr() { hipFree(p); }
    void fill(std::mt19937& r) {
        std::vector<U> v(1 << 18);
        for (auto& x : v)
            x = float(int(r() % 16383) - 8191) / 7850.f;
        for (size_t i = 0; i < n; i += v.size())
            ck(hipMemcpy(p + i, v.data(), std::min(n - i, v.size()) * sizeof(U), hipMemcpyHostToDevice));
    }
    bool eq(Arr& b) {
        std::vector<U> x(1 << 18), y(x.size());
        for (size_t i = 0; i < n; i += x.size()) {
            size_t k = std::min(n - i, x.size()) * sizeof(U);
            ck(hipMemcpy(x.data(), p + i, k, hipMemcpyDeviceToHost));
            ck(hipMemcpy(y.data(), b.p + i, k, hipMemcpyDeviceToHost));
            if (memcmp(x.data(), y.data(), k))
                return false;
        }
        return true;
    }
};
int main() {
    int dev = 0;
    hipDeviceProp_t prop{};
    ck(hipGetDevice(&dev));
    ck(hipGetDeviceProperties(&prop, dev));
    if (std::strncmp(prop.gcnArchName, "gfx1201", 7))
        return 77;
    set_act_f16(false);
    std::mt19937 r(64421);
    for (int T : {17, 257, 2048}) {
        constexpr int N = 2048, C = 4, K = 8;
        int ld = C * N + (T == 257 ? 32 : 0);
        size_t b = size_t(T) * N;
        Arr<float> dm(b * K), bo(b), w(T * K), sh(b), gate(T), inj(T * C), R(b * C), R2(b * C), orig(b * C),
            norm(N * C), rs(T * C), rs2(T * C);
        Arr<uint16_t> h(size_t(T) * ld), h2(size_t(T) * ld), lo(size_t(T) * ld), lo2(size_t(T) * ld);
        Arr<int> slot(T * K);
        std::vector<int> ids(T * K);
        std::iota(ids.begin(), ids.end(), 0);
        std::shuffle(ids.begin(), ids.end(), r);
        ck(hipMemcpy(slot.p, ids.data(), ids.size() * 4, hipMemcpyHostToDevice));
        dm.fill(r);
        w.fill(r);
        sh.fill(r);
        gate.fill(r);
        inj.fill(r);
        orig.fill(r);
        norm.fill(r);
        auto run = [&](int m) {
            bool l = T == 257, f = T == 17;
            if (!m) {
                moe_combine(dm.p, slot.p, w.p, sh.p, gate.p, bo.p, T, nullptr);
                gr_write_norm_rs(R.p, bo.p, inj.p, C, norm.p, 1.e-6f, rs.p, h.p, T, nullptr, l ? lo.p : nullptr, ld, f);
            } else
                combine_write_norm(m, dm.p, slot.p, w.p, sh.p, gate.p, R2.p, inj.p, norm.p, 1.e-6f, rs2.p, h2.p,
                                   l ? lo2.p : nullptr, ld, T, f, nullptr);
        };
        ck(hipMemcpy(R.p, orig.p, b * C * 4, hipMemcpyDeviceToDevice));
        run(0);
        for (int m : {1, 2, 4}) {
            ck(hipMemcpy(R2.p, orig.p, b * C * 4, hipMemcpyDeviceToDevice));
            run(m);
            ck(hipDeviceSynchronize());
            bool a = R.eq(R2), bb = rs.eq(rs2), c = h.eq(h2), e = lo.eq(lo2);
            printf("T=%d mode=%d R/rs/hi/lo %d%d%d%d\n", T, m, a, bb, c, e);
            fflush(stdout);
            if (!a || !bb || !c || !e)
                return 1;
        }
    }
}
