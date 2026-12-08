// Same output bits for both INT8 dispatches and the unchanged FP8 dispatch.
// Run by compare_int8_attn.cmake in separate processes (the engine caches its switches).
#include <hip/hip_runtime.h>
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/qsa_select.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <stdexcept>
#include <vector>
namespace k = strata::kernels;
static void ck(hipError_t e) {
    if (e != hipSuccess)
        throw std::runtime_error(hipGetErrorString(e));
}
template <class T> struct Buf {
    T* p = nullptr;
    explicit Buf(size_t n) { ck(hipMalloc(&p, n * sizeof(T))); }
    void put(const std::vector<T>& a) { ck(hipMemcpy(p, a.data(), a.size() * sizeof(T), hipMemcpyHostToDevice)); }
    ~Buf() { (void)hipFree(p); }
};
int main(int argc, char** argv) {
    if (argc != 2)
        return 2;
    int dev = 0;
    hipDeviceProp_t prop{};
    ck(hipGetDevice(&dev));
    ck(hipGetDeviceProperties(&prop, dev));
    if (std::strncmp(prop.gcnArchName, "gfx1201", 7))
        return 77;
    const auto sh = k::qsa_real_shapes();
    if (sh.head_dim != 256 || sh.n_head != 16 || sh.n_head_kv != 2 || sh.page_size != 4)
        return 77;
    constexpr int cells = 200000, cap = 2051, rows = 6, hd = 256, heads = 16, kvh = 2;
    std::mt19937 rng(92831);
    std::vector<int8_t> codes(size_t(cells) * kvh * hd);
    // Finite E4M3 codes as well as signed i8 values; the two formats do not interpret these bytes alike.
    for (auto& c : codes)
        c = int8_t((rng() % 0x77) | (rng() & 0x80));
    Buf<int8_t> K(codes.size()), V(codes.size());
    K.put(codes);
    std::reverse(codes.begin(), codes.end());
    V.put(codes);
    std::vector<uint16_t> scale(codes.size() / 64);
    for (auto& v : scale)
        v = uint16_t(0x1800 + rng() % 0x400);
    Buf<uint16_t> ks(scale.size()), vs(scale.size());
    ks.put(scale);
    std::reverse(scale.begin(), scale.end());
    vs.put(scale);
    std::vector<int> pages(cells / 4);
    for (int i = 0; i < (int)pages.size(); ++i)
        pages[i] = i;
    std::shuffle(pages.begin(), pages.end(), rng);
    for (size_t j = 17; j < pages.size(); j += 103)
        pages[j] = -1;
    std::vector<int> ids(rows * cap), steps(rows * k::kStepCount, 0);
    for (int i = 0; i < rows; ++i) {
        auto* st = steps.data() + i * k::kStepCount;
        st[k::kStepPos] = cells - rows + i;
        st[k::kStepNKv] = st[k::kStepPos] + 1;
        st[k::kStepNBid] = st[k::kStepNKv] / 4;
        st[k::kStepWidth] = k::qsa_selection_width(st[k::kStepNKv], sh);
        for (int j = 0; j < cap; ++j) {
            ids[i * cap + j] = int(rng() % st[k::kStepNKv]);
        }
        std::sort(ids.begin() + i * cap, ids.begin() + (i + 1) * cap);
    }
    std::vector<float> q(rows * heads * hd);
    for (auto& f : q)
        f = float(int(rng() % 16383) - 8191) / 4096.f;
    Buf<int> pg(pages.size()), id(ids.size()), dt(steps.size());
    pg.put(pages);
    id.put(ids);
    dt.put(steps);
    Buf<float> qq(q.size()), out(q.size()), scratch(rows * k::qsa_decode_attn_scratch_floats(cap, sh));
    qq.put(q);
    k::QsaAttnPools p{};
    p.k_q = K.p;
    p.v_q = V.p;
    p.k_scale = ks.p;
    p.v_scale = vs.p;
    p.page_table = pg.p;
    std::ofstream file(argv[1], std::ios::binary);
    if (!file)
        return 2;
    // Match every score against the unmodified kernel in the other process,
    // including unused columns and the open block at the end of a row.
    constexpr int stride = cells / 4 + 2;
    std::vector<float> keys(size_t(stride) * 128), query(rows * 4 * 128), dead(128), scores(size_t(rows) * stride);
    for (auto* x : {&keys, &query, &dead})
        for (auto& v : *x)
            v = float(int(rng() % 32521) - 16260) / 8192.f;
    Buf<float> ik(keys.size()), iq(query.size()), de(dead.size()), so(scores.size());
    ik.put(keys);
    iq.put(query);
    de.put(dead);
    for (int n = 1; n <= rows; ++n) {
        ck(hipMemset(so.p, 0, (size_t(n) * stride * sizeof(float))));
        k::qsa_block_scores(ik.p, de.p, iq.p, dt.p, n, stride, sh, so.p, nullptr);
        ck(hipMemcpy(scores.data(), so.p, (size_t(n) * stride * sizeof(float)), hipMemcpyDeviceToHost));
        for (int i = 0; i < n * stride; ++i)
            if (!std::isfinite(scores[i]))
                return 1;
        file.write(reinterpret_cast<const char*>(scores.data()), std::streamsize((size_t(n) * stride * sizeof(float))));
    }
    for (int fmt : {0, 1}) {
#if defined(STRATA_KV_FP8)
        p.fp8 = fmt != 0;
#else
        if (fmt)
            continue;
#endif
        for (int n : {1, 2, 3, 6}) {
            auto dispatch = [&] {
                k::qsa_decode_attn_batch(qq.p, p, id.p, dt.p, cap, sh, scratch.p, out.p, n, nullptr);
            };
            dispatch();
            std::vector<float> got(n * heads * hd);
            ck(hipMemcpy(got.data(), out.p, got.size() * sizeof(float), hipMemcpyDeviceToHost));
            for (auto v : got)
                if (!std::isfinite(v))
                    return 1;
            file.write(reinterpret_cast<const char*>(got.data()), std::streamsize(got.size() * sizeof(float)));
            hipEvent_t a, b;
            ck(hipEventCreate(&a));
            ck(hipEventCreate(&b));
            ck(hipEventRecord(a));
            for (int i = 0; i < 30; ++i)
                dispatch();
            ck(hipEventRecord(b));
            ck(hipEventSynchronize(b));
            float ms = 0;
            ck(hipEventElapsedTime(&ms, a, b));
            ck(hipEventDestroy(a));
            ck(hipEventDestroy(b));
            std::printf("fp8=%d rows=%d us=%.2f\n", fmt, n, ms * 1000 / 30);
        }
    }
    return file ? 0 : 1;
}
