// A device-planned window publishes the routed IDs to the CPU. Only a miss needs the activation rows.
#include "strata/kernels/verify_kernels.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {
void check(hipError_t status) {
    if (status != hipSuccess) {
        std::fprintf(stderr, "%s\n", hipGetErrorString(status));
        std::exit(1);
    }
}

template<class T> struct Device {
    T* p = nullptr;
    explicit Device(size_t n) { check(hipMalloc(&p, n * sizeof(T))); }
    ~Device() { hipFree(p); }
};
template<class T> struct Mailbox {
    T *host = nullptr, *dev = nullptr;
    explicit Mailbox(size_t n) {
        check(hipHostMalloc(&host, n * sizeof(T), hipHostMallocMapped));
        check(hipHostGetDevicePointer((void**)&dev, host, 0));
    }
    ~Mailbox() { hipHostFree(host); }
};
} // namespace

int main() {
    namespace k = strata::kernels;
    int devices = 0;
    const auto status = hipGetDeviceCount(&devices);
    if (status == hipErrorNoDevice || (status == hipSuccess && !devices)) return 77;
    check(status);
    constexpr int K = 8, E = 256, N = 2048, capacity = 8*K, plan_words = 16*capacity + 32;
    hipStream_t stream;
    check(hipStreamCreate(&stream));
    Device<int32_t> ids(capacity), residency(E), ref(plan_words), got(plan_words);
    Device<float> x(8*N);
    Device<uint8_t> cache(E*16);
    Mailbox<uint32_t> ticket(1);
    Mailbox<float> host_x(8*N);
    Mailbox<int32_t> host_ids(capacity);
    std::vector<float> input(8*N);
    for (size_t i=0; i<input.size(); ++i) input[i] = float(i % 251) - 125;
    check(hipMemcpy(x.p, input.data(), input.size()*sizeof(float), hipMemcpyHostToDevice));
    uint32_t step = 0;
    *ticket.host = 0;
    for (int tokens : {1, 2, 3, 8}) for (int mode : {0, 1, 2}) {
        const int n = tokens*K;
        std::vector<int32_t> r(E), order(n);
        for (int e=0; e<E; ++e) r[e] = (mode==2 || (mode==1 && e%3==0)) ? -1 : e;
        for (int i=0; i<n; ++i) order[i] = (i*7) % 13;
        check(hipMemcpy(ids.p, order.data(), n*sizeof(int32_t), hipMemcpyHostToDevice));
        check(hipMemcpy(residency.p, r.data(), r.size()*sizeof(int32_t), hipMemcpyHostToDevice));
        check(hipMemsetAsync(ref.p, 0x71, plan_words*sizeof(int32_t), stream));
        check(hipMemsetAsync(got.p, 0x71, plan_words*sizeof(int32_t), stream));
        std::fill_n(host_x.host, tokens*N, -999.f);
        std::fill_n(host_ids.host, n, -1);
        k::resident_hits_plan(ids.p,n,K,residency.p,E,cache.p,nullptr,16,ref.p,capacity,stream);
        k::resident_hits_plan_publish(ids.p,n,K,residency.p,E,cache.p,nullptr,16,got.p,capacity,
                                      x.p,host_x.dev,tokens*N,host_ids.dev,ticket.dev,++step,stream);
        const auto limit = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (*static_cast<volatile uint32_t*>(ticket.host) != step)
            if (std::chrono::steady_clock::now() > limit) return 1;
        std::atomic_thread_fence(std::memory_order_acquire);
        for (int i=0; i<n; ++i) if (host_ids.host[i] != order[i]) return 1;
        for (int i=0; i<tokens*N; ++i) if (host_x.host[i] != (mode ? input[i] : -999.f)) return 1;
        check(hipStreamSynchronize(stream));
        std::vector<int32_t> a(plan_words), b(plan_words);
        check(hipMemcpy(a.data(), ref.p, a.size()*sizeof(int32_t), hipMemcpyDeviceToHost));
        check(hipMemcpy(b.data(), got.p, b.size()*sizeof(int32_t), hipMemcpyDeviceToHost));
        if (a != b) return 1;
    }
    check(hipStreamDestroy(stream));
    std::puts("GPU hit plans and CPU publications passed for all-hit, mixed, and all-miss windows");
}
