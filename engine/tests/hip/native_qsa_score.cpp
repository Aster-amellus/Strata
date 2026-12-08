// Device parity for the scalar HIP implementation of the optional native QSA scorer.
#include <hip/hip_runtime.h>
#include "strata/kernels/native_qsa_score.hpp"

#include "strata/kernels/qsa_select.hpp"
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <random>
#include <cmath>
#include <cstdio>
#include <vector>

#define CHECK(call)                                                                                                  \
    do {                                                                                                             \
        const hipError_t error = (call);                                                                             \
        if (error != hipSuccess) {                                                                                   \
            std::fprintf(stderr, "%s: %s\n", #call, hipGetErrorString(error));                                     \
            return 2;                                                                                                \
        }                                                                                                            \
    } while (0)

// Compare full score rows (including untouched padding) against the original six-product WMMA scorer.
static int packed_scores_parity() {
    using namespace strata::kernels;
    int dev;
    hipDeviceProp_t prop{};
    CHECK(hipGetDevice(&dev));
    CHECK(hipGetDeviceProperties(&prop, dev));
    if (std::strncmp(prop.gcnArchName, "gfx1201", 7) != 0)
        return 0;
#if defined(_WIN32)
    _putenv_s("STRATA_SELECT_WMMA", "1");
    _putenv_s("STRATA_SELECT_ALT_MIN_TOKENS", "0");
#else
    setenv("STRATA_SELECT_WMMA", "1", 1);
    setenv("STRATA_SELECT_ALT_MIN_TOKENS", "0", 1);
#endif
    constexpr int queries = 37, keys = 519, stride = keys + 7, dim = 128, heads = 4;
    constexpr size_t packed = ((queries + 15) / 16 * heads + (keys + 15) / 16) * 8 * 32 * 48;
    const QsaShapes shapes = qsa_real_shapes();
    if (shapes.idx_dim != dim || shapes.idx_n_head != heads || shapes.idx_block != 4)
        return 0;
    std::vector<float> x((keys + 1 + heads * queries) * dim);
    std::mt19937 rng(5287);
    for (float& value : x)
        value = std::uniform_real_distribution<float>(-3.f, 3.f)(rng);
    std::vector<int32_t> steps(queries * kStepCount);
    for (int i = 0; i < queries; ++i) {
        int* row = &steps[i * kStepCount];
        row[kStepNKv] = 4 * keys + i - queries + 2;
        row[kStepNBid] = row[kStepNKv] / 4;
        row[kStepPos] = row[kStepNKv] - 1;
        row[kStepWidth] = qsa_selection_width(row[kStepNKv], shapes);
    }
    float *dx, *ref, *got, *scratch;
    int32_t* ds;
    constexpr size_t bytes = queries * stride * sizeof(float);
    CHECK(hipMalloc(&dx, x.size() * sizeof(float)));
    CHECK(hipMalloc(&ref, bytes));
    CHECK(hipMalloc(&got, bytes));
    CHECK(hipMalloc(&scratch, packed));
    CHECK(hipMalloc(&ds, steps.size() * sizeof(int32_t)));
    CHECK(hipMemcpy(dx, x.data(), x.size() * sizeof(float), hipMemcpyHostToDevice));
    CHECK(hipMemcpy(ds, steps.data(), steps.size() * sizeof(int32_t), hipMemcpyHostToDevice));
    CHECK(hipMemset(ref, 0xa5, bytes));
    CHECK(hipMemset(got, 0xa5, bytes));
    const float *dead = dx + keys * dim, *q = dead + dim;
    bool ok = !qsa_pack_score_fragments(dx, q, queries, keys, scratch, packed - 1, nullptr) &&
              qsa_pack_score_fragments(dx, q, queries, keys, scratch, packed, nullptr);
    for (int first = 0; ok && first < queries; first += 16) {
        const int count = std::min(16, queries - first);
        const auto* st = ds + first * kStepCount;
        const auto* query = q + first * heads * dim;
        ok = qsa_block_scores_tc(dx, dead, query, st, count, stride, shapes, ref + first * stride, nullptr, keys + 1);
        qsa_score_packed_fragments(scratch, dead, query, st, count, queries, first, stride, keys + 1,
                                   got + first * stride, nullptr);
    }
    std::vector<float> a(queries * stride), b(a.size());
    CHECK(hipMemcpy(a.data(), ref, bytes, hipMemcpyDeviceToHost));
    CHECK(hipMemcpy(b.data(), got, bytes, hipMemcpyDeviceToHost));
    ok = ok && std::memcmp(a.data(), b.data(), bytes) == 0;
    CHECK(hipFree(dx));
    CHECK(hipFree(ds));
    CHECK(hipFree(ref));
    CHECK(hipFree(got));
    CHECK(hipFree(scratch));
    if (!ok) {
        std::fputs("gfx1201 packed score parity failed\n", stderr);
        return 1;
    }
    std::puts("gfx1201 packed score parity OK (partial tile, tail, padding, scratch boundary)");
    return 0;
}

int main() {
    using namespace strata::kernels;
    constexpr int kDim = 128, kHeads = 4, kBlock = 4;
    constexpr int kMaxCells = 8, kMaxBlocks = 3, kCells = 7;
    const QsaShapes shapes = qsa_real_shapes();

    std::vector<float> pooled(kMaxBlocks * kDim), query(kHeads * kDim), bias(kMaxBlocks),
        scores(kMaxCells, -123.0f), expected(kMaxCells, -123.0f);
    const float head_sign[kHeads] = {1.0f, -1.0f, 1.0f, -1.0f};
    for (int row = 0; row < kMaxBlocks; ++row)
        for (int d = 0; d < kDim; ++d)
            pooled[row * kDim + d] = static_cast<float>(row + 1) * (1.0f + static_cast<float>(d % 7) / 8.0f) / 128.0f;
    for (int head = 0; head < kHeads; ++head)
        for (int d = 0; d < kDim; ++d)
            query[head * kDim + d] = head_sign[head] * (1.0f + static_cast<float>((head + d) % 5) / 16.0f) / 16.0f;
    for (int row = 0; row < kMaxBlocks; ++row) bias[row] = (static_cast<float>(row) - 1.0f) / 8.0f;

    int32_t step[kStepCount] = {kCells - 1, kCells, kCells / kBlock, static_cast<int32_t>(kCells)};
    bool saw_positive_head = false, saw_negative_head = false;
    for (int row = 0; row <= step[kStepNBid]; ++row) {
        float sum = 0.0f;
        for (int head = 0; head < kHeads; ++head) {
            float dot = 0.0f;
            for (int d = 0; d < kDim; ++d)
                dot = std::fma(pooled[row * kDim + d], query[head * kDim + d], dot);
            saw_positive_head = saw_positive_head || dot > 0.0f;
            saw_negative_head = saw_negative_head || dot < 0.0f;
            sum = sum + (dot > 0.0f ? dot : 0.0f);
        }
        sum = sum + bias[row];
        if (row == step[kStepNBid] && kCells % kBlock != 0) sum = sum + 1.0e9f;
        const int lo = row * kBlock;
        const int hi = (row + 1) * kBlock < kCells ? (row + 1) * kBlock : kCells;
        for (int cell = lo; cell < hi; ++cell) expected[cell] = sum;
    }
    if (!saw_positive_head || !saw_negative_head) {
        std::fprintf(stderr, "fixture did not exercise both positive and negative head scores\n");
        return 1;
    }

    float *device_pooled = nullptr, *device_query = nullptr, *device_bias = nullptr, *device_scores = nullptr;
    int32_t* device_step = nullptr;
    CHECK(hipMalloc(reinterpret_cast<void**>(&device_pooled), pooled.size() * sizeof(float)));
    CHECK(hipMalloc(reinterpret_cast<void**>(&device_query), query.size() * sizeof(float)));
    CHECK(hipMalloc(reinterpret_cast<void**>(&device_bias), bias.size() * sizeof(float)));
    CHECK(hipMalloc(reinterpret_cast<void**>(&device_scores), scores.size() * sizeof(float)));
    CHECK(hipMalloc(reinterpret_cast<void**>(&device_step), sizeof(step)));
    CHECK(hipMemcpy(device_pooled, pooled.data(), pooled.size() * sizeof(float), hipMemcpyHostToDevice));
    CHECK(hipMemcpy(device_query, query.data(), query.size() * sizeof(float), hipMemcpyHostToDevice));
    CHECK(hipMemcpy(device_bias, bias.data(), bias.size() * sizeof(float), hipMemcpyHostToDevice));
    CHECK(hipMemcpy(device_scores, scores.data(), scores.size() * sizeof(float), hipMemcpyHostToDevice));
    CHECK(hipMemcpy(device_step, step, sizeof(step), hipMemcpyHostToDevice));

    hipStream_t stream;
    CHECK(hipStreamCreate(&stream));
    native_qsa_score(device_pooled, device_query, device_bias, shapes, device_step, kMaxBlocks, kMaxCells,
                     device_scores, static_cast<void*>(stream));
    CHECK(hipStreamSynchronize(stream));
    CHECK(hipMemcpy(scores.data(), device_scores, scores.size() * sizeof(float), hipMemcpyDeviceToHost));

    bool ok = true;
    for (int cell = 0; cell < kMaxCells; ++cell) {
        if (scores[cell] != expected[cell]) {
            std::fprintf(stderr, "score[%d] got %.9g, expected %.9g\n", cell, scores[cell], expected[cell]);
            ok = false;
        }
    }

    CHECK(hipStreamDestroy(stream));
    CHECK(hipFree(device_step));
    CHECK(hipFree(device_scores));
    CHECK(hipFree(device_bias));
    CHECK(hipFree(device_query));
    CHECK(hipFree(device_pooled));
    if (!ok) return 1;
    std::puts("native QSA HIP scalar parity OK: FMA order, per-head ReLU, bias, partial tail and padding");
    return packed_scores_parity();
}
