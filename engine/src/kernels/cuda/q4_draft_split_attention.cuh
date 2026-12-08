// Fixed geometry Qwen4 drafter. Called only on gfx1201 for causal attention with a 16:2 head ratio.
__device__ __forceinline__ float q4_split_wave_sum(float x) {
#pragma unroll
    for (int o = 16; o; o >>= 1)
        x += __shfl_xor(x, o);
    return x;
}
template <int Splits>
__global__ void qwen4_gqa_parts(const float* __restrict__ q, const float* __restrict__ kr, const float* __restrict__ vr,
                                const float* __restrict__ kb, const float* __restrict__ vb, const int32_t* anchor,
                                int ring, int window, const int64_t* tag, const int32_t* epoch,
                                float* __restrict__ partial) {
    constexpr int Tile = (2048 + 7 + Splits - 1) / Splits;
    const int group = blockIdx.x, row = blockIdx.y, split = blockIdx.z;
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int s = *anchor, lo = max(0, s - window + 1), ctx = s - lo;
    const int keys = ctx + row + 1, begin = keys * split / Splits;
    const int n = keys * (split + 1) / Splits - begin;
    const int kh = group >> 1;
    const int64_t ep = tag ? int64_t(*epoch) << 32 : 0;
    __shared__ float scores[4][Tile], maxes[4], sums[4];
    __shared__ int offsets[Tile];
    const int qbase = (row * 16 + group * 4) * 128;
    float4 query[4];
#pragma unroll
    for (int h = 0; h < 4; ++h)
        query[h] = reinterpret_cast<const float4*>(q + qbase + h * 128)[lane];
    for (int i = wave; i < n; i += 4) {
        const int j = begin + i, pos = lo + j, slot = pos % ring;
        const bool live = j >= ctx || (pos > s + row - window && (!tag || tag[slot] == (ep | pos)));
        const int off = j < ctx ? (kh * ring + slot) * 128 : ((j - ctx) * 2 + kh) * 128;
        if (lane == 0)
            offsets[i] = j < ctx ? off : ~off;
        float4 k;
        if (live)
            k = reinterpret_cast<const float4*>((j < ctx ? kr : kb) + off)[lane];
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            float x = -INFINITY;
            if (live) {
                const float4 a = query[h];
                x = q4_split_wave_sum(a.x * k.x + a.y * k.y + a.z * k.z + a.w * k.w) * 0.08838834764831844f;
            }
            if (lane == 0)
                scores[h][i] = x;
        }
    }
    __syncthreads();
    float m = -INFINITY;
    for (int i = lane; i < n; i += 32)
        m = fmaxf(m, scores[wave][i]);
#pragma unroll
    for (int step = 16; step; step /= 2)
        m = fmaxf(m, __shfl_xor(m, step));
    float sum = 0;
    for (int i = lane; i < n; i += 32) {
        const float score = scores[wave][i], w = score == -INFINITY ? 0.f : __expf(score - m);
        scores[wave][i] = w;
        sum += w;
    }
    sum = q4_split_wave_sum(sum);
    if (lane == 0) {
        maxes[wave] = m;
        sums[wave] = sum;
    }
    __syncthreads();
    float acc[4] = {};
    for (int i = 0; i < n; ++i) {
        if (scores[0][i] == 0.f && scores[1][i] == 0.f && scores[2][i] == 0.f && scores[3][i] == 0.f)
            continue;
        const int off = offsets[i];
        const float v = off < 0 ? vb[(~off) + tid] : vr[off + tid];
#pragma unroll
        for (int h = 0; h < 4; ++h)
            acc[h] = fmaf(scores[h][i], v, acc[h]);
    }
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        float* p = partial + (((row * 16 + group * 4 + h) * Splits + split) * 130);
        p[2 + tid] = acc[h];
        if (!tid) {
            p[0] = maxes[h];
            p[1] = sums[h];
        }
    }
}
template <int Splits> __global__ void qwen4_gqa_merge(const float* part, float* out, int8_t* oq, float* od) {
    const int h = blockIdx.x, row = blockIdx.y, dim = threadIdx.x;
    const float* p = part + ((row * 16 + h) * Splits) * 130;
    float hi = -INFINITY;
#pragma unroll
    for (int i = 0; i < Splits; ++i)
        hi = fmaxf(hi, p[130 * i]);
    float num = 0, den = 0;
#pragma unroll
    for (int i = 0; i < Splits; ++i) {
        float w = p[130 * i + 1] == 0 ? 0 : __expf(p[130 * i] - hi);
        num = fmaf(p[130 * i + 2 + dim], w, num);
        den = fmaf(p[130 * i + 1], w, den);
    }
    const float v = num / den;
    out[(row * 16 + h) * 128 + dim] = v;
    quant_block(v, h * 4 + dim / 32, row, 2048, oq, od);
}
