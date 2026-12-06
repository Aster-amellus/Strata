// PERF: split each query/key once per layer/chunk. Adjacent wave lanes load
// adjacent 16-byte fragments directly from the packed matrix; no query LDS or
// block barrier.
__global__ void pack_selector_wave(const float* qs, const float* ks, int queries, int rows, int qt, int kt,
                                   uint4* out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, nQ = qt * 8 * 4 * 32;
    if (i >= nQ + kt * 8 * 32)
        return;
    const bool isq = i < nQ;
    const int v = isq ? i : i - nQ, lane = v % 32, h = isq ? (v / 32) % 4 : 0, w = v / (isq ? 128 : 32);
    const int r = (w / 8) * 16 + lane % 16, k = (w % 8) * 16 + (lane / 16) * 8;
    const bool valid = r < (isq ? queries : rows);
    const float* in = isq ? qs : ks;
    const int at = (isq ? (r * 4 + h) : r) * 128 + k;
    uint2 v0[2], v1[2], v2[2];
    for (int j = 0; j < 2; ++j) {
        float4 a = valid ? *reinterpret_cast<const float4*>(in + at + 4 * j) : make_float4(0, 0, 0, 0);
        uint32_t x[4], y[4], z[4];
        const float u[4] = {a.x, a.y, a.z, a.w};
#pragma unroll
        for (int l = 0; l < 4; ++l)
            split3(u[l], x[l], y[l], z[l]);
        v0[j] = make_uint2(pack_bf16x2(x[0], x[1]), pack_bf16x2(x[2], x[3]));
        v1[j] = make_uint2(pack_bf16x2(y[0], y[1]), pack_bf16x2(y[2], y[3]));
        v2[j] = make_uint2(pack_bf16x2(z[0], z[1]), pack_bf16x2(z[2], z[3]));
    }
    uint4* dst = out + (i / 32) * 96 + lane;
    dst[0] = make_uint4(v0[0].x, v0[0].y, v0[1].x, v0[1].y);
    dst[32] = make_uint4(v1[0].x, v1[0].y, v1[1].x, v1[1].y);
    dst[64] = make_uint4(v2[0].x, v2[0].y, v2[1].x, v2[1].y);
}
#if STRATA_SEL_GFX12
__global__ void __launch_bounds__(128)
    block_scores_wavepacked(const float* __restrict__ pooled, const float* __restrict__ q_idx,
                            const int32_t* __restrict__ steps, int64_t nq, int64_t max_blocks, int64_t reach,
                            float* __restrict__ out) {
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32, l16 = lane % 16, g = lane / 16;
    const int64_t qi = (int64_t)blockIdx.y * 16 + l16;
    const int nb_q = qi < nq ? steps[qi * kStepCount + kStepNBid] : 0;
    int hi_nbid = nb_q;
#pragma unroll
    for (int delta = 8; delta; delta /= 2)
        hi_nbid = max(hi_nbid, __shfl_xor(hi_nbid, delta));
    const sel_s8* Q = reinterpret_cast<const sel_s8*>(q_idx) + blockIdx.y * (8 * 4 * 3 * 32);
    const sel_s8* P = reinterpret_cast<const sel_s8*>(pooled);
    for (int it = 0; it < WITER; ++it) {
        const int64_t b0 = (((int64_t)blockIdx.x * WITER + it) * 4 + warp) * 16;
        if (b0 >= reach || b0 >= hi_nbid)
            break; // warp-uniform; later tiles start higher
        const sel_s8* kp = P + ((b0 / 16) * 8 * 3 * 32) + lane;
        // acc: the hi*hi products; cor: the five smaller ones (<= 2^-8 of it). Kept
        // apart and added once at the end: a correction summed into the big
        // accumulator is rounded to ITS ulp at every one of the 48 steps (measured:
        // 8e-7 of the score scale; apart, near the warp kernel's)
        sel_f8 acc[IDX_HEADS], cor[IDX_HEADS];
#pragma unroll
        for (int h = 0; h < IDX_HEADS; ++h)
            acc[h] = cor[h] = sel_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll 2
        for (int kk = 0; kk < IDX_DIM / 16; ++kk) {
            const sel_s8 Ah = kp[(kk * 3) * 32], Am = kp[(kk * 3 + 1) * 32], Al = kp[(kk * 3 + 2) * 32];
#pragma unroll
            for (int h = 0; h < IDX_HEADS; ++h) {
                const sel_s8* q = Q + ((kk * IDX_HEADS + h) * 3 * 32) + lane;
                const sel_s8 Bh = q[0], Bm = q[32], Bl = q[64];
                cor[h] = wmma_bf16(Al, Bh, cor[h]);
                cor[h] = wmma_bf16(Ah, Bl, cor[h]);
                cor[h] = wmma_bf16(Am, Bm, cor[h]);
                cor[h] = wmma_bf16(Ah, Bm, cor[h]);
                cor[h] = wmma_bf16(Am, Bh, cor[h]);
                acc[h] = wmma_bf16(Ah, Bh, acc[h]);
            }
        }
        // relu per head, heads added in order (as the warp kernel); this lane:
        // query qi, blocks b0 + SEL_ROW(i, g)
        if (qi < nq) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int64_t b = b0 + SEL_ROW(i, g);
                if (b >= nb_q || b >= max_blocks)
                    continue;
                float score = 0.0f;
#pragma unroll
                for (int h = 0; h < IDX_HEADS; ++h) {
                    const float d = acc[h][i] + cor[h][i];
                    score += d > 0.0f ? d : 0.0f;
                }
                out[qi * max_blocks + b] = score;
            }
        }
    }
}

#else
__global__ void block_scores_wavepacked(const float*, const float*, const int*, int64_t, int64_t, int64_t, float*) {
    __trap();
}
#endif
