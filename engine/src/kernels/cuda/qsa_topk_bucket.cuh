// Exact coarse-to-fine selection for long, counted gfx1201 prompt batches.
// Included in qsa_select.cu's anonymous namespace. The coarse bin chooses a
// superset only. The exact 32-bit keys and weighted tail decide the result.
// Keep the exact order_key, weights, and lowest-index tie rule of the reference.
// A per-wave histogram bounds the number of survivors *before* compaction, so
// the second pass writes the ordered candidate list without global scratch.
template <int NT, int CAP>
__global__ void __launch_bounds__(NT)
    bucket_topk(const float *sc0, const int *steps, int64_t stride, int64_t cap, int *ids) {
    static_assert(NT % 32 == 0 && CAP % NT == 0);
    constexpr int NW = NT / 32, BINS = 512, PER = CAP / NT;
    __shared__ int hist[NW][BINS], count[BINS], wave[NW + 1], eqbase[NW + 1];
    __shared__ uint32_t keys[CAP], base;
    __shared__ int blocks[CAP], cut, nc, remaining;
    const int q = blockIdx.x, t = threadIdx.x, l = t & 31, w = t >> 5;
    const int *st = steps + q * kStepCount;
    const int nk = st[kStepNKv], nbid = st[kStepNBid], width = st[kStepWidth], tail = nk - R * nbid;
    int *dst = ids + (size_t)q * cap;
    if (nk <= width) {
        for (int j = t; j < nk; j += NT)
            dst[j] = j;
        return;
    }
    const float *sc = sc0 + (size_t)q * stride;
    const int nb = nbid + (tail != 0), nr = (nb + NT - 1) / NT, start = w * 32 * nr;
    // Clamp both tails to edge bins; a poor pivot can only cause fallback.
    if (!t) {
        const uint32_t s = order_key(sc[nbid / 2]) >> 18;
        base = s > 320 ? s - 320 : 0;
    }
    for (int b = l; b < BINS; b += 32)
        hist[w][b] = 0;
    __syncthreads();
    auto bin = [&](uint32_t x) {
        uint32_t h = x >> 18;
        return h < base ? 0 : min(BINS - 1, (int)(h - base));
    };
    for (int i = start + l; i < nb && i < start + 32 * nr; i += 32)
        atomicAdd(hist[w] + bin(order_key(sc[i])), 1);
    __syncthreads();
    const int tailbin = tail ? bin(order_key(sc[nbid])) : -1;
    for (int b = t; b < BINS; b += NT) {
        int total = 0;
#pragma unroll
        for (int j = 0; j < NW; ++j)
            total += hist[j][b];
        count[b] = R * total - (b == tailbin ? R - tail : 0);
    }
    __syncthreads();
    // Scan descending digits in parallel. One warp owns sixteen digits per lane.
    if (w == 0) {
        int local = 0;
#pragma unroll
        for (int i = 0; i < 16; ++i)
            local += count[BINS - 1 - 16 * l - i];
        int inc = local;
#pragma unroll
        for (int off = 1; off < 32; off *= 2) {
            int a = __shfl_up(inc, off);
            if (l >= off)
                inc += a;
        }
        int before = inc - local;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            int b = BINS - 1 - 16 * l - i;
            int after = before + count[b];
            if (before < width && after >= width)
                cut = b;
            before = after;
        }
    }
    __syncthreads();
    int subtotal = 0;
    for (int b = cut + l; b < BINS; b += 32)
        subtotal += hist[w][b];
#pragma unroll
    for (int off = 16; off; off /= 2)
        subtotal += __shfl_xor(subtotal, off);
    if (!l)
        wave[w] = subtotal;
    __syncthreads();
    if (!t) {
        int run = 0;
        for (int j = 0; j < NW; ++j) {
            int k = wave[j];
            wave[j] = run;
            run += k;
        }
        nc = run;
    }
    __syncthreads();
    // The following wide kernel checks this query-local sentinel. Input arrays and
    // other streams share no fallback flags. width > 0 here.
    if (nc > CAP) {
        if (!t)
            dst[0] = -1;
        return;
    }
    int wr = wave[w];
    for (int pos = start; pos < nb && pos < start + 32 * nr; pos += 32) {
        const int i = pos + l;
        const uint32_t k = i < nb ? order_key(sc[i]) : 0;
        const unsigned mask = __ballot_sync(0xffffffffu, i < nb && bin(k) >= cut);
        if (mask & (1u << l)) {
            int at = wr + __popc(mask & ((1u << l) - 1u));
            keys[at] = k;
            blocks[at] = i;
        }
        wr += __popc(mask);
    }
    if (!t)
        remaining = width;
    __syncthreads();
    uint32_t prefix = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        if (t < 256)
            count[t] = 0;
        __syncthreads();
        const uint32_t high = shift == 24 ? 0u : (~0u << (shift + 8));
        for (int i = t; i < nc; i += NT)
            if ((keys[i] & high) == prefix)
                atomicAdd(&count[(keys[i] >> shift) & 255], blocks[i] == nbid ? tail : R);
        __syncthreads();
        if (w == 0) {
            int local = 0, v[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                v[i] = count[255 - 8 * l - i];
                local += v[i];
            }
            int inc = local;
#pragma unroll
            for (int off = 1; off < 32; off *= 2) {
                int a = __shfl_up(inc, off);
                if (l >= off)
                    inc += a;
            }
            const int needed = remaining;
            int before = inc - local;
            int pick = -1, left = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                int after = before + v[i];
                if (before < needed && after >= needed) {
                    pick = 255 - 8 * l - i;
                    left = needed - before;
                }
                before = after;
            }
            if (pick >= 0) {
                cut = pick;
                remaining = left;
            }
        }
        __syncthreads();
        prefix |= (uint32_t)cut << shift;
        __syncthreads();
    }
    // remaining is the number of cells to take from the threshold ties.
    // Compaction above preserved block order, including across wave boundaries.
    const int count_eq = remaining;
    int equal = 0, above = 0;
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        int i = t * PER + j;
        if (i < nc) {
            int n = blocks[i] == nbid ? tail : R;
            equal += keys[i] == prefix ? n : 0;
            above += keys[i] > prefix ? n : 0;
        }
    }
    auto scan = [&](int v, int *sw) {
        int inc = v;
#pragma unroll
        for (int off = 1; off < 32; off *= 2) {
            int a = __shfl_up(inc, off);
            if (l >= off)
                inc += a;
        }
        if (l == 31)
            sw[w] = inc;
        __syncthreads();
        int prev = 0;
        for (int j = 0; j < w; ++j)
            prev += sw[j];
        return prev + inc - v;
    };
    int eb = scan(equal, eqbase), left = max(0, min(equal, count_eq - eb));
    int out = scan(above + left, wave);
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        int i = t * PER + j;
        if (i < nc) {
            const int b = blocks[i], n = b == nbid ? tail : R;
            int take = keys[i] > prefix ? n : keys[i] == prefix ? min(left, n) : 0;
            if (keys[i] == prefix)
                left -= take;
            for (int h = 0; h < take; ++h)
                dst[out++] = b * R + h;
        }
    }
}
