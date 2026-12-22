// Inserted in libtrellis/src/gemv.cu. One CTA owns all K chunks for
// 16 outputs. This avoids the split counters, global partials, and final
// cross-CTA reduction. Keep the existing prepared activation representation,
// packed codes, decode arithmetic, and split order.
template <int B, bool MULTI, bool EXACT = false>
__device__ __forceinline__ void p1_span(const uint32_t *codes, const uint32_t *xf, uint32_t *sm, float (&h)[4]) {
    const int lane = threadIdx.x % 32;
    constexpr int words = 8 * B;
    const tq::Plan<B> plan(lane);
    uint32_t raw[8];
    if constexpr (B == 2 || B == 4) {
        // The 8-symbol span for a lane is a half-word or one word.
        // Its rolling-window prefix comes from the previous word in the ring.
#pragma unroll
        for (int d = 0; d < 8; ++d) raw[d] = codes[d * words + lane * B / 4];
    } else {
        const uint32_t addr = __cvta_generic_to_shared(sm);
#pragma unroll
        for (int u = lane; u < 2 * words; u += 32) tq::cp16s(addr + 16 * u, codes + 4 * u);
        tq::cp_commit();
    }
    uint2 x[8];
#pragma unroll
    for (int d = 0; d < 8; ++d) x[d] = *reinterpret_cast<const uint2*>(xf + 64 * d + 2 * (MULTI ? lane : (lane & 3)));
    if constexpr (B != 2 && B != 4) {
        tq::cp_wait<0>();
        __syncwarp();
    }
#pragma unroll
    for (int d = 0; d < 8; ++d) {
        uint32_t w[2 * tq::Plan<B>::ANCH], af[4];
        if constexpr (B == 2) {
            // Lanes 2i and 2i+1 both load word i. The preceding lane
            // supplies i-1 for even lanes and i itself for odd lanes.
            w[0] = raw[d];
            w[1] = __shfl_sync(0xffffffffu, raw[d], (lane + 31) % 32);
        } else if constexpr (B == 4) {
            w[0] = 0;
            w[1] = w[2] = raw[d];
            w[3] = __shfl_sync(0xffffffffu, raw[d], (lane + 31) % 32);
        } else {
#pragma unroll
            for (int p = 0; p < tq::Plan<B>::ANCH; ++p) {
                w[2*p]     = sm[d * words + plan.lo[p]];
                w[2*p + 1] = sm[d * words + plan.hi[p]];
            }
        }
        if constexpr (EXACT) tq::decode_exact<B, 1>(w, plan, TQ_INT8_MULT, af);
        else tq::decode_frag<B, 1>(w, plan, TQ_INT8_MULT, af);
        mma16816(h, af, x[d].x, x[d].y);
    }
}

template <int B>
__device__ __forceinline__ void p1_chunk(const uint32_t *codes, const uint32_t *xf, uint32_t *sm, float (&g)[4]) {
    float h[4] = {};
    p1_span<B, false>(codes, xf, sm, h);
    g[0] = h[0];
    g[1] = h[2];
    g[2] = h[1];
    g[3] = h[3];
}

template <bool MOE, int BITS>
__device__ __forceinline__ void p1_decode(const uint32_t *codes, const uint32_t *xf, uint32_t *sm,
                                          int bits, int chunk, float (&g)[4]) {
    if constexpr (!MOE) {
        p1_chunk<BITS>(codes, xf, sm + chunk * 64 * BITS, g);
    } else {
#define P1_WIDTH(B) case B: p1_chunk<B>(codes, xf, sm + chunk * 64 * B, g); break
        switch (bits) {
            P1_WIDTH(1);
            P1_WIDTH(2);
            P1_WIDTH(3);
            P1_WIDTH(4);
            P1_WIDTH(5);
            P1_WIDTH(6);
        }
#undef P1_WIDTH
    }
}

template <bool MOE, int CHUNKS, int BITS, int STEP, bool PAIRED = false>
__device__ __forceinline__ void p1_body(const MoeArgs& ma, int bits) {
    tq::launch_dependents();
    const Args& a = ma.base;
    // Consecutive CTAs cycle through routed slots. This spreads the
    // short-lived follower CTAs across SMs when several tokens share a route.
    const int u = MOE ? blockIdx.x : blockIdx.y;
    const int col = MOE ? blockIdx.y : blockIdx.x;
    const int w = threadIdx.x / 32, lane = threadIdx.x % 32;
    const uint32_t *codes = a.codes;
    if constexpr (MOE && !PAIRED) {
        const int e = ma.ids[u];
        if (ma.expert_band) {
            const int2 band = reinterpret_cast<const int2*>(ma.expert_band)[e];
            bits = band.x;
            codes += 4LL * band.y;
        } else {
            codes += e * ma.codes_stride_w;
        }
    } else if constexpr (!MOE) {
        bits = BITS;
    }
    extern __shared__ __align__(16) uint32_t sm[];
    if constexpr (MOE && P1_TWIN > 1) {
        uint32_t packed = u * 0x01010101u;
        if (PAIRED || gridDim.x > 8) packed = reinterpret_cast<const uint32_t*>(a.xs + u * ma.xs_step_f)[4];
        if (packed == P1_FOLLOWER) return;
        // With two members use columns 0 and 1 of the MMA. With four use
        // 0, 2, 4, 6 to put all useful results in the even accumulators.
        constexpr int lanes = P1_TWIN == 2 ? 4 : 8;
        const int input = (packed >> (8 * ((lane / lanes) % P1_TWIN))) & 255;
        const int output = (packed >> (8 * (lane % P1_TWIN))) & 255;
        constexpr int width = 16 * P1_TWIN;
        // Gate/up use two independent chunks per warp to amortize slot
        // lookup. Keep independent scratch and the original summation order.
        constexpr int passes = PAIRED ? 2 : 1;
        __shared__ float tmp[CHUNKS][width];
        // Specialize the common widths once for both passes. Consecutive
        // chunks share a warp, but the reduction still visits 0..CHUNKS-1.
        auto project = [&](auto width_tag) {
            constexpr int B = decltype(width_tag)::value;
#pragma unroll
            for (int pass = 0; pass < passes; ++pass) {
                const int chunk = w * passes + pass;
                const uint32_t *weights = codes + (CHUNKS * col + chunk) * 64 * (B ? B : bits);
                const uint32_t *xf = a.xf + input * ma.xf_step_w + chunk * 512;
                const float *xs = a.xs + output * ma.xs_step_f + chunk * 16;
                const float scale = xs[0], sum = xs[8];
                float g[4] = {};
                if constexpr (B) p1_chunk<B>(weights, xf, sm + chunk * 64 * B, g);
                else p1_decode<true, BITS>(weights, xf, sm, bits, chunk, g);
                if ((lane & 3) < P1_TWIN) {
                    const int i = lane / 4 + 16 * (lane % P1_TWIN);
                    const bool odd = P1_TWIN == 2 && (lane & 1);
                    tmp[chunk][i]     = fmaf(-1528.f, sum, odd ? g[2] : g[0]) * scale;
                    tmp[chunk][i + 8] = fmaf(-1528.f, sum, odd ? g[3] : g[1]) * scale;
                }
            }
        };
        if (__builtin_expect(bits == 2, 1)) project(std::integral_constant<int, 2>{});
        else if (bits == 3) project(std::integral_constant<int, 3>{});
        else if (bits == 4) project(std::integral_constant<int, 4>{});
        else project(std::integral_constant<int, 0>{});
        __syncthreads();
        if (threadIdx.x < width) {
            float total = 0;
#pragma unroll
            for (int i = 0; i < CHUNKS; ++i) total += tmp[i][threadIdx.x];
            const int dest = (packed >> (8 * (threadIdx.x / 16))) & 255;
            // Slots filled with the first member are padding.
            if (threadIdx.x < 16 || dest != u)
                static_cast<float*>(a.out)[(dest * a.nt + col) * 16 + lane % 16] = 0.25f * total;
        }
        return;
    }
    codes += (CHUNKS * col + w) * 64 * bits;
    const uint32_t *xf = a.xf + u * ma.xf_step_w + w * 512;
    const float *xs = a.xs + u * ma.xs_step_f + w * 16;
    const float scale = xs[0], sum = xs[8];
    float g[4] = {};
    p1_decode<MOE, BITS>(codes, xf, sm, bits, w, g);
    __syncthreads();
    float (*result)[16] = reinterpret_cast<float (*)[16]>(sm);
    float *scales = reinterpret_cast<float*>(sm + 16 * CHUNKS);
    if ((lane & 3) == 0) {
        const float left  = fmaf(-1528.0f, sum, g[0]);
        const float right = fmaf(-1528.0f, sum, g[1]);
        if constexpr (STEP == 1) {
            result[w][lane / 4]     = left * scale;
            result[w][lane / 4 + 8] = right * scale;
        } else {
            result[w][lane / 4]     = left;
            result[w][lane / 4 + 8] = right;
            if (lane == 0) scales[w] = scale;
        }
    }
    __syncthreads();
    if (threadIdx.x < 16) {
        float total = 0;
#pragma unroll
        for (int i = 0; i < CHUNKS; i += STEP) {
            if constexpr (STEP == 1) {
                total += result[i][lane];
            } else {
                float partial = 0;
#pragma unroll
                for (int j = i; j < i + STEP && j < CHUNKS; ++j) {
                    partial = fmaf(result[j][lane], scales[j], partial);
                }
                total += partial;
            }
        }
        static_cast<float*>(a.out)[(u * a.nt + col) * 16 + lane] = 0.25f * total;
    }
}

template <bool MOE, int CHUNKS, int BITS, int STEP>
__global__ __launch_bounds__(32 * CHUNKS, CHUNKS <= 8 ? 4 : 32 / CHUNKS)
void p1_k(const __grid_constant__ MoeArgs ma, int bits) {
    p1_body<MOE, CHUNKS, BITS, STEP>(ma, bits);
}

template <bool MOE, int CHUNKS, int BITS, int STEP>
bool p1_launch(const MoeArgs& ma, int bits, int used, cudaStream_t s) {
    constexpr int bytes = 256 * CHUNKS * BITS;
    static_assert(bytes <= 49152 && 32 * CHUNKS <= 1024);
    const dim3 grid = MOE ? dim3(used, ma.base.nt) : dim3(ma.base.nt, used);
    p1_k<MOE, CHUNKS, BITS, STEP><<<grid, 32 * CHUNKS, bytes, s>>>(ma, bits);
    return true;
}

template <int CHUNKS, int STEP>
bool p1_dense(const MoeArgs& ma, int bits, cudaStream_t s) {
    switch (bits) {
        case 4: return p1_launch<false, CHUNKS, 4, STEP>(ma, bits, 1, s);
        case 5: return p1_launch<false, CHUNKS, 5, STEP>(ma, bits, 1, s);
        case 6: return p1_launch<false, CHUNKS, 6, STEP>(ma, bits, 1, s);
        default: return false;
    }
}

template <bool MOE>
bool p1_dispatch(const MoeArgs& ma, int bits, int used, cudaStream_t s) {
    const Args& a = ma.base;
    if (a.rows != 1 || a.sk != 1 || a.sn != a.kt || a.mult != TQ_INT8_MULT ||
        a.out_type != TQ_F32 || a.had || a.post || a.nt > 512) return false;
    const int chunks = a.kt / 8;
    if constexpr (MOE) {
        if (a.kb != 8 || used % 8 || used > P1_SLOT_LIMIT || reinterpret_cast<uintptr_t>(ma.expert_band) % alignof(int2)) return false;
        if (chunks == 16 && a.nt == 32) return p1_launch<true, 16, 6, 1>(ma, bits, used, s);
        if (chunks == 4 && a.nt == 128) return p1_launch<true, 4, 6, 1>(ma, bits, used, s);
    } else {
        if (a.kb == 8) {
            if (chunks == 2) return p1_dense<2, 1>(ma, bits, s);
            if (chunks == 4) return p1_dense<4, 1>(ma, bits, s);
            if (chunks == 16) return p1_dense<16, 1>(ma, bits, s);
        }
        if (a.kb == 24 && chunks == 16) return p1_dense<16, 3>(ma, bits, s);
        if (a.kb == 16 && chunks == 32) return p1_dense<32, 2>(ma, bits, s);
    }
    return false;
}

// The old prep and projection launches ran twice, one per side. Map each
// side to a separate CTA axis to share a launch and expose more parallelism.
__global__ void __launch_bounds__(1024) p1_prepare_pair(const __grid_constant__ P1Pair pair, uint32_t *work,
                                                      int64_t xstep, int64_t stride, int32_t *flat) {
    const int u = blockIdx.y, b = blockIdx.z, e = p1_slot_id(pair.ids, u, stride);
    // The down projection reads a compact ID array. Write it while preparing
    // the gate instead of launching a separate gather for the strided view.
    if (flat && b == 0 && threadIdx.x == 0) flat[u] = e;
    const auto& a = pair.side[b];
    // Eight experts per side. Each slot needs 16 chunks, each of 512
    // 32-bit activation words and 16 scale/sum words (single-row format).
    const int slot = gridDim.y * b + u;
    const __half *pre = static_cast<const __half*>(a.pre) + e * a.pre_stride;
    const __half *s16 = static_cast<const __half*>(a.s16) + e * a.s16_stride;
    __half *xf = reinterpret_cast<__half*>(work + slot * 8192);
    float *xs = reinterpret_cast<float*>(work + 2 * gridDim.y * 8192 + slot * 256);
    __shared__ float tile[64][33];
    tq::rht_row_stages<2048, 1024, __half>(pair.x + (u / 8) * xstep, nullptr, pre, 0, tile);
    const int lane = threadIdx.x % 32, w = threadIdx.x / 32;
    if (w < 16) {
        float v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = tile[4 * w + i][lane] * 0.02209708691207961f;
        prep_block<float, true>(v, 0, w, 1, nullptr, 0, s16, xf, xs);
    }
    // Use idle warps to prepare routing metadata concurrently with packing.
    if constexpr (P1_TWIN > 1) {
        if (w == 16) p1_partners(pair.ids, u, e, xs, stride);
        if (threadIdx.x == 0 && gridDim.y <= 8) reinterpret_cast<uint32_t*>(xs)[4] = u * 0x01010101u;
    }
    // Only positions 0 and 8 are live in one row's sums/scales.
    if (threadIdx.x == 17 * 32) {
        int2 &info = reinterpret_cast<int2*>(xs)[1];
        if (a.band) info = reinterpret_cast<const int2*>(a.band)[e];
        else info = make_int2(a.bits, e * a.code_stride / 16);
    }
}

// Five 256-thread CTAs on H100 leave enough registers to avoid spilling.
constexpr int P1_PAIR_THREADS = P1_TWIN > 1 ? 256 : 512;
__global__ void __launch_bounds__(P1_PAIR_THREADS, (P1_TWIN > 1 ? 5 : 3))
p1_project_pair(const __grid_constant__ P1Pair pair, uint32_t *work) {
    const int u = blockIdx.x, b = blockIdx.z;
    const auto& side = pair.side[b];
    MoeArgs ma{};
    Args& a = ma.base;
    a.nt = 32;
    a.xf = work + b * gridDim.x * 8192;
    ma.xf_step_w = 8192;
    a.xs = reinterpret_cast<float*>(work + 2 * gridDim.x * 8192 + b * gridDim.x * 256);
    ma.xs_step_f = 256;
    const int2 info = reinterpret_cast<const int2*>(a.xs + u * 256)[1];
    a.codes = side.codes + 4LL * info.y;
    a.out = side.out;
    p1_body<true, 16, 6, 1, true>(ma, info.x);
}
