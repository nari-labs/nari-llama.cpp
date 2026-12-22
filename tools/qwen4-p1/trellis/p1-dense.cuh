template <int CHUNKS, int STEP>
__device__ __forceinline__ float4 p1_sum_dense(const float4 *parts, const float *xs, int q, int lane) {
    float4 total = {};
#pragma unroll
    for (int j = 0; j < CHUNKS; j += STEP) {
        float4 curr = {};
#pragma unroll
        for (int k = 0; k < STEP && j + k < CHUNKS; ++k) {
            float4 z = parts[(j + k) * 32 + lane];
            if constexpr (STEP == 1)
                curr = z;
            else {
                const auto c = *reinterpret_cast<const float2 *>(xs + 16 * (j + k) + q * 2);
                curr.x = fmaf(z.x, c.x, curr.x);
                curr.y = fmaf(z.y, c.y, curr.y);
                curr.z = fmaf(z.z, c.x, curr.z);
                curr.w = fmaf(z.w, c.y, curr.w);
            }
        }
        total.x += curr.x;
        total.y += curr.y;
        total.z += curr.z;
        total.w += curr.w;
    }
    return total;
}
// Activation tiles and scale vectors have eight allocated rows for any
// batch of 2-8. MMA columns are independent. Store only live outputs,
// including the final unpaired column for an odd number of sequences.
template <int B, int CHUNKS, int STEP, bool GROUP>
__global__ __launch_bounds__(CHUNKS * 32, CHUNKS > 8 ? 1 : 4) void p1_dense8(const __grid_constant__ Multi matrices) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    int m = 0;
    if constexpr (GROUP) {
#pragma unroll
        for (int i = 1; i < MAX_GROUP; ++i)
            if (i < matrices.n && blockIdx.x >= matrices.cb0[i] * 8)
                m = i;
    }
    const Args &a = matrices.a[m];
    const int col = blockIdx.x - (GROUP ? 8 * matrices.cb0[m] : 0);
    constexpr int words = 8 * B;
    const uint32_t *codes = a.codes + (col * CHUNKS + warp) * 64 * B;
    const uint32_t *xf = a.xf + warp * 512;
    const float *xs = a.xs + warp * 16;
    extern __shared__ __align__(16) uint32_t sm[];
    uint32_t *data = sm + warp * 64 * B;
    const uint32_t addr = __cvta_generic_to_shared(data);
    const tq::Plan<B> plan(lane);
    uint32_t raw[8];
    if constexpr (B == 4) {
#pragma unroll
        for (int d = 0; d < 8; ++d)
            raw[d] = codes[d * words + lane];
    } else {
#pragma unroll
        for (int u = lane; u < 2 * words; u += 32)
            tq::cp16s(addr + 16 * u, codes + 4 * u);
        tq::cp_commit();
    }
    const int q = lane & 3;
    const float2 sum = *reinterpret_cast<const float2 *>(xs + 8 + q * 2);
    const float2 scale = *reinterpret_cast<const float2 *>(xs + q * 2);
    uint2 x[8];
#pragma unroll
    for (int d = 0; d < 8; ++d)
        x[d] = *reinterpret_cast<const uint2 *>(xf + 64 * d + lane * 2);
    if constexpr (B != 4) {
        tq::cp_wait<0>();
        __syncwarp();
    }
    float h[4] = {};
#pragma unroll
    for (int d = 0; d < 8; ++d) {
        uint32_t w[2 * tq::Plan<B>::ANCH], af[4];
        if constexpr (B == 4) {
            w[0] = 0;
            w[1] = w[2] = raw[d];
            w[3] = __shfl_sync(0xffffffffu, raw[d], (lane + 31) % 32);
        } else {
#pragma unroll
            for (int j = 0; j < tq::Plan<B>::ANCH; ++j) {
                w[2 * j] = data[d * words + plan.lo[j]];
                w[2 * j + 1] = data[d * words + plan.hi[j]];
            }
        }
        tq::decode_frag<B, 1>(w, plan, TQ_INT8_MULT, af);
        mma16816(h, af, x[d].x, x[d].y);
    }
    float4 v = make_float4(fmaf(-1528.f, sum.x, h[0]), fmaf(-1528.f, sum.y, h[1]), fmaf(-1528.f, sum.x, h[2]),
                           fmaf(-1528.f, sum.y, h[3]));
    if (STEP == 1 || (STEP == 0 && a.kb == 8)) {
        v.x *= scale.x;
        v.y *= scale.y;
        v.z *= scale.x;
        v.w *= scale.y;
    }
    // A warp may place partials in code storage used by another warp.
    __syncthreads();
    float4 *parts = reinterpret_cast<float4 *>(sm);
    parts[warp * 32 + lane] = v;
    __syncthreads();
    // Match the split boundaries and accumulation order of gemv_body.
    if (warp == 0) {
        float4 total;
        if constexpr (STEP == 0) {
            // Grouped projections can have different split sizes at the same input width.
            total = a.kb == 8 ? p1_sum_dense<CHUNKS, 1>(parts, a.xs, q, lane)
                              : p1_sum_dense<CHUNKS, 3>(parts, a.xs, q, lane);
        } else {
            total = p1_sum_dense<CHUNKS, STEP>(parts, a.xs, q, lane);
        }
        if (2 * q < a.rows) {
            float *out = static_cast<float *>(a.out) + col * 16 + (lane >> 2) + 2 * q * a.out_stride;
            out[0] = 0.25f * total.x;
            out[8] = 0.25f * total.z;
            if (2 * q + 1 < a.rows) {
                out[a.out_stride] = 0.25f * total.y;
                out[8 + a.out_stride] = 0.25f * total.w;
            }
        }
    }
}
template <int C, int S, bool G> bool p1_launch8(const Multi &m, int bits, cudaStream_t s) {
    constexpr int T = C * 32;
    const int n = m.cb0[m.n] * 8;
#define P1_DENSE8(B)                                                                                                   \
    case B:                                                                                                            \
        p1_dense8<B, C, S, G><<<n, T, C * 256 * B, s>>>(m);                                                            \
        return true
    switch (bits) {
        P1_DENSE8(4);
        P1_DENSE8(5);
        P1_DENSE8(6);
    default:
        return false;
    }
#undef P1_DENSE8
}
template <bool G> bool p1_dispatch8(const Multi &m, int bits, cudaStream_t s) {
    const auto &a = m.a[0];
    if (a.rows < 2 || a.rows > 8)
        return false;
    bool mixed = false;
    for (int i = 0; i < m.n; i++) {
        const auto &z = m.a[i];
        if (z.kb != a.kb) {
            if (!G || a.kt != 128 || (z.kb != 8 && z.kb != 24) || (a.kb != 8 && a.kb != 24))
                return false;
            mixed = true;
        }
        if (z.rows != a.rows || z.kt != a.kt || z.nt % 8 || z.nt > 512 || z.sk != 1 || z.sn != a.kt || z.mult != TQ_INT8_MULT ||
            z.out_type != TQ_F32 || z.post || z.had)
            return false;
    }
    if constexpr (!G) {
        if (a.kt == 16 && a.kb == 8)
            return p1_launch8<2, 1, false>(m, bits, s);
        if (a.kt == 32 && a.kb == 8)
            return p1_launch8<4, 1, false>(m, bits, s);
        if (a.kt == 256 && a.kb == 16)
            return p1_launch8<32, 2, false>(m, bits, s);
    } else {
        if (mixed)
            return p1_launch8<16, 0, true>(m, bits, s);
        if (a.kt == 128 && a.kb == 8)
            return p1_launch8<16, 1, true>(m, bits, s);
        if (a.kt == 128 && a.kb == 24)
            return p1_launch8<16, 3, true>(m, bits, s);
    }
    return false;
}
