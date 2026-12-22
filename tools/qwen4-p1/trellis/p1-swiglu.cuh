// Fuse the shared and routed 512-wide SwiGLU paths with preparation
// of the down projection. Keep all nine Hadamard stages in order.
namespace {
template<int N>
__device__ __forceinline__ void p1_butterfly(float &v, int lane) {
#pragma unroll
    for (int h = 1; h < N; h *= 2) {
        const float other = __shfl_xor_sync(0xffffffffu, v, h);
        v = (lane & h) ? other - v : v + other;
    }
}

template<bool MOE>
__global__ void p1_swiglu512(const float *gate, const float *up, const int32_t *ids,
                             const void *post_g, const void *post_u, const void *pre_d,
                             float c, const __half *scales, __half *xf, float *xs,
                             int *counters, int count) {
    const int row = blockIdx.y, tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    const int e = MOE ? ids[row] : 0;
    // Each routed slot owns its own preparation buffer. Shared expert
    // activations for up to eight rows occupy a single MMA fragment.
    if constexpr (MOE) {
        xf += row * 4096;
        xs += row * 64;
        scales += e * 32;
    }
    if (row == 0) clear_counters(counters, count);
    const int i = tid % 16, j = tid / 16, k = 32 * i + j;
    float postg, postu, pred;
    if constexpr (MOE) {
        postg = __half2float(static_cast<const __half*>(post_g)[e * 512 + k]);
        postu = __half2float(static_cast<const __half*>(post_u)[e * 512 + k]);
        pred = __half2float(static_cast<const __half*>(pre_d)[e * 512 + k]);
    } else {
        postg = static_cast<const float*>(post_g)[k];
        postu = static_cast<const float*>(post_u)[k];
        pred = static_cast<const float*>(pre_d)[k];
    }
    __shared__ float sg[16][33], su[16][33];
    float g = gate[row * 512 + tid], u = up[row * 512 + tid];
    p1_butterfly<32>(g, lane);
    p1_butterfly<32>(u, lane);
    sg[warp][lane] = g;
    su[warp][lane] = u;
    __syncthreads();
    // Transpose so the remaining four stages fit in each half-warp.
    g = sg[i][j];
    u = su[i][j];
    p1_butterfly<16>(g, lane);
    p1_butterfly<16>(u, lane);
    g = g * c * postg;
    u = u * c * postu;
    sg[i][j] = (g / (1.f + expf(-g))) * u * pred;
    __syncthreads();
    g = sg[warp][lane];
    p1_butterfly<32>(g, lane);
    sg[warp][lane] = g;
    __syncthreads();
    g = sg[i][j];
    p1_butterfly<16>(g, lane);
    sg[i][j] = g;
    __syncthreads();
    if constexpr (MOE && P1_TWIN > 1) {
        if (warp == 4) p1_partners(ids, row, e, xs);
    }
    if (warp < 4) {
        float v[4];
#pragma unroll
        for (int t = 0; t < 4; ++t) v[t] = sg[warp * 4 + t][lane] * c;
        prep_block<float, true>(v, MOE ? 0 : row, warp, 1, nullptr, 0, scales, xf, xs);
    }
}
} // namespace

extern "C" int p1_shared_swiglu(const tq_matrix *m, const float *gate, const float *up, const float *post_g,
                                const float *post_u, const float *pre_d, float c, int rows, float *out,
                                const float *post, int flags, char *w, cudaStream_t s) {
    const Layout l = layout(m->K, m->N, rows);
    const int count = (m->N / 16 + W4 - 1) / W4;
    p1_swiglu512<false><<<dim3(1, rows), 512, 0, s>>>(
        gate, up, nullptr, post_g, post_u, pre_d, c, static_cast<const __half*>(m->block_scale),
        reinterpret_cast<__half*>(w + l.xf), reinterpret_cast<float*>(w + l.xs), reinterpret_cast<int*>(w + l.counters),
        count);
    if (cudaError_t e = cudaGetLastError()) return tq::check(e, "P1 shared SwiGLU");
    return gemv_prepared(m, rows, w, l, out, TQ_F32, m->N, post, flags, s);
}
