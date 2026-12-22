// Optional H100 prefill for native Qwen4 routed projections. Compute
// expert groups entirely on device, with up to eight rows in each MMA.
struct P1Prompt {
    const uint32_t *codes;
    const int32_t *band, *ids;
    const void *pre, *post, *s16;
    int bits, stride16, slots;
    int64_t id_step, x_step, x_slot;
    const float *x;
    float *y;
    size_t code_bytes;
};
struct P1Tile {
    int bits, off16, step, count;
    int rows[8];
};
struct P1Route {
    int expert, group, index, count;
};
// One partial tile per expert and at most 1024 / 8 full tiles.
constexpr int P1_MAX_TILES = 256 + 128;
struct P1Plan {
    P1Route route[1024];
    P1Tile tile[P1_MAX_TILES];
};

#ifdef P1_GGML_PREFILL
extern "C" cudaError_t p1_prefill(P1Prompt, int, char *, cudaStream_t);

static bool p1_prompt_supported(const ggml_tensor *dst) {
    const auto *x = dst->src[1], *ids = dst->src[2], *w = dst->src[0], *s16 = dst->src[3];
    const auto *pre = dst->src[4], *post = dst->src[5], *band = dst->src[8];
    const int K = pre->ne[0], N = post->ne[0];
    const auto *d = reinterpret_cast<const int32_t *>(dst->op_params);
    return dst->type == GGML_TYPE_F32 && ids->nb[0] == sizeof(int32_t) && ids->nb[1] % 4 == 0 &&
           x->nb[0] == sizeof(float) && x->nb[1] % 4 == 0 && x->nb[2] % 4 == 0 && ids->ne[1] > 8 && ids->ne[1] <= 128 &&
           ids->ne[0] == 8 && pre->ne[1] == 256 && post->ne[1] == 256 && (x->ne[1] == 1 || x->ne[1] == 8) &&
           x->ne[2] == ids->ne[1] && x->type == GGML_TYPE_F32 && ids->type == GGML_TYPE_I32 &&
           ((K == 2048 && N == 512) || (K == 512 && N == 2048)) && d[0] == 1 && d[1] == N && d[2] == 1 && d[3] == 1 &&
           d[4] == K && d[5] == 1 && !dst->src[6] && !dst->src[7] && pre->type == GGML_TYPE_F16 &&
           post->type == GGML_TYPE_F16 && s16->type == GGML_TYPE_F16 && s16->ne[0] == K / 16 && s16->ne[1] == 256 &&
           ggml_is_contiguous(pre) && ggml_is_contiguous(post) && ggml_is_contiguous(s16) && ggml_is_contiguous(w) &&
           ggml_is_contiguous(dst) &&
           (band ? (band->type == GGML_TYPE_I32 && ggml_is_contiguous(band) && band->ne[0] == 2 && band->ne[1] == 256)
                 : (w->ne[0] == K && w->ne[1] == N && w->ne[2] == 256 && w->nb[2] % 16 == 0));
}

static void p1_run_prefill(ggml_backend_cuda_context &ctx, ggml_tensor *dst) {
    const auto *x = dst->src[1], *ids = dst->src[2], *w = dst->src[0];
    const int K = dst->src[4]->ne[0];
    P1Prompt p{};
    p.code_bytes = ggml_nbytes(w);
    p.codes = static_cast<const uint32_t *>(w->data);
    p.band = dst->src[8] ? static_cast<const int32_t *>(dst->src[8]->data) : nullptr;
    p.ids = static_cast<const int32_t *>(ids->data);
    p.pre = dst->src[4]->data;
    p.post = dst->src[5]->data;
    p.s16 = dst->src[3]->data;
    p.bits = (int)w->type - (int)GGML_TYPE_TRL1 + 1;
    p.stride16 = w->nb[2] / 16;
    p.slots = 8 * ids->ne[1];
    p.id_step = ids->nb[1] / 4;
    p.x_step = x->nb[2] / 4;
    p.x_slot = x->ne[1] == 1 ? 0 : x->nb[1] / 4;
    p.x = static_cast<const float *>(x->data);
    p.y = static_cast<float *>(dst->data);
    ggml_cuda_pool_alloc<char> work(ctx.pool(), sizeof(P1Plan) + 512 + P1_MAX_TILES * (K * 16 + K / 2));
    CUDA_CHECK(p1_prefill(p, K, trellis_align256(work.ptr), ctx.stream()));
}

#else
namespace {
template <int K> __global__ void p1_plan(P1Plan *ws, P1Prompt p) {
    __shared__ int counts[256], starts[256], tiles;
    const int t = threadIdx.x;
    if (t < 256)
        counts[t] = 0;
    if (!t)
        tiles = 0;
    if (t < P1_MAX_TILES)
        ws->tile[t].bits = 0;
    __syncthreads();
    int e = 0, rank = 0;
    // Slot order inside an expert is irrelevant. Each output is scattered to
    // its own slot, and the split order depends only on the expert count.
    if (t < p.slots) {
        e = p.ids[(t / 8) * p.id_step + t % 8];
        if (unsigned(e) >= 256)
            asm volatile("trap;");
        rank = atomicAdd(counts + e, 1);
    }
    __syncthreads();
    if (t < 256 && counts[t])
        starts[t] = atomicAdd(&tiles, (counts[t] + 7) / 8);
    __syncthreads();
    if (t >= p.slots)
        return;
    const int count = counts[e], i = starts[e] + rank / 8;
    // Isolation fixes one 128-input split per row. Do not truncate the
    // actual expert count used to determine the number of live columns.
    ws->route[t] = {e, i, rank % 8, P1_ISOLATED_PREFILL ? 1 : count};
    auto &tile = ws->tile[i];
    tile.rows[rank % 8] = t;
    if (rank % 8)
        return;
    const int groups = (count + 7) / 8;
    const int splits = max(2, 16 / groups);
    // On H100 both supported shapes have fewer than two CTAs per SM
    // even at max_splits. Match split_kb for 1..64 rows. Larger groups
    // use the native 32-k-tile GEMM splits, encoded as step zero.
    tile.step = P1_ISOLATED_PREFILL ? 1 : (count > 64 ? 0 : (K / 128 + splits - 1) / splits);
    tile.count = min(8, count - rank);
    tile.bits = p.band ? p.band[2 * e] : p.bits;
    tile.off16 = p.band ? p.band[2 * e + 1] : e * p.stride16;
    if (tile.bits < 1 || tile.bits > 6 || tile.off16 < 0 ||
        size_t(tile.off16) * 16 + size_t(tile.bits) * 2048 * 512 / 8 > p.code_bytes)
        asm volatile("trap;");
}
template <int K, int TH>
__global__ void p1_prompt_in(const P1Plan *ws, P1Prompt p, __half *xf, float *xs, float scale) {
    __shared__ float tile[K / 32][33];
    const int t = blockIdx.x, w = threadIdx.x / 32, lane = threadIdx.x % 32;
    const auto r = ws->route[t];
    const __half *pre = static_cast<const __half *>(p.pre) + r.expert * K;
    const __half *sc = static_cast<const __half *>(p.s16) + r.expert * (K / 16);
    tq::rht_row_stages<K, TH, __half>(p.x + (t / 8) * p.x_step + (t % 8) * p.x_slot, nullptr, pre, 0, tile);
    static_assert(TH == K / 4);
    float v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
        v[i] = tile[4 * w + i][lane] * scale;
    xf += r.group * K * 8;
    xs += r.group * K / 8;
    if (P1_ISOLATED_PREFILL || r.count <= 64) {
        prep_block<float>(v, r.index, w, 1, nullptr, 0, sc, xf, xs);
    } else {
        // Native GEMM uses a single power-of-two scale for the whole row.
        __shared__ float mx[16];
        float a = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            v[i] *= __half2float(sc[8 * w + 2 * i + lane / 16]);
            a = fmaxf(a, fabsf(v[i]));
        }
        a = tq::warp_max(a);
        if (!lane)
            mx[w] = a;
        __syncthreads();
        a = mx[0];
#pragma unroll
        for (int i = 1; i < K / 128; ++i)
            a = fmaxf(a, mx[i]);
        int x2 = 0;
        frexpf(a > 0.f && a <= 3.e38f ? a : 1.f, &x2);
        const int exp = 14 - x2;
        if (!threadIdx.x)
            xs[r.index] = ldexpf(1.f, -exp);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            int k = 32 * i + lane;
            xf[w * 1024 + (k / 16) * 128 + r.index * 16 + tq::frag_pos(k % 16)] = __float2half_rn(ldexpf(v[i], exp));
        }
    }
}

template <int K, int TH> __global__ void p1_prompt_out(const P1Plan *ws, P1Prompt p, float scale) {
    __shared__ float tile[K / 32][33];
    const int t = blockIdx.x, lane = threadIdx.x % 32;
    const auto r = ws->route[t];
    const auto post = static_cast<const __half *>(p.post) + r.expert * K;
    float *y = p.y + t * K;
    tq::rht_row_stages<K, TH>(y, nullptr, (const float *)nullptr, 0, tile);
#pragma unroll
    for (int k = threadIdx.x; k < K; k += TH)
        y[k] = tile[k / 32][lane] * scale * __half2float(post[k]);
}

template <bool EXACT>
__device__ __forceinline__ void p1_prompt_chunk(const uint32_t *codes, const uint32_t *xf, int bits, uint32_t *sm,
                                                int w, float (&h)[4]) {
#define DECODE(B)                                                                                                      \
    case B:                                                                                                            \
        p1_span<B, true, EXACT>(codes, xf, sm + w * 64 * B, h);                                                        \
        break
    switch (bits) {
        DECODE(1);
        DECODE(2);
        DECODE(3);
        DECODE(4);
        DECODE(5);
        DECODE(6);
    }
#undef DECODE
}
template <int K, int N, int TH>
__global__ __launch_bounds__(TH, TH == 256 ? 6 : 8) void p1_prompt_product(const P1Plan *ws, P1Prompt p,
                                                                           const uint32_t *xf, const float *xs) {
    const int i = blockIdx.y, col = blockIdx.x;
    const auto &tile = ws->tile[i];
    const int bits = tile.bits;
    if (!bits)
        return;
    const int w = threadIdx.x / 32, lane = threadIdx.x % 32, q = lane % 4;
    constexpr int chunks = K / 128, warps = TH / 32;
    const uint32_t *codes = p.codes + 4LL * tile.off16 + col * 64 * chunks * bits;
    xf += i * K * 4;
    xs += i * K / 8;
    __shared__ uint32_t sm[warps * 64 * 6];
    __shared__ float4 z[chunks][32];
    const int step = P1_ISOLATED_PREFILL ? 1 : tile.step;
    // Complete GEMV chunks independently, preserving FMA order at the
    // original split boundaries. Large experts use four consecutive
    // chunks per FP32 MMA accumulator with offset-free exact decoding.
    if (step) {
#pragma unroll
        for (int chunk = w; chunk < chunks; chunk += warps) {
            float h[4] = {};
            p1_prompt_chunk<false>(codes + 64 * bits * chunk, xf + chunk * 512, bits, sm, w, h);
            const float2 sum = *reinterpret_cast<const float2 *>(xs + 16 * chunk + 8 + 2 * q);
            z[chunk][lane] = make_float4(fmaf(-1528.f, sum.x, h[0]), fmaf(-1528.f, sum.y, h[1]),
                                         fmaf(-1528.f, sum.x, h[2]), fmaf(-1528.f, sum.y, h[3]));
            if constexpr (chunks > warps)
                __syncwarp();
        }
    } else if (w < chunks / 4) {
        float h[4] = {};
#pragma unroll 1
        for (int j = 0; j < 4; ++j) {
            int c = w * 4 + j;
            p1_prompt_chunk<true>(codes + 64 * bits * c, xf + c * 512, bits, sm, w, h);
            __syncwarp();
        }
        z[w][lane] = make_float4(h[0], h[1], h[2], h[3]);
    }
    __syncthreads();
    if (w != 0)
        return;
    float4 total = {}, partial = {};
    if (step) {
        int next = step;
#pragma unroll
        for (int j = 0; j < chunks; ++j) {
            const float4 h = z[j][lane];
            const float2 sc = *reinterpret_cast<const float2 *>(xs + 16 * j + q * 2);
            partial.x = fmaf(h.x, sc.x, partial.x);
            partial.y = fmaf(h.y, sc.y, partial.y);
            partial.z = fmaf(h.z, sc.x, partial.z);
            partial.w = fmaf(h.w, sc.y, partial.w);
            if (j + 1 == chunks || j + 1 == next) {
                next += step;
                total.x += partial.x;
                total.y += partial.y;
                total.z += partial.z;
                total.w += partial.w;
                partial = {};
            }
        }
    } else {
#pragma unroll
        for (int j = 0; j < chunks / 4; ++j) {
            float4 h = z[j][lane];
            total.x += h.x;
            total.y += h.y;
            total.z += h.z;
            total.w += h.w;
        }
        const float2 scale = *reinterpret_cast<const float2 *>(xs + q * 2);
        total.x *= scale.x;
        total.y *= scale.y;
        total.z *= scale.x;
        total.w *= scale.y;
    }
    const int k = 16 * col + lane / 4;
    if (2 * q < tile.count) {
        float *y = p.y + N * tile.rows[2 * q] + k;
        y[0] = 0.25f * total.x;
        y[8] = 0.25f * total.z;
    }
    if (2 * q + 1 < tile.count) {
        float *y = p.y + N * tile.rows[2 * q + 1] + k;
        y[0] = 0.25f * total.y;
        y[8] = 0.25f * total.w;
    }
}

template <int K, int N> static cudaError_t p1_prefill_ops(P1Prompt p, char *work, cudaStream_t s) {
    auto *ws = reinterpret_cast<P1Plan *>(work);
    auto *xf = reinterpret_cast<__half *>(work + ((sizeof(P1Plan) + 255) / 256) * 256);
    auto *xs = reinterpret_cast<float *>(xf + P1_MAX_TILES * K * 8);
    auto e = cudaMemsetAsync(xf, 0, P1_MAX_TILES * (K * 16 + K / 2), s);
    if (e != cudaSuccess)
        return e;
    p1_plan<K><<<1, 1024, 0, s>>>(ws, p);
    if ((e = cudaGetLastError()) != cudaSuccess)
        return e;
    constexpr int TH = K == 2048 ? 256 : 128;
    p1_prompt_in<K, K / 4><<<p.slots, K / 4, 0, s>>>(ws, p, xf, xs, 1.f / std::sqrt(double(K)));
    if ((e = cudaGetLastError()) != cudaSuccess)
        return e;
    p1_prompt_product<K, N, TH>
        <<<dim3(N / 16, P1_MAX_TILES), TH, 0, s>>>(ws, p, reinterpret_cast<const uint32_t *>(xf), xs);
    if ((e = cudaGetLastError()) != cudaSuccess)
        return e;
    p1_prompt_out<N, N / 4><<<p.slots, N / 4, 0, s>>>(ws, p, 1.f / std::sqrt(double(N)));
    return cudaGetLastError();
}
} // namespace

extern "C" cudaError_t p1_prefill(P1Prompt p, int k, char *work, cudaStream_t s) {
    return k == 2048 ? p1_prefill_ops<2048, 512>(p, work, s) : p1_prefill_ops<512, 2048>(p, work, s);
}

#endif
