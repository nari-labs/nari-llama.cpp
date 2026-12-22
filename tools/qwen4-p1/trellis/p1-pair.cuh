// Shared by the GGML and libtrellis translation units.
// Retain one split policy for a batch of eight-expert tokens.
constexpr int P1_EXPERT_BATCH = 0x4000;

struct P1Pair {
    const int32_t *ids;
    const float *x;
    struct {
        const uint32_t *codes;
        const int32_t *band;
        const void *pre;
        const void *s16;
        int64_t code_stride, pre_stride, s16_stride;
        int bits;
        float *out;
    } side[2];
};

#ifdef P1_GGML_MOE
extern "C" int p1_moe_pair_strided(const P1Pair*, void*, int, int64_t, cudaStream_t, int64_t, int32_t*);

static __global__ void p1_flatten_ids(int32_t *flat, const int32_t *src, int64_t stride) {
    const int slot = threadIdx.x;
    flat[slot] = src[(slot / 8) * stride + slot % 8];
}

static bool p1_gate_up(ggml_backend_cuda_context & ctx, ggml_tensor * gate, ggml_tensor * up, int32_t *flat_dst) {
    // This CTA reduction uses one split per 128 inputs. With 4 column
    // blocks and 8 experts the native split policy chooses it above 128 SMs.
    if (ggml_cuda_info().devices[ctx.device].nsm <= 128) return false;
    const ggml_tensor * x = gate->src[1], *ids = gate->src[2];
    if (x->ne[1] != 1 || ids->ne[0] != 8 || x != up->src[1] || ids != up->src[2]) return false;
    P1Pair pair{};
    pair.x = static_cast<const float*>(x->data);
    pair.ids = static_cast<const int32_t*>(ids->data);
    const int slots = ids->ne[0] * ids->ne[1];
    for (int i = 0; i < 2; ++i) {
        ggml_tensor * dst = i ? up : gate;
        const ggml_tensor * w = dst->src[0], *s16 = dst->src[3], *pre = dst->src[4];
        const ggml_tensor * post = dst->src[5], *band = dst->src[8];
        const int32_t * d = reinterpret_cast<const int32_t*>(dst->op_params);
        if (pre->ne[0] != 2048 || post->ne[0] != 512 || pre->type != GGML_TYPE_F16 ||
            d[3] != 1 || d[4] != 2048 || (band && reinterpret_cast<uintptr_t>(band->data) % 8)) return false;
        auto & a = pair.side[i];
        a.codes = static_cast<const uint32_t*>(w->data);
        a.band = band ? static_cast<const int32_t*>(band->data) : nullptr;
        a.bits = band ? 0 : ((int) w->type - (int) GGML_TYPE_TRL1 + 1);
        a.code_stride = band ? 0 : w->nb[2];
        a.s16 = s16->data;
        a.s16_stride = s16->nb[1] / 2;
        a.pre = pre->data;
        a.pre_stride = pre->nb[1] / 2;
        a.out = static_cast<float*>(dst->data);
    }
    ggml_cuda_pool_alloc<char> wbuf(ctx.pool(), 2 * slots * (8192 + 256) * 4 + 256);
    TRELLIS_CHECK(p1_moe_pair_strided(&pair, trellis_align256(wbuf.ptr), slots, x->nb[2] / sizeof(float),
                                      ctx.stream(), ids->nb[1] / sizeof(int32_t), flat_dst));
    return true;
}
#endif
