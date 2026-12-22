// Bias, top-k, top-p and distribution sampling for native P1 server requests.
struct sampler_batch {
    const int *ids[8];
    const float *values[8], *uniform[8];
    int *tokens[8], *candidates[8];
    float *logits[8], *probs[8];
};
__global__ void sampler_bias(const float *inputs, float *out, const __grid_constant__ sampler_batch b) {
    const int row = blockIdx.y;
    const int col = blockIdx.x * 256 + threadIdx.x;
    float bias = 0.0f;
#pragma unroll
    for (int k = 0; k < 5; k++)
        if (b.ids[row][k] == col)
            bias = b.values[row][k];
    const int i = row * 248320 + col;
    out[i] = inputs[i] + bias;
}

// The native 20-column softmax uses one warp. The subsequent cumsum scans
// four terms per lane, then adds the prefix of the earlier groups. Preserve
// the subtraction of each local sum from its inclusive prefix.
__device__ __forceinline__ float sample_cdf(float x, float &prob) {
    float weight = expf(x - warp_reduce_max(x));
    prob = weight * (1.0f / warp_reduce_sum(weight));
    int lane = threadIdx.x;
    int start = lane & ~3;
    float total = 0.0f, local = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        total += __shfl_sync(0xffffffffu, prob, start + j);
        if (j == (lane & 3))
            local = total;
    }
    float s = __shfl_sync(0xffffffffu, total, (lane & 7) * 4);
    s = warp_prefix_inclusive_sum(s);
    return local + (__shfl_sync(0xffffffffu, s, lane >> 2) - total);
}

__global__ void sample_top_p(const float *inputs, const int *top, const __grid_constant__ sampler_batch b) {
    const int row = blockIdx.x, lane = threadIdx.x;
    int id = lane < 20 ? top[20 * row + lane] : -1;
    float x = id >= 0 ? inputs[248320 * row + id] : -INFINITY;
    // Same bitonic sorting network as ggml CUDA, including strict
    // comparisons on ties and padding positions after valid -inf logits.
#pragma unroll
    for (int k = 2; k <= 32; k *= 2) {
#pragma unroll
        for (int j = k / 2; j > 0; j /= 2) {
            int other = __shfl_xor_sync(0xffffffffu, id, j);
            float y = __shfl_xor_sync(0xffffffffu, x, j);
            bool high = bool(lane & k) == bool(lane & j);
            if (high ? (id < 0 || (other >= 0 && x < y)) : (other < 0 || (id >= 0 && x > y))) {
                id = other;
                x = y;
            }
        }
    }
    float prob;
    float cdf = sample_cdf(x, prob);
    bool keep = lane < 20 && 0.95f - cdf > 0.0f;
    int cutoff = min(__popc(__ballot_sync(0xffffffffu, keep)), 19);
    x += (keep || lane == cutoff) ? 0.0f : -INFINITY;
    cdf = sample_cdf(x, prob);
    int count = __popc(__ballot_sync(0xffffffffu, lane < 20 && cdf - *b.uniform[row] > 0.0f));
    if (lane < 20) {
        b.candidates[row][lane] = id;
        b.logits[row][lane] = x;
        b.probs[row][lane] = prob;
        if (lane == 20 - max(count, 1))
            *b.tokens[row] = id;
    }
}

int try_sampler(ggml_backend_cuda_context *ctx, ggml_cgraph *graph, int i) {
    auto n = graph->nodes + i;
    const int batch = n[0]->ne[1] - 1;
    // The EOS-enabled chain reads the logits view directly. The fixed-length
    // chain inserts five operators to mask the model's five stop tokens.
    constexpr int count = 41;
    if (i + 2 >= graph->n_nodes || (n[2]->op != GGML_OP_FILL && n[2]->op != GGML_OP_RESHAPE))
        return 0;
    const bool biased = n[2]->op == GGML_OP_FILL;
    const int skip = biased ? 0 : 5;
    const int row_size = count - skip;
    if (batch < 1 || batch > 8 || i + row_size * batch >= graph->n_nodes || !shape(n[0], 248320, batch + 1) ||
        !shape(n[0]->src[0], 248320, batch))
        return 0;
    for (int j = 0; j < 8; ++j)
        if (ggml_get_op_params_i32(n[0], j) != (j == 3))
            return 0;
    // Match one entire native sampler graph per sequence. An alternative
    // sampler chain, reordered view, or unaccounted output falls back.
    struct node_spec {
        ggml_op op;
        int src0, src1 = -1, src2 = -1;
    };
    constexpr node_spec specs[] = {
        {GGML_OP_VIEW, -1},         {GGML_OP_FILL, 0},         {GGML_OP_RESHAPE, 1},     {GGML_OP_SET_ROWS, -1, -1, 2},
        {GGML_OP_RESHAPE, 3},       {GGML_OP_ADD, 0, 4},       {GGML_OP_RESHAPE, 5},     {GGML_OP_TOP_K, 6},
        {GGML_OP_RESHAPE, 7},       {GGML_OP_RESHAPE, 6},      {GGML_OP_GET_ROWS, 9, 7}, {GGML_OP_RESHAPE, 10},
        {GGML_OP_ARGSORT, 11},      {GGML_OP_GET_ROWS, 8, 12}, {GGML_OP_RESHAPE, 13},    {GGML_OP_RESHAPE, 11},
        {GGML_OP_GET_ROWS, 15, 12}, {GGML_OP_RESHAPE, 16},     {GGML_OP_SOFT_MAX, 17},   {GGML_OP_CUMSUM, 18},
        {GGML_OP_SCALE, 19},        {GGML_OP_UNARY, 20},       {GGML_OP_SUM, 21},        {GGML_OP_CLAMP, 22},
        {GGML_OP_SCALE, 23},        {GGML_OP_CPY, 23},         {GGML_OP_RESHAPE, 21},    {GGML_OP_SET_ROWS, 24, 25, 26},
        {GGML_OP_RESHAPE, 27},      {GGML_OP_LOG, 28},         {GGML_OP_ADD, 17, 29},    {GGML_OP_RESHAPE, 30},
        {GGML_OP_SOFT_MAX, 31},     {GGML_OP_CUMSUM, 32},      {GGML_OP_SUB, 33},        {GGML_OP_UNARY, 34},
        {GGML_OP_SUM, 35},          {GGML_OP_CLAMP, 36},       {GGML_OP_SCALE, 37},      {GGML_OP_CPY, 38},
        {GGML_OP_GET_ROWS, 14, 39}};
    static_assert(sizeof(specs) / sizeof(specs[0]) == count);
    int indexes[1 + count * 8] = {i}, outputs[6 * 8];
    ggml_op ops[1 + count * 8] = {GGML_OP_PAD};
    sampler_batch b{};
    bool overlaps = false;
    for (int row = 0; row < batch; row++) {
        // Use the same logical indices for the common sampler tail. Without
        // a mask, reshape 6 consumes the view in place of the biased sum.
        const int first = 1 + row * row_size;
        ggml_tensor *r[count] = {};
        r[5] = n[first];
        for (int k = 0; k < row_size; k++) {
            const int j = k == 0 ? 0 : k + skip;
            r[j] = n[first + k];
            indexes[first + k] = i + first + k;
            auto s = specs[j];
            ops[first + k] = s.op;
            if (r[j]->op != s.op || (s.src0 >= 0 && r[j]->src[0] != r[s.src0]) ||
                (s.src1 >= 0 && r[j]->src[1] != r[s.src1]) || (s.src2 >= 0 && r[j]->src[2] != r[s.src2]))
                return 0;
        }
        auto params = [&r](int j, float a, float b) {
            return ggml_get_op_params_f32(r[j], 0) == a && ggml_get_op_params_f32(r[j], 1) == b;
        };
        if (biased) {
            if (ggml_get_op_params_f32(r[1], 0) != 0.0f || !shape(r[3], 1, 248320) || !shape(r[3]->src[0], 1, 5) ||
                !shape(r[3]->src[1], 5, 1, GGML_TYPE_I32))
                return 0;
            b.ids[row] = (const int *)r[3]->src[1]->data;
            b.values[row] = (const float *)r[3]->src[0]->data;
        }
        if (r[0]->src[0] != n[0] || r[0]->view_offs != row * 248320 * sizeof(float) || !shape(r[0], 248320) ||
            !shape(r[6], 248320) || !shape(r[7], 20, 1, GGML_TYPE_I32) ||
            ggml_get_op_params_i32(r[12], 0) != GGML_SORT_ORDER_DESC || !shape(r[13], 1, 20, GGML_TYPE_I32) ||
            !shape(r[17], 20) || !params(18, 1, 0) || r[18]->src[1] || r[18]->src[2] || !params(20, -1, 0.95f) ||
            ggml_get_unary_op(r[21]) != GGML_UNARY_OP_STEP || !params(23, 0, 19) || !params(24, 0, 1) ||
            !shape(r[25], 1, 1, GGML_TYPE_I32) || !shape(r[27], 1, 20) || !shape(r[30], 20) || !params(32, 1, 0) ||
            r[32]->src[1] || r[32]->src[2] || !shape(r[32], 20) || !shape(r[34]->src[1], 1) ||
            ggml_get_unary_op(r[35]) != GGML_UNARY_OP_STEP || !params(37, 1, 20) || !params(38, -1, 20) ||
            !shape(r[39], 1, 1, GGML_TYPE_I32) || !shape(r[40], 1, 1, GGML_TYPE_I32))
            return 0;
        // ggml_cast has a self-reference at src[1]. The graph counts it
        // as a use, but ggml_can_fuse_subgraph_ext only counts later
        // readers. Check both edges here and exempt the casts below.
        for (int k : {25, 39}) {
            if (r[k]->src[1] != r[k] || (r[k]->flags & GGML_TENSOR_FLAG_OUTPUT) ||
                ggml_node_get_use_count(graph, i + first + k - skip) != 2)
                return 0;
        }
        int j = 0;
        for (int k : {13, 25, 30, 32, 39, 40})
            outputs[6 * row + j++] = i + first + k - skip;
        for (int k : {13, 30, 32, 40})
            overlaps |= !disjoint(r[k], n[0]->src[0], k == 40 ? 1 : 20, 248320 * batch);
        b.uniform[row] = (const float *)r[34]->src[1]->data;
        b.tokens[row] = (int *)r[40]->data;
        b.candidates[row] = (int *)r[13]->data;
        b.logits[row] = (float *)r[30]->data;
        b.probs[row] = (float *)r[32]->data;
    }
    if (!ggml_can_fuse_subgraph_ext(graph, indexes, 1 + batch * row_size, ops, outputs, batch * 6))
        return 0;
    ggml_tensor input = *n[0]->src[0], top = *n[8 - skip];
    ggml_cuda_pool_alloc<float> scratch(ctx->pool());
    if (biased || overlaps) {
        scratch.alloc(batch * 248320);
        if (biased)
            sampler_bias<<<dim3(248320 / 256, batch), 256, 0, ctx->stream()>>>((const float *)input.data, scratch.ptr,
                                                                               b);
        else
            CUDA_CHECK(cudaMemcpyAsync(scratch.ptr, input.data, batch * 248320 * sizeof(float),
                                       cudaMemcpyDeviceToDevice, ctx->stream()));
        input.data = scratch.ptr;
    }
    ggml_cuda_pool_alloc<int> ids(ctx->pool(), batch * 20);
    top.data = ids.ptr;
    top.src[0] = &input;
    top.ne[1] = batch;
    top.nb[2] = top.nb[3] = batch * top.nb[1];
    // The native radix selector keeps the lowest IDs at the cutoff.
    // Above it, the native atomic gather leaves tie order unspecified.
    ggml_cuda_op_top_k(*ctx, &top);
    sample_top_p<<<batch, 32, 0, ctx->stream()>>>((const float *)input.data, ids.ptr, b);
    return batch * row_size;
}
