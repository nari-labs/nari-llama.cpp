// Eight sequences, each output permutation spans two 4096-element blocks.
__global__ __launch_bounds__(1024) void p1_hc_mix(const float *x, const float *normalized, float gain, float *y,
                                                  const float *post, const int32_t *idx) {
    __shared__ float tile[256][33];
    const int t = threadIdx.x, lane = t % 32;
    const int row = blockIdx.x * 8192;
    int index[8];
    float scale[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int k = t + 1024 * i;
        index[i] = idx[k];
        scale[i] = post[k];
        float v = x[row + k];
#pragma unroll
        for (int h = 1; h < 32; h *= 2) {
            const float other = __shfl_xor_sync(0xffffffffu, v, h);
            v = lane & h ? other - v : v + other;
        }
        tile[k / 32][lane] = v;
    }
    __syncthreads();
    // Each half of the intermediate tile gets a separate 4,096-point
    // Hadamard. The output permutation can cross the two halves.
    float v[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] = tile[32 * i + lane][t / 32];
#pragma unroll
        for (int h = 1; h < 32; h *= 2) {
            const float other = __shfl_xor_sync(0xffffffffu, v[i], h);
            v[i] = lane & h ? other - v[i] : v[i] + other;
        }
    }
#pragma unroll
    for (int d = 1; d <= 2; d *= 2) {
#pragma unroll
        for (int i = 0; i < 8; ++i)
            if (!(d & i)) {
                float a = v[i], b = v[i + d];
                v[i] = a + b;
                v[i + d] = a - b;
            }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i)
        tile[i * 32 + lane][t / 32] = v[i];
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 8; ++i)
        tile[t / 32 + 32 * i][lane] = (tile[t / 32 + 32 * i][lane] * 0.015625f) * scale[i];
    __syncthreads();
#pragma unroll
    for (int l = 0; l < 2; l++) {
        float acc = 0;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            int i = 2 * j + l;
            float gate = tile[index[i] / 32][index[i] % 32];
            // Match the fork's fast-math sigmoid and four-term FMA order.
            acc += normalized[row + t + i * 1024] * (__fdividef(1.0f, 1.0f + __expf(-gate)));
        }
        y[blockIdx.x * 2048 + t + l * 1024] = acc * gain;
    }
}

extern "C" bool p1_trellis_hc(ggml_backend_cuda_context &ctx, ggml_tensor *gate, ggml_tensor *mixed) {
    const trellis_op o(gate);
    if (o.T != 8 || o.rows_kind != 1 || o.rows_block != 4096 || o.N != 8192 || !o.pout || o.cols_block != 256 ||
        o.cols_kind != 1 || o.K != 256)
        return false;
    cudaStream_t stream = ctx.stream();
    const tq_matrix m = o.matrix();
    ggml_cuda_pool_alloc<float> ybuf(ctx.pool(), (size_t)o.N * o.T);
    const size_t wsb = tq_gemv_workspace_bytes(o.K, o.N, o.T);
    ggml_cuda_pool_alloc<char> wbuf(ctx.pool(), wsb + 256);
    char *ws = trellis_align256(wbuf.ptr);
    TRELLIS_CHECK(p1_gemv_rows(o.T, o.x->nb[1] / sizeof(float), &m, (const float *)o.x->data,
                               o.pin != nullptr ? (const int32_t *)o.pin->data : nullptr, o.cols_block,
                               (const float *)o.pre->data, ybuf.ptr, TQ_F32, nullptr, 0, ws, wsb, stream));
    p1_hc_mix<<<8, 1024, 0, stream>>>(ybuf.ptr, (const float *)mixed->src[0]->data, ggml_get_op_params_f32(mixed, 0),
                                      (float *)mixed->data, (const float *)o.post->data, (const int32_t *)o.pout->data);
    CUDA_CHECK(cudaGetLastError());
    return true;
}
