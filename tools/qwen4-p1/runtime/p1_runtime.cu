// nari-llama.cpp overlay for native NariQ Qwen4 decode.
#include "common.cuh"
#include "ggml-impl.h"
#include "fusion.cuh"
#include "rope.cuh"
#include "dsv4-hc.cuh"
#include "unary.cuh"
#include "topk-moe.cuh"
#include "top-k.cuh"
#include <dlfcn.h>

namespace {
// Match the 256-thread mmvf kernel's accumulation and reduction order.
template <int width> __device__ __forceinline__ float project(const nv_bfloat162 *w, const float2 *x) {
    constexpr int pairs = width / 2;
    const int t = threadIdx.x;
    float sum = 0;
#pragma unroll
    for (int j = 0; j < pairs; j += 256) {
        const float2 v = __bfloat1622float2(w[t + j]);
        sum = fmaf(v.x, x[t + j].x, sum);
        sum = fmaf(v.y, x[t + j].y, sum);
    }
    __shared__ float partial[8];
    sum = warp_reduce_sum(sum);
    if (t % 32 == 0)
        partial[t / 32] = sum;
    __syncthreads();
    return warp_reduce_sum<8>(partial[t % 8]);
}

__global__ void hc_down(const nv_bfloat162 *down, const nv_bfloat162 *inject, const float2 *x, float *y, float *side) {
    const int row = blockIdx.x;
    x += blockIdx.y * 4096;
    y += blockIdx.y * 256;
    const float sum = project<8192>(row < 256 ? down + 4096 * row : inject + 4096 * (row - 256), x);
    if (!threadIdx.x) {
        if (row < 256)
            y[row] = ggml_cuda_op_silu_single(sum * 0.25f);
        else
            side[4 * blockIdx.y + row - 256] = sum;
    }
}

// Reuse each BF16 weight pair across several tokens. The final warp reduces
// the independent accumulators in groups of eight.
template <int N>
__global__ __launch_bounds__(256) void hc_group(const nv_bfloat162 *down, const nv_bfloat162 *inject, const float2 *x,
                                                float *y, float *side) {
    const int row = blockIdx.x, tid = threadIdx.x;
    const int token = blockIdx.y * N;
    const nv_bfloat162 *w = row < 256 ? down + row * 4096 : inject + (row - 256) * 4096;
    float sums[N] = {};
#pragma unroll 4
    for (int j = 0; j < 4096; j += 256) {
        const float2 v = __bfloat1622float2(w[j + tid]);
#pragma unroll
        for (int i = 0; i < N; i++) {
            const float2 inp = x[(token + i) * 4096 + j + tid];
            sums[i] = fmaf(v.x, inp.x, sums[i]);
            sums[i] = fmaf(v.y, inp.y, sums[i]);
        }
    }
    __shared__ float partial[N][8];
#pragma unroll
    for (int i = 0; i < N; i++) {
        float s = warp_reduce_sum(sums[i]);
        if (!(tid % 32))
            partial[i][tid / 32] = s;
    }
    __syncthreads();
    if (tid < 32) {
        int i = (tid / 8) % N;
        float sum = warp_reduce_sum<8>(partial[i][tid % 8]);
        if (tid < N * 8 && tid % 8 == 0) {
            if (row < 256)
                y[(token + i) * 256 + row] = ggml_cuda_op_silu_single(sum * 0.25f);
            else
                side[(token + i) * 4 + row - 256] = sum;
        }
    }
}

// Keep a stable allocation for captured graph replays. The ordinary ggml
// allocator may reuse these outputs before the second projection node.
template <int elements> struct pending_projection {
    cudaStream_t stream = nullptr;
    const ggml_cgraph *graph = nullptr;
    const ggml_tensor *output = nullptr;
    float *buffer = nullptr;

    bool ready(cudaStream_t st) {
        if (buffer)
            return st == stream;
        cudaStreamCaptureStatus capture;
        CUDA_CHECK(cudaStreamIsCapturing(st, &capture));
        if (capture != cudaStreamCaptureStatusNone)
            return false;
        CUDA_CHECK(cudaMalloc(&buffer, elements * sizeof(float)));
        stream = st;
        return true;
    }
};

__global__ void ssm_pair(const nv_bfloat162 *wa, const nv_bfloat162 *wb, const float2 *x, const float *bias,
                         const float *scale, float *gate, float *beta) {
    const int row = blockIdx.x % 32;
    x += 1024 * blockIdx.y;
    gate += 32 * blockIdx.y;
    beta += 32 * blockIdx.y;
    const bool first = blockIdx.x < 32;
    const float sum = project<2048>((first ? wa : wb) + row * 1024, x);
    if (threadIdx.x)
        return;
    if (first) {
        const float z = sum + bias[row];
        gate[row] = (z > 20.0f ? z : log1pf(expf(z))) * scale[row];
    } else {
        beta[row] = 1.0f / (1.0f + expf(-sum));
    }
}

bool shape(const ggml_tensor *v, int width, int rows = 1, ggml_type type = GGML_TYPE_F32) {
    return v && v->type == type && v->ne[0] == width && v->ne[1] == rows && v->ne[2] == 1 && v->ne[3] == 1 &&
           ggml_is_contiguous(v) && (uintptr_t)v->data % 16 == 0;
}

bool tensor3(const ggml_tensor *v, int a, int b, int c) {
    return v && v->ne[0] == a && v->ne[1] == b && v->ne[2] == c && v->ne[3] == 1 && v->type == GGML_TYPE_F32 &&
           ggml_is_contiguous(v) && (uintptr_t)v->data % 16 == 0;
}

bool tensor4(const ggml_tensor *v, int a, int b, int d) {
    return v && v->ne[0] == a && v->ne[1] == b && v->ne[2] == 1 && v->ne[3] == d && v->type == GGML_TYPE_F32 &&
           ggml_is_contiguous(v) && (uintptr_t)v->data % 16 == 0;
}

bool decode_batch(ggml_cgraph *graph, int count) {
    if (count == 1)
        return true;
    if (count < 2 || count > 8)
        return false;
    for (int i = 0; i < graph->n_nodes; i++) {
        auto node = graph->nodes[i];
        if (node->op != GGML_OP_GATED_DELTA_NET)
            continue;
        auto q = node->src[0];
        return q->ne[2] == 1 && q->ne[3] == count;
    }
    return false;
}

bool factor(const ggml_tensor *v, float scale) {
    return ggml_get_op_params_f32(v, 0) == scale && ggml_get_op_params_f32(v, 1) == 0.0f;
}

__device__ __forceinline__ float rms4(float4 x, float eps) {
    const float a = x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w;
    return rsqrtf(warp_reduce_sum(a) / 128.0f + eps);
}

// One warp owns a complete 128-element head. Each lane advances four
// independent 3-tap states, folds in the current token, then normalizes Q/K.
__global__ void conv_qkv(float *state, const float *x, const float4 *weights, float4 *q, float4 *k, float4 *v,
                         float eps, float scale) {
    const int group = blockIdx.x;
    state += 24576 * blockIdx.y;
    x += 8192 * blockIdx.y;
    q += 512 * blockIdx.y;
    k += 512 * blockIdx.y;
    v += 2048 * blockIdx.y;
    const int base = 128 * group + 4 * threadIdx.x;
    float values[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int col = base + i;
        const float a = state[col * 3], b = state[col * 3 + 1], c = state[col * 3 + 2], d = x[col];
        const float4 w = weights[col];
        float t = __fmul_rn(a, w.x);
        t = __fmaf_rn(b, w.y, t);
        t = __fmaf_rn(c, w.z, t);
        t = __fmaf_rn(d, w.w, t);
        values[i] = ggml_cuda_op_silu_single(t);
        state[col * 3] = b;
        state[col * 3 + 1] = c;
        state[col * 3 + 2] = d;
    }
    float4 z = make_float4(values[0], values[1], values[2], values[3]);
    if (group >= 32) {
        v[base / 4 - 1024] = z;
    } else {
        const float s = rms4(z, eps);
        (group < 16 ? q : k)[(base / 4) % 512] =
            make_float4((z.x * s) * scale, (z.y * s) * scale, (z.z * s) * scale, (z.w * s) * scale);
    }
}

bool disjoint(const ggml_tensor *a, const ggml_tensor *b, size_t na, size_t nb) {
    auto pa = (uintptr_t)a->data, pb = (uintptr_t)b->data;
    return pa + na * sizeof(float) <= pb || pb + nb * sizeof(float) <= pa;
}

int try_conv(ggml_backend_cuda_context *ctx, ggml_cgraph *graph, int i) {
    auto n = graph->nodes + i;
    const int batch = n[0]->ne[2];
    if (batch < 1 || batch > 8 || i + 23 >= graph->n_nodes || !tensor3(n[0], 4, 8192, batch) ||
        !tensor3(n[0]->src[0], 3, 8192, batch) || ggml_get_op_params_i32(n[0], 0) != 0)
        return 0;
    const int indexes[] = {i, i + 1, i + 3, i + 15, i + 16, i + 17, i + 18, i + 19, i + 20, i + 21, i + 22, i + 23};
    const int outputs[] = {i + 3, i + 19, i + 22, i + 23};
    const ggml_op ops[] = {GGML_OP_CONCAT, GGML_OP_VIEW,     GGML_OP_CPY,      GGML_OP_SSM_CONV,
                           GGML_OP_UNARY,  GGML_OP_VIEW,     GGML_OP_RMS_NORM, GGML_OP_SCALE,
                           GGML_OP_VIEW,   GGML_OP_RMS_NORM, GGML_OP_SCALE,    GGML_OP_VIEW};
    if (!ggml_can_fuse_subgraph_ext(graph, indexes, 12, ops, outputs, 4))
        return 0;
    // Recurrent state remapping is empty in single-sequence decode.
    if (n[2]->op != GGML_OP_VIEW)
        return 0;
    for (int j = 4; j < 15; ++j) {
        if (!ggml_is_empty(n[j]) && n[j]->op != GGML_OP_RESHAPE && n[j]->op != GGML_OP_VIEW)
            return 0;
    }
    auto state = n[0]->src[0], x = n[0]->src[1], w = n[15]->src[1];
    auto q = n[19], k = n[22], v = n[23];
    if (x->type != GGML_TYPE_F32 || x->ne[0] != 1 || x->ne[1] != 8192 || x->nb[1] != sizeof(float) ||
        x->ne[2] != batch || x->nb[2] != 8192 * sizeof(float) || n[1]->src[0] != n[0] ||
        n[1]->view_offs != sizeof(float) || n[1]->nb[1] != 4 * sizeof(float) || n[3]->src[0] != n[1] ||
        n[3]->data != state->data || !shape(n[3], 24576, batch) || n[15]->src[0] != n[0] || !shape(w, 4, 8192) ||
        n[15]->src[2] || n[16]->src[0] != n[15] || ggml_get_unary_op(n[16]) != GGML_UNARY_OP_SILU ||
        n[17]->src[0] != n[16] || n[18]->src[0] != n[17] || n[19]->src[0] != n[18] || n[20]->src[0] != n[16] ||
        n[21]->src[0] != n[20] || n[22]->src[0] != n[21] || n[23]->src[0] != n[16] || n[17]->view_offs != 0 ||
        n[20]->view_offs != 2048 * sizeof(float) || n[23]->view_offs != 4096 * sizeof(float) ||
        !tensor4(q, 128, 16, batch) || !tensor4(k, 128, 16, batch) || v->type != GGML_TYPE_F32 || v->ne[0] != 128 ||
        v->ne[1] != 32 || v->ne[2] != 1 || v->ne[3] != batch || v->nb[0] != sizeof(float) ||
        v->nb[1] != 128 * sizeof(float) || v->nb[3] != 8192 * sizeof(float))
        return 0;
    if (!disjoint(q, x, batch * 2048, batch * 8192) || !disjoint(k, x, batch * 2048, batch * 8192) ||
        (!disjoint(v, x, batch * 8192 - 4096, batch * 8192) && v->data != (float *)x->data + 4096))
        return 0;
    const float scale = ggml_get_op_params_f32(q, 0), eps = ggml_get_op_params_f32(n[18], 0);
    if (!factor(k, scale) || !factor(q, scale) || ggml_get_op_params_f32(n[21], 0) != eps)
        return 0;
    conv_qkv<<<dim3(64, batch), 32, 0, ctx->stream()>>>((float *)state->data, (float *)x->data, (float4 *)w->data,
                                                        (float4 *)q->data, (float4 *)k->data, (float4 *)v->data, eps,
                                                        scale);
    return 23;
}

__global__ void residual_norm(const float4 *input, const float4 *residual, const float *gate, const float4 *gamma,
                              float4 *y, float4 *norm, float eps) {
    const int i = blockIdx.x * 512 + threadIdx.x;
    const float4 a = input[512 * (blockIdx.x / 4) + threadIdx.x], b = residual[i], g = gamma[i % 2048];
    const float p = 2.0f * (1.0f / (1.0f + expf(-0.25f * gate[blockIdx.x])));
    const float4 z = make_float4(a.x * p + b.x, a.y * p + b.y, a.z * p + b.z, a.w * p + b.w);
    y[i] = z;
    __shared__ float shared[16];
    float squares = z.x * z.x + z.y * z.y + z.z * z.z + z.w * z.w;
    const float s = rsqrtf(block_reduce<block_reduce_method::SUM, 512>(squares, shared) / 2048.0f + eps);
    norm[i] = make_float4((z.x * s) * g.x, (z.y * s) * g.y, (z.z * s) * g.z, (z.w * s) * g.w);
}

bool try_post_norm(ggml_backend_cuda_context *ctx, ggml_cgraph *graph, int i, const float *gate, int batch) {
    auto n = graph->nodes + i;
    if (!ggml_can_fuse_subgraph(graph, i, {GGML_OP_RMS_NORM, GGML_OP_MUL}, {i + 1}) || n[0]->src[0] != n[-1] ||
        n[1]->src[0] != n[0] || !shape(n[1]->src[1], 2048, 4) || !tensor3(n[1], 2048, 4, batch))
        return false;
    auto v = n[-1]->src[0], residual = n[-1]->src[1];
    if (!disjoint(v, n[1], batch * 2048, batch * 8192) || !disjoint(v, n[-1], batch * 2048, batch * 8192) ||
        !disjoint(n[1], n[-1], batch * 8192, batch * 8192) ||
        (residual->data != n[1]->data && !disjoint(residual, n[1], batch * 8192, batch * 8192)))
        return false;
    residual_norm<<<4 * batch, 512, 0, ctx->stream()>>>((float4 *)v->data, (float4 *)residual->data, gate,
                                                        (float4 *)n[1]->src[1]->data, (float4 *)n[-1]->data,
                                                        (float4 *)n[1]->data, ggml_get_op_params_f32(n[0], 0));
    return true;
}

__global__ void norm_gate(const float4 *x, const float4 *weight, const float4 *gate, float4 *y, float eps) {
    const int i = blockIdx.x * 32 + threadIdx.x;
    const float4 a = x[i], b = weight[threadIdx.x], g = gate[i];
    const float s = rms4(a, eps);
    y[i] =
        make_float4(((a.x * s) * b.x) * (1.0f / (1.0f + expf(-g.x))), ((a.y * s) * b.y) * (1.0f / (1.0f + expf(-g.y))),
                    ((a.z * s) * b.z) * (1.0f / (1.0f + expf(-g.z))), ((a.w * s) * b.w) * (1.0f / (1.0f + expf(-g.w))));
}

int try_norm_gate(ggml_backend_cuda_context *ctx, ggml_cgraph *graph, int i) {
    auto n = graph->nodes + i;
    const int batch = n[0]->ne[3];
    if (batch < 1 || batch > 8 || i + 4 >= graph->n_nodes)
        return 0;
    const int indexes[] = {i, i + 1, i + 3, i + 4}, outputs[] = {i + 4};
    const ggml_op ops[] = {GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_UNARY, GGML_OP_MUL};
    if (!tensor4(n[0]->src[0], 128, 32, batch) || !ggml_can_fuse_subgraph_ext(graph, indexes, 4, ops, outputs, 1) ||
        n[1]->src[0] != n[0] || !shape(n[1]->src[1], 128) || n[2]->op != GGML_OP_VIEW || n[3]->src[0] != n[2] ||
        !tensor4(n[2], 128, 32, batch) || ggml_get_unary_op(n[3]) != GGML_UNARY_OP_SIGMOID || n[4]->src[0] != n[1] ||
        n[4]->src[1] != n[3] || !tensor4(n[4], 128, 32, batch))
        return 0;
    norm_gate<<<32 * batch, 32, 0, ctx->stream()>>>((float4 *)n[0]->src[0]->data, (float4 *)n[1]->src[1]->data,
                                                    (float4 *)n[2]->data, (float4 *)n[4]->data,
                                                    ggml_get_op_params_f32(n[0], 0));
    return 4;
}

__device__ __forceinline__ float dot2048(const float2 *weight, const float2 *x) {
    const int tid = threadIdx.x;
    float sum = 0;
#pragma unroll
    for (int j = 0; j < 1024; j += 256) {
        const float2 w = weight[tid + j], v = x[tid + j];
        sum = fmaf(w.x, v.x, sum);
        sum = fmaf(w.y, v.y, sum);
    }
    __shared__ float partial[8];
    sum = warp_reduce_sum(sum);
    if (!(tid % 32))
        partial[tid / 32] = sum;
    __syncthreads();
    sum = warp_reduce_sum<8>(partial[tid % 8]);
    return sum;
}

__global__ void shared_gate(const float2 *weight, const float2 *x, const float4 *shared, const float4 *routed,
                            float4 *out) {
    const int batch = blockIdx.x;
    const float projection = dot2048(weight, x + 1024 * batch);
    const float gate = 1.0f / (1.0f + expf(-projection));
#pragma unroll
    for (int i = threadIdx.x; i < 512; i += 256) {
        const int idx = batch * 512 + i;
        const float4 a = shared[idx], b = routed[idx];
        out[idx] = make_float4(__fmul_rn(a.x, gate) + b.x, __fmul_rn(a.y, gate) + b.y, __fmul_rn(a.z, gate) + b.z,
                               __fmul_rn(a.w, gate) + b.w);
    }
}

thread_local const ggml_tensor *decode_router = nullptr;

int try_greedy(ggml_backend_cuda_context *, ggml_cgraph *, int);
// One dilated 4-tap convolution per channel, with the same two-pair FMA
// reduction as the stock BF16 mmvf path. A block owns 32 channels. Stage
// the state locally to coalesce reads and writes of the nine history slots.
__global__ void ple_step(float *history, const float *x, const nv_bfloat162 *w, float *out) {
    const int row = 32 * blockIdx.x;
    const int t = threadIdx.x;
    __shared__ float states[32 * 9];
    states[t] = history[row * 9 + t];
    __syncthreads();
    if (t < 32) {
        const int channel = (row + t) % 8192;
        const float2 a = __bfloat1622float2(w[2 * channel]);
        const float2 b = __bfloat1622float2(w[2 * channel + 1]);
        const float next = x[row + t];
        const float pair0 = fmaf(a.y, states[9 * t + 3], __fmul_rn(a.x, states[9 * t]));
        const float pair1 = fmaf(b.y, next, __fmul_rn(b.x, states[9 * t + 6]));
        out[row + t] = ggml_cuda_op_silu_single(pair0 + pair1);
        states[9 * t] = next;
    }
    __syncthreads();
    history[row * 9 + t] = states[t + (t % 9 == 8 ? -8 : 1)];
}

int try_ple(ggml_backend_cuda_context *ctx, ggml_cgraph *graph, int i) {
    auto n = graph->nodes + i;
    const int batch = n[0]->ne[2];
    if (batch < 1 || batch > 8 || i + 11 >= graph->n_nodes || !tensor3(n[0], 10, 8192, batch))
        return 0;
    const int indexes[] = {i, i + 1, i + 3, i + 4, i + 5, i + 6, i + 7, i + 8, i + 9, i + 10, i + 11};
    const int outputs[] = {i + 3, i + 11};
    const ggml_op ops[] = {GGML_OP_CONCAT, GGML_OP_VIEW,    GGML_OP_CPY,     GGML_OP_RESHAPE,
                           GGML_OP_IM2COL, GGML_OP_RESHAPE, GGML_OP_MUL_MAT, GGML_OP_PERMUTE,
                           GGML_OP_CONT,   GGML_OP_RESHAPE, GGML_OP_UNARY};
    if (!ggml_can_fuse_subgraph_ext(graph, indexes, 11, ops, outputs, 2))
        return 0;
    auto history = n[0]->src[0], x = n[0]->src[1], w = n[7]->src[0], out = n[11];
    if (ggml_get_op_params_i32(n[0], 0) != 0 || !tensor3(history, 9, 8192, batch) || x->type != GGML_TYPE_F32 ||
        x->ne[0] != 1 || x->ne[1] != 8192 || x->ne[2] != batch || x->ne[3] != 1 || x->nb[1] != sizeof(float) ||
        x->nb[2] != 8192 * sizeof(float) || n[1]->src[0] != n[0] || n[1]->view_offs != sizeof(float) ||
        n[1]->nb[1] != 10 * sizeof(float) || n[1]->nb[2] != 81920 * sizeof(float) || n[2]->op != GGML_OP_VIEW ||
        n[3]->src[0] != n[1] || n[3]->src[1] != n[2] || n[3]->data != history->data || !shape(n[3], 73728, batch) ||
        n[4]->src[0] != n[0] || !tensor3(n[4], 10, 1, 8192 * batch) || n[5]->src[1] != n[4] ||
        !tensor3(n[5], 4, 1, 8192 * batch) || ggml_get_op_params_i32(n[5], 0) != 1 ||
        ggml_get_op_params_i32(n[5], 2) != 0 || ggml_get_op_params_i32(n[5], 4) != 3 ||
        ggml_get_op_params_i32(n[5], 6) != 0 || n[6]->src[0] != n[5] || n[6]->ne[0] != 4 || n[6]->ne[1] != 1 ||
        n[6]->ne[2] != 8192 || n[6]->ne[3] != batch || n[7]->src[1] != n[6] || w->type != GGML_TYPE_BF16 ||
        w->ne[0] != 4 || w->ne[1] != 1 || w->ne[2] != 8192 || w->ne[3] != 1 || !ggml_is_contiguous(w) ||
        n[8]->src[0] != n[7] || n[8]->nb[0] != sizeof(float) || n[8]->nb[3] != 8192 * sizeof(float) ||
        n[9]->src[0] != n[8] || n[10]->src[0] != n[9] || out->src[0] != n[10] ||
        ggml_get_unary_op(out) != GGML_UNARY_OP_SILU || !tensor3(out, 8192, 1, batch) ||
        (x->data != out->data && !disjoint(x, out, 8192 * batch, 8192 * batch)) ||
        !disjoint(history, out, 73728 * batch, 8192 * batch) || !disjoint(history, x, 73728 * batch, 8192 * batch))
        return 0;
    ple_step<<<256 * batch, 288, 0, ctx->stream()>>>((float *)history->data, (const float *)x->data,
                                                     (const nv_bfloat162 *)w->data, (float *)out->data);
    return 11;
}

// Join all sixteen bands in one pass. Keep the final CONCAT scratch because
// the allocator can reuse band memory for the permuted result.
struct vocabulary {
    const float *band[16];
};
__global__ void join_bands(const __grid_constant__ vocabulary v, float *dst) {
    const int b = blockIdx.z;
    const int width = (b % 4 == 3 ? 15616 : 15488) / 4;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= width)
        return;
    const int offset = (b * 15488 + (b / 4) * 128) / 4;
    reinterpret_cast<float4 *>(dst)[blockIdx.y * 62080 + offset + j] =
        reinterpret_cast<const float4 *>(v.band[b])[blockIdx.y * width + j];
}
__global__ void vocab_gather(const float *joined, const int *perm, float *out) {
    const int token = blockIdx.x * blockDim.x + threadIdx.x;
    out[blockIdx.y * 248320 + token] = joined[blockIdx.y * 248320 + perm[token]];
}
int try_vocab(ggml_backend_cuda_context *ctx, ggml_cgraph *graph, int i) {
    auto n = graph->nodes + i;
    const int batch = n[0]->ne[1];
    if (n[0]->ne[0] != 30976 || batch < 1 || batch > 8 || i + 19 >= graph->n_nodes)
        return 0;
    int indexes[20], outputs[] = {i + 19};
    ggml_op ops[20] = {};
    for (int j = 0; j < 20; j++) {
        indexes[j] = i + j;
        ops[j] = j < 15               ? GGML_OP_CONCAT
                 : j == 17            ? GGML_OP_GET_ROWS
                 : j == 15 || j == 18 ? GGML_OP_TRANSPOSE
                                      : GGML_OP_CONT;
    }
    if (!ggml_can_fuse_subgraph_ext(graph, indexes, 20, ops, outputs, 1))
        return 0;
    vocabulary v;
    for (int b = 0; b < 16; b++) {
        auto band = b ? n[b - 1]->src[1] : n[0]->src[0];
        int width = b % 4 == 3 ? 15616 : 15488;
        if (!shape(band, width, batch) || !disjoint(band, n[14], width * batch, 248320 * batch))
            return 0;
        if (b && (ggml_get_op_params_i32(n[b - 1], 0) != 0 || (b > 1 && n[b - 1]->src[0] != n[b - 2])))
            return 0;
        v.band[b] = (const float *)band->data;
    }
    auto perm = n[17]->src[1];
    if (!shape(n[14], 248320, batch) || !shape(n[19], 248320, batch) || !shape(perm, 248320, 1, GGML_TYPE_I32) ||
        strcmp(perm->name, "output.vocab_gather") || !disjoint(n[14], n[19], 248320 * batch, 248320 * batch))
        return 0;
    for (int j = 15; j < 20; j++)
        if (n[j]->src[0] != n[j - 1])
            return 0;
    // Explicitly index the packed row in the vocab map, avoiding two transposes.
    auto joined = (float *)n[14]->data;
    join_bands<<<dim3(16, batch, 16), 256, 0, ctx->stream()>>>(v, joined);
    vocab_gather<<<dim3(970, batch), 256, 0, ctx->stream()>>>(joined, (const int *)perm->data, (float *)n[19]->data);
    return 19;
}

int try_hc_up(ggml_backend_cuda_context *ctx, ggml_cgraph *graph, int i) {
    static auto p1_trellis_hc =
        (bool (*)(ggml_backend_cuda_context &, ggml_tensor *, ggml_tensor *))dlsym(RTLD_DEFAULT, "p1_trellis_hc");
    auto n = graph->nodes + i;
    if (!p1_trellis_hc || i + 3 >= graph->n_nodes || !shape(n[0], 8192, 8) || !decode_batch(graph, 8) ||
        n[1]->op != GGML_OP_RESHAPE)
        return 0;
    const int indices[] = {i, i + 2, i + 3}, outputs[] = {i + 3};
    const ggml_op ops[] = {GGML_OP_TRELLIS, GGML_OP_RESHAPE, GGML_OP_DSV4_HC_PRE};
    if (!ggml_can_fuse_subgraph_ext(graph, indices, 3, ops, outputs, 1) || n[2]->src[0] != n[0] ||
        n[3]->src[0] != n[1] || n[3]->src[1] != n[2] || !tensor3(n[1], 2048, 4, 8) || !tensor3(n[2], 2048, 4, 8) ||
        !shape(n[3], 2048, 8) || !disjoint(n[1], n[3], 65536, 16384) || !ggml_get_op_params_i32(n[3], 1))
        return 0;
    return p1_trellis_hc(*ctx, n[0], n[3]) ? 3 : 0;
}

// Keep the fork's eight partial sums per output. Load the m16n8k16
// fragments directly from adjacent BF16 pairs instead of staging through
// shared memory and reloading them with ldmatrix.
__global__ __launch_bounds__(256) void index_projection(const int *kw, const int *qw, const float2 *x, float *keys,
                                                        float *queries) {
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const bool is_query = blockIdx.x >= 8;
    const int row = (is_query ? blockIdx.x - 8 : blockIdx.x) * 16 + lane / 4;
    const int *w = is_query ? qw : kw;
    x += (lane / 4) * 1024;
    w += row * 1024;
    float acc[4] = {};
#pragma unroll 16
    for (int j = 0; j < 16; j++) {
        const int k = (j / 4) * 256 + warp * 32 + (j % 4) * 8 + lane % 4;
        const int a0 = w[k], a1 = w[8192 + k], a2 = w[k + 4], a3 = w[8192 + k + 4];
        auto xb0 = __float22bfloat162_rn(x[k]), xb1 = __float22bfloat162_rn(x[k + 4]);
        int b0, b1;
        memcpy(&b0, &xb0, 4);
        memcpy(&b1, &xb1, 4);
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
                     : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    }
    __shared__ float sums[8][4][32];
#pragma unroll
    for (int i = 0; i < 4; i++)
        sums[warp][i][lane] = acc[i];
    __syncthreads();
    if (warp < 4) {
        float sum = 0;
#pragma unroll
        for (int j = 0; j < 8; j++)
            sum += sums[j][warp][lane];
        const int col = 2 * (lane % 4) + warp % 2;
        const int r = row + (warp / 2) * 8;
        if (is_query)
            queries[col * 512 + r] = sum;
        else {
            keys[col * 256 + r] = sum;
            keys[col * 256 + r + 128] = 0;
        }
    }
}

int try_index_pair(ggml_backend_cuda_context *ctx, ggml_cgraph *graph, int i) {
    static thread_local pending_projection<512 * 8> pending;
    auto n = graph->nodes + i;
    auto w = n[0]->src[0], x = n[0]->src[1];
    // The K and Q projections share an input but their consumers are
    // separated by the cache update. Use Q at its original graph position.
    if (pending.output == n[0] && pending.graph == graph && pending.stream == ctx->stream() &&
        shape(w, 2048, 512, GGML_TYPE_BF16) && shape(n[0], 512, 8) && shape(x, 2048, 8) &&
        strstr(w->name, "indexer.q_proj.weight") &&
        ggml_can_fuse_subgraph(
            graph, i, {GGML_OP_MUL_MAT, GGML_OP_RESHAPE, GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE}, {i + 4}) &&
        n[1]->src[0] == n[0] && tensor3(n[1], 128, 4, 8) && n[2]->src[0] == n[1] && n[3]->src[0] == n[2] &&
        shape(n[3]->src[1], 128) && n[4]->src[0] == n[3] && tensor3(n[4], 128, 4, 8) &&
        ggml_get_op_params_i32(n[4], 1) % 2 == 0 && n[4]->src[1] && n[4]->src[1]->type == GGML_TYPE_I32) {
        pending.output = nullptr;
        ggml_tensor input = *n[1], rms = *n[2], mul = *n[3];
        input.data = pending.buffer;
        rms.src[0] = &input;
        mul.src[0] = &rms;
        ggml_cuda_op_rms_norm_mul_rope_fused(*ctx, &rms, &mul, n[4], nullptr);
        return 4;
    }
    if (!shape(w, 2048, 128, GGML_TYPE_BF16) || !shape(x, 2048, 8) || !strstr(w->name, "indexer.k_proj.weight"))
        return 0;
    pending.output = nullptr;
    if (!ggml_can_fuse_subgraph(graph, i, {GGML_OP_MUL_MAT, GGML_OP_FILL, GGML_OP_CONCAT}, {i + 2}) ||
        !shape(n[1], 128, 8) || ggml_get_op_params_f32(n[1], 0) != 0.0f || n[2]->src[0] != n[0] ||
        n[2]->src[1] != n[1] || ggml_get_op_params_i32(n[2], 0) != 0 || !shape(n[2], 256, 8) ||
        !disjoint(x, n[2], 2048 * 8, 256 * 8))
        return 0;
    // Preserve the K padding consumed by the Q4_0 index cache.
    for (int j = i + 3; j < graph->n_nodes && j < i + 96; j++) {
        auto q = graph->nodes[j];
        if (q->op != GGML_OP_MUL_MAT || q->src[1] != x || !shape(q->src[0], 2048, 512, GGML_TYPE_BF16) ||
            !strstr(q->src[0]->name, "indexer.q_proj.weight") ||
            ggml_backend_buffer_get_usage(q->src[0]->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS)
            continue;
        if (!pending.ready(ctx->stream()))
            return 0;
        pending.graph = graph;
        pending.output = q;
        index_projection<<<40, 256, 0, ctx->stream()>>>((const int *)w->data, (const int *)q->src[0]->data,
                                                        (const float2 *)x->data, (float *)n[2]->data, pending.buffer);
        return 2;
    }
    return 0;
}

#include "p1_runtime_sample.cuh"

int try_pair(ggml_backend_cuda_context *ctx, ggml_cgraph *graph, int i) {
    auto n = graph->nodes + i;
    if (n[0]->op == GGML_OP_TRELLIS)
        return try_hc_up(ctx, graph, i);
    if (n[0]->op == GGML_OP_PAD) {
        int k = try_sampler(ctx, graph, i);
        return k ? k : try_greedy(ctx, graph, i);
    }
    if (n[0]->op == GGML_OP_RMS_NORM)
        return try_norm_gate(ctx, graph, i);
    if (n[0]->op == GGML_OP_CONCAT) {
        if (n[0]->ne[0] == 10)
            return try_ple(ctx, graph, i);
        if (n[0]->ne[0] == 30976)
            return try_vocab(ctx, graph, i);
        return try_conv(ctx, graph, i);
    }
    if (n[0]->op != GGML_OP_MUL_MAT)
        return 0;
    const int batch = n[0]->ne[1];
    decode_router = nullptr;
    if (batch < 1 || batch > 8 || !decode_batch(graph, batch))
        return 0;
    if (batch == 8 && n[0]->src[0]->type == GGML_TYPE_BF16) {
        int k = try_index_pair(ctx, graph, i);
        if (k)
            return k;
    }
    if (shape(n[0]->src[0], 2048) && shape(n[0]->src[1], 2048, batch) &&
        ggml_can_fuse_subgraph(graph, i, {GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD}, {i + 3}) &&
        n[1]->src[0] == n[0] && ggml_get_unary_op(n[1]) == GGML_UNARY_OP_SIGMOID && n[2]->src[1] == n[1] &&
        n[3]->src[1] == n[2] && shape(n[3], 2048, batch) && shape(n[2]->src[0], 2048, batch) &&
        shape(n[3]->src[0], 2048, batch) && disjoint(n[0]->src[1], n[3], 2048 * batch, 2048 * batch)) {
        shared_gate<<<batch, 256, 0, ctx->stream()>>>((float2 *)n[0]->src[0]->data, (float2 *)n[0]->src[1]->data,
                                                      (float4 *)n[2]->src[0]->data, (float4 *)n[3]->src[0]->data,
                                                      (float4 *)n[3]->data);
        return 3;
    }
    if (n[0]->src[0]->type != GGML_TYPE_BF16) {
        if (batch > 1 && n[0]->src[0]->type == GGML_TYPE_F32)
            decode_router = n[0];
        return 0;
    }
    static thread_local pending_projection<4 * 8> side;
    auto a = n[0]->src[0], x = n[0]->src[1];
    if (shape(x, 8192, batch) && shape(a, 8192, 256, GGML_TYPE_BF16) &&
        ggml_can_fuse_subgraph(graph, i, {GGML_OP_MUL_MAT, GGML_OP_SCALE, GGML_OP_UNARY}, {i + 2}) &&
        n[1]->src[0] == n[0] && n[2]->src[0] == n[1] && factor(n[1], 0.25f) &&
        ggml_get_unary_op(n[2]) == GGML_UNARY_OP_SILU && shape(n[2], 256, batch) &&
        disjoint(n[2], x, 256 * batch, 8192 * batch)) {
        side.output = nullptr;
        const nv_bfloat162 *inject = nullptr;
        for (int j = i + 3; j < graph->n_nodes && j < i + 192; ++j) {
            auto t = graph->nodes[j];
            if (t->op != GGML_OP_MUL_MAT || t->src[1] != x || !shape(t->src[0], 8192, 4, GGML_TYPE_BF16))
                continue;
            if (ggml_backend_buffer_get_usage(t->src[0]->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
                side.ready(ctx->stream())) {
                inject = (const nv_bfloat162 *)t->src[0]->data;
                side.graph = graph;
                side.output = t;
            }
            break;
        }
        auto kernel = hc_down;
        int rows = 1;
        if (batch == 8 || batch == 4) {
            rows = 4;
            kernel = hc_group<4>;
        } else if (batch == 6 || batch == 3) {
            rows = 3;
            kernel = hc_group<3>;
        } else if (batch == 2) {
            rows = 2;
            kernel = hc_group<2>;
        }
        kernel<<<dim3(inject ? 260 : 256, batch / rows), 256, 0, ctx->stream()>>>(
            (nv_bfloat162 *)a->data, inject, (float2 *)x->data, (float *)n[2]->data, side.buffer);
        return 2;
    }
    if (side.output == n[0] && side.graph == graph && side.stream == ctx->stream() && shape(x, 8192, batch) &&
        shape(a, 8192, 4, GGML_TYPE_BF16) &&
        ggml_can_fuse_subgraph(
            graph, i, {GGML_OP_MUL_MAT, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST}, {i + 4}) &&
        n[1]->src[0] == n[0] && n[2]->src[0] == n[1] && n[3]->src[0] == n[2] && n[4]->src[2] == n[3] && !n[4]->src[3] &&
        factor(n[1], 0.25f) && factor(n[3], 2.0f) && ggml_get_unary_op(n[2]) == GGML_UNARY_OP_SIGMOID &&
        tensor3(n[4], 2048, 4, batch) && shape(n[4]->src[0], 2048, batch) && tensor3(n[4]->src[1], 2048, 4, batch)) {
        side.output = nullptr;
        if (try_post_norm(ctx, graph, i + 5, side.buffer, batch))
            return 6;
        ggml_tensor mm = *n[0], scale = *n[1];
        mm.data = side.buffer;
        scale.src[0] = &mm;
        ggml_cuda_op_dsv4_hc_post(*ctx, n[4], &scale, n[3]);
        return 4;
    }
    if (shape(x, 2048, batch) && shape(a, 2048, 32, GGML_TYPE_BF16) &&
        ggml_can_fuse_subgraph(graph, i,
                               {GGML_OP_MUL_MAT, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_MUL,
                                GGML_OP_RESHAPE, GGML_OP_MUL_MAT, GGML_OP_RESHAPE, GGML_OP_UNARY},
                               {i + 4, i + 5, i + 8}) &&
        n[1]->src[0] == n[0] && n[2]->src[0] == n[1] && n[3]->src[0] == n[2] && n[4]->src[0] == n[3] &&
        n[6]->src[1] == x && n[7]->src[0] == n[6] && n[8]->src[0] == n[7] &&
        ggml_get_unary_op(n[3]) == GGML_UNARY_OP_SOFTPLUS && ggml_get_unary_op(n[8]) == GGML_UNARY_OP_SIGMOID &&
        shape(n[6]->src[0], 2048, 32, GGML_TYPE_BF16) && shape(n[2]->src[1], 32) && shape(n[4]->src[1], 32) &&
        tensor3(n[4], 32, 1, batch) && tensor4(n[8], 1, 32, batch) && disjoint(n[4], x, 32 * batch, 2048 * batch) &&
        disjoint(n[8], x, 32 * batch, 2048 * batch)) {
        ssm_pair<<<dim3(64, batch), 256, 0, ctx->stream()>>>(
            (nv_bfloat162 *)a->data, (nv_bfloat162 *)n[6]->src[0]->data, (float2 *)x->data, (float *)n[2]->src[1]->data,
            (float *)n[4]->src[1]->data, (float *)n[4]->data, (float *)n[8]->data);
        return 8;
    }
    return 0;
}
} // namespace

int ggml_cuda_try_fuse(ggml_backend_cuda_context *ctx, ggml_cgraph *g, int i) {
    static auto next = (decltype(&ggml_cuda_try_fuse))dlsym(
        RTLD_NEXT, "_Z18ggml_cuda_try_fuseP25ggml_backend_cuda_contextP11ggml_cgraphi");
    GGML_ASSERT(next);
    int fused = try_pair(ctx, g, i);
    return fused ? fused : next(ctx, g, i);
}

namespace {
// Preserve llama.cpp's tie order. Its single 1024-thread block reduces lanes
// and then warps with descending XOR masks, retaining the first equal value.
struct Winner {
    int index;
    float value;
};
__device__ __forceinline__ int priority(int i) {
    int lane = (__brev(i & 31) >> 27);
    int warp = (__brev((i >> 5) & 31) >> 27);
    return (warp << 15) | (lane << 10) | (i >> 10);
}
__device__ __forceinline__ Winner best(Winner a, Winner b) {
    return (b.value > a.value || (b.value == a.value && priority(b.index) < priority(a.index))) ? b : a;
}
__device__ __forceinline__ Winner warp_best(Winner a) {
#pragma unroll
    for (int j = 16; j > 0; j /= 2) {
        Winner b{__shfl_xor_sync(0xffffffffu, a.index, j), __shfl_xor_sync(0xffffffffu, a.value, j)};
        a = best(a, b);
    }
    return a;
}
// Only thread zero consumes the result.
__device__ __forceinline__ Winner block_best(Winner a) {
    const int lane = threadIdx.x & 31;
    __shared__ Winner winners[8];
    a = warp_best(a);
    if (!lane)
        winners[threadIdx.x / 32] = a;
    __syncthreads();
    if (threadIdx.x < 32)
        a = warp_best(winners[lane % 8]);
    return a;
}

template <bool finish> __global__ void token_max(const float *logits, Winner *temp, int *out) {
    Winner a{-1, -INFINITY};
    if constexpr (finish) {
        a = temp[threadIdx.x];
    } else {
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const int i = blockIdx.x * 256 + threadIdx.x + j * 65536;
            if (i < 248320 && logits[i] > -FLT_MAX)
                a = best(a, {i, logits[i]});
        }
    }
    a = block_best(a);
    if (!threadIdx.x) {
        if constexpr (finish)
            *out = a.index;
        else
            temp[blockIdx.x] = a;
    }
}

// Batch the native token-only sampler. Read the graph's actual bias data,
// including per-session indices, and keep the ordinary greedy tie order.
struct token_bias {
    const int *ids[8];
    const float *values[8];
    int *outputs[8];
};

__global__ void biased_max(const float *logits, Winner *scratch, const __grid_constant__ token_bias bias) {
    const int row = blockIdx.y;
    Winner a{-1, -INFINITY};
#pragma unroll
    for (int j = 0; j < 4; j++) {
        const int i = blockIdx.x * 256 + threadIdx.x + j * 65536;
        if (i >= 248320)
            continue;
        float adjustment = 0.0f;
#pragma unroll
        for (int k = 0; k < 5; k++)
            if (i == bias.ids[row][k])
                adjustment = bias.values[row][k];
        float value = logits[row * 248320 + i] + adjustment;
        if (value > -FLT_MAX)
            a = best(a, {i, value});
    }
    a = block_best(a);
    if (!threadIdx.x)
        scratch[row * 256 + blockIdx.x] = a;
}
__global__ void finish_biased(const Winner *scratch, const __grid_constant__ token_bias bias) {
    auto a = block_best(scratch[blockIdx.x * 256 + threadIdx.x]);
    if (!threadIdx.x)
        *bias.outputs[blockIdx.x] = a.index;
}
int try_greedy(ggml_backend_cuda_context *ctx, ggml_cgraph *graph, int i) {
    auto n = graph->nodes + i;
    const int batch = n[0]->ne[1] - 1;
    if (batch < 2 || batch > 8 || i + 8 * batch >= graph->n_nodes || !shape(n[0], 248320, batch + 1) ||
        !shape(n[0]->src[0], 248320, batch))
        return 0;
    for (int j = 0; j < 8; j++)
        if (ggml_get_op_params_i32(n[0], j) != (j == 3))
            return 0;
    const ggml_op row_ops[] = {GGML_OP_VIEW,    GGML_OP_FILL, GGML_OP_RESHAPE, GGML_OP_SET_ROWS,
                               GGML_OP_RESHAPE, GGML_OP_ADD,  GGML_OP_RESHAPE, GGML_OP_ARGMAX};
    int indexes[65] = {i}, outputs[8] = {};
    ggml_op ops[65] = {GGML_OP_PAD};
    for (int row = 0; row < batch; row++) {
        outputs[row] = i + (row + 1) * 8;
        for (int j = 0; j < 8; j++) {
            int k = 1 + 8 * row + j;
            indexes[k] = i + k;
            ops[k] = row_ops[j];
        }
    }
    if (!ggml_can_fuse_subgraph_ext(graph, indexes, 1 + 8 * batch, ops, outputs, batch))
        return 0;
    // The standard sampler pads an unused last row. Verify the views
    // use only real rows in order before consuming the unpadded logits.
    token_bias bias{};
    for (int row = 0; row < batch; row++) {
        auto r = n + 1 + 8 * row;
        if (!shape(r[0], 248320) || r[0]->src[0] != n[0] || r[0]->view_offs != row * 248320 * sizeof(float) ||
            r[1]->src[0] != r[0] || ggml_get_op_params_f32(r[1], 0) != 0.0f || r[2]->src[0] != r[1] ||
            r[3]->src[2] != r[2] || !shape(r[3], 1, 248320) || !shape(r[3]->src[0], 1, 5) ||
            !shape(r[3]->src[1], 5, 1, GGML_TYPE_I32) || r[4]->src[0] != r[3] || r[5]->src[0] != r[0] ||
            r[5]->src[1] != r[4] || r[6]->src[0] != r[5] || r[7]->src[0] != r[6] || !shape(r[7], 1, 1, GGML_TYPE_I32))
            return 0;
        bias.ids[row] = (const int *)r[3]->src[1]->data;
        bias.values[row] = (const float *)r[3]->src[0]->data;
        bias.outputs[row] = (int *)r[7]->data;
    }
    ggml_cuda_pool_alloc<Winner> scratch(ctx->pool(), 256 * batch);
    biased_max<<<dim3(256, batch), 256, 0, ctx->stream()>>>((const float *)n[0]->src[0]->data, scratch.ptr, bias);
    finish_biased<<<batch, 256, 0, ctx->stream()>>>(scratch.ptr, bias);
    return 8 * batch;
}

// Reuse each weight vector across two tokens and each input across
// two rows, retaining the 256-thread dot product reduction order.
__global__ void router_tile(const float2 *w, const float2 *x, float *out) {
    int r = blockIdx.x * 2, b = blockIdx.y * 2, t = threadIdx.x;
    float sums[4] = {};
#pragma unroll
    for (int j = 0; j < 1024; j += 256) {
#pragma unroll
        for (int k = 0; k < 2; k++) {
            auto a = w[(r + k) * 1024 + j + t];
#pragma unroll
            for (int m = 0; m < 2; m++) {
                auto v = x[(b + m) * 1024 + j + t];
                sums[2 * k + m] = fmaf(a.x, v.x, sums[2 * k + m]);
                sums[2 * k + m] = fmaf(a.y, v.y, sums[2 * k + m]);
            }
        }
    }
    __shared__ float partial[4][8];
#pragma unroll
    for (int i = 0; i < 4; i++) {
        float sum = warp_reduce_sum(sums[i]);
        if (!(t % 32))
            partial[i][t / 32] = sum;
    }
    __syncthreads();
    if (t < 32) {
        float sum = warp_reduce_sum<8>(partial[t / 8][t % 8]);
        if (t % 8 == 0)
            out[(b + ((t / 8) % 2)) * 256 + r + t / 16] = sum;
    }
}

__global__ void router(const float2 *weight, const float2 *x, float *out) {
    const int row = blockIdx.x, batch = blockIdx.y, tid = threadIdx.x;
    const float sum = dot2048(weight + 1024 * row, x + 1024 * batch);
    if (!tid)
        out[batch * 256 + row] = sum;
}
} // namespace

void ggml_cuda_argmax(ggml_backend_cuda_context &ctx, ggml_tensor *dst) {
    static auto next =
        (decltype(&ggml_cuda_argmax))dlsym(RTLD_NEXT, "_Z16ggml_cuda_argmaxR25ggml_backend_cuda_contextP11ggml_tensor");
    GGML_ASSERT(next);
    if (!shape(dst->src[0], 248320) || dst->type != GGML_TYPE_I32 || ggml_nelements(dst) != 1)
        return next(ctx, dst);
    ggml_cuda_pool_alloc<Winner> scratch(ctx.pool(), 256);
    token_max<false><<<256, 256, 0, ctx.stream()>>>((const float *)dst->src[0]->data, scratch.ptr, nullptr);
    token_max<true><<<1, 256, 0, ctx.stream()>>>(nullptr, scratch.ptr, (int *)dst->data);
}

void ggml_cuda_mul_mat_f(ggml_backend_cuda_context &ctx, const ggml_tensor *w, const ggml_tensor *x,
                         const ggml_tensor *ids, ggml_tensor *dst) {
    static auto next = (decltype(&ggml_cuda_mul_mat_f))dlsym(
        RTLD_NEXT, "_Z19ggml_cuda_mul_mat_fR25ggml_backend_cuda_contextPK11ggml_tensorS3_S3_PS1_");
    GGML_ASSERT(next);
    const int batch = dst->ne[1];
    if (dst != decode_router || ids || batch < 2 || batch > 8 || !shape(w, 2048, 256) || !shape(x, 2048, batch) ||
        !shape(dst, 256, batch) || !strstr(w->name, "ffn_gate_inp.weight") ||
        !disjoint(x, dst, batch * 2048, batch * 256))
        return next(ctx, w, x, ids, dst);
    if (batch == 8) {
        router_tile<<<dim3(128, 4), 256, 0, ctx.stream()>>>((const float2 *)w->data, (const float2 *)x->data,
                                                            (float *)dst->data);
        return;
    }
    router<<<dim3(256, batch), 256, 0, ctx.stream()>>>((const float2 *)w->data, (const float2 *)x->data,
                                                       (float *)dst->data);
}

// Softmax and renormalization follow llama.cpp's lane order. Positive softmax
// probabilities sort by their float bits, so use integer warp-wide reductions
// for the winning weight and the lowest expert ID among ties.
namespace {
__global__ void route_top8(const float *logits, float *weights, int *ids, float clamp) {
    const int row = threadIdx.y;
    const int lane = threadIdx.x;
    float a[8];
    float peak = -INFINITY;
#pragma unroll
    for (int j = 0; j < 8; j++) {
        a[j] = logits[256 * row + j * 32 + lane];
        peak = fmaxf(peak, a[j]);
    }
    __syncthreads();
    peak = warp_reduce_max(peak);
    float sum = 0;
#pragma unroll
    for (int j = 0; j < 8; j++) {
        a[j] = expf(a[j] - peak);
        sum += a[j];
    }
    float inv = 1.0f / warp_reduce_sum(sum);
    int keys[8];
#pragma unroll
    for (int j = 0; j < 8; j++) {
        float p = a[j] * inv;
        keys[j] = __isnanf(p) ? -1 : __float_as_int(p);
    }
    float selected = 0, norm = 0;
#pragma unroll
    for (int k = 0; k < 8; k++) {
        int high = keys[0];
#pragma unroll
        for (int j = 1; j < 8; j++)
            high = max(high, keys[j]);
        high = __reduce_max_sync(0xffffffffu, high);
        int expert = 256;
#pragma unroll
        for (int j = 7; j >= 0; j--)
            if (keys[j] == high)
                expert = j * 32 + lane;
        expert = __reduce_min_sync(0xffffffffu, expert);
        float probability = high < 0 ? -FLT_MAX : __int_as_float(high);
#pragma unroll
        for (int j = 0; j < 8; j++)
            if (expert == j * 32 + lane)
                keys[j] = -2;
        if (lane == (expert & 31))
            norm += probability;
        if (lane == k) {
            selected = probability;
            ids[row * 256 + k] = expert;
        }
    }
    norm = fmaxf(warp_reduce_sum(norm), clamp);
    if (lane < 8)
        weights[row * 8 + lane] = selected * (1.0f / norm);
}
} // namespace
void ggml_cuda_op_topk_moe(ggml_backend_cuda_context &ctx, const ggml_tensor *logits, ggml_tensor *weights,
                           ggml_tensor *ids, const ggml_tensor *denom, const ggml_tensor *scale,
                           const ggml_tensor *bias, const ggml_cuda_topk_moe_args &args) {
    static auto next = (decltype(&ggml_cuda_op_topk_moe))dlsym(
        RTLD_NEXT, "_Z21ggml_cuda_op_topk_moeR25ggml_backend_cuda_contextPK11ggml_tensorPS1_S4_S3_S3_S3_RK23ggml_cuda_"
                   "topk_moe_args");
    GGML_ASSERT(next);
    int batch = logits->ne[1];
    if (batch < 1 || batch > 8 || scale || bias || !denom || denom->op != GGML_OP_CLAMP || !shape(logits, 256, batch) ||
        !tensor3(weights, 1, 8, batch) || ids->type != GGML_TYPE_I32 || ids->ne[0] != 8 || ids->ne[1] != batch ||
        ids->nb[0] != sizeof(int) || ids->nb[1] != 256 * sizeof(int) || args.sigmoid || args.sqrt_softplus ||
        !args.softmax || args.delayed_softmax || args.n_groups)
        return next(ctx, logits, weights, ids, denom, scale, bias, args);
    route_top8<<<1, dim3(32, batch), 0, ctx.stream()>>>((const float *)logits->data, (float *)weights->data,
                                                        (int *)ids->data, ggml_get_op_params_f32(denom, 0));
}
