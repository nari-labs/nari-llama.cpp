// Qwen3-VL attention with the arithmetic of the x86 libggml-cpu.
// No causal mask, no sinks or dropout. Never materialize an N x N matrix.
#pragma once
#include "ops.cuh"

namespace {

// GGML's AVX512 vector exponential is used on softmax blocks of 64.
__device__ __forceinline__ float vector_exp(float x) {
    if (x < -104.f) return 0;
    const float n = __fmaf_rn(x, 0x1.715476p+0f, 0x1.8p23f) - 0x1.8p23f;
    const float b = __fmaf_rn(-n, 0x1.7f7d1cp-20f, __fmaf_rn(-n, 0x1.62e4p-1f, x));
    const float u = b*b;
    const float p = __fmaf_rn(0x1.0e4020p-7f, b, 0x1.573e2ep-5f);
    const float q = __fmaf_rn(0x1.555e66p-3f, b, 0x1.fffdb6p-2f);
    const float z = __fmaf_rn(__fmaf_rn(p, u, q), u, __fmaf_rn(0x1.ffffecp-1f, b, 1.f));
    return n >= -126 ? z*__int_as_float((127+int(n)) << 23) : scalbnf(z, int(n));
}

// Rescaling a previous tile uses scalar expf. Match the x86 host libm's
// 32-interval reduction and cubic approximation. Inputs are nonpositive.
__constant__ double exp2j[32] = { // 2^(j/32), j=0..31
    0x1.0000000000000p+0, 0x1.059b0d3158574p+0, 0x1.0b5586cf9890fp+0, 0x1.11301d0125b51p+0,
    0x1.172b83c7d517bp+0, 0x1.1d4873168b9aap+0, 0x1.2387a6e756238p+0, 0x1.29e9df51fdee1p+0,
    0x1.306fe0a31b715p+0, 0x1.371a7373aa9cbp+0, 0x1.3dea64c123422p+0, 0x1.44e086061892dp+0,
    0x1.4bfdad5362a27p+0, 0x1.5342b569d4f82p+0, 0x1.5ab07dd485429p+0, 0x1.6247eb03a5585p+0,
    0x1.6a09e667f3bcdp+0, 0x1.71f75e8ec5f74p+0, 0x1.7a11473eb0187p+0, 0x1.82589994cce13p+0,
    0x1.8ace5422aa0dbp+0, 0x1.93737b0cdc5e5p+0, 0x1.9c49182a3f090p+0, 0x1.a5503b23e255dp+0,
    0x1.ae89f995ad3adp+0, 0x1.b7f76f2fb5e47p+0, 0x1.c199bdd85529cp+0, 0x1.cb720dcef9069p+0,
    0x1.d5818dcfba487p+0, 0x1.dfc97337b9b5fp+0, 0x1.ea4afa2a490dap+0, 0x1.f50765b6e4540p+0,
};

__device__ __forceinline__ float scalar_exp(float x) {
    if (x < -104.f) return 0;
    constexpr double inv = 0x1.71547652b82fep+5;
    const double j = __fma_rn(inv, x, 0x1.8p52) - 0x1.8p52;
    const double f = __fma_rn(inv, x, -j);
    const double s = __longlong_as_double(__double_as_longlong(exp2j[int(j)&31])
                        + (static_cast<long long>(int(j)>>5) * (1LL<<52)));
    const double a = __fma_rn(0x1.c6af84b912394p-20, f, 0x1.ebfce50fac4f3p-13);
    const double b = __fma_rn(0x1.62e42ff0c52d6p-6, f, 1.);
    return float(s * __fma_rn(a, f*f, b));
}

constexpr int qrows = 32;

__global__ void attention(float *out, const float *q, const half *k, const half *v, int n, float scale) {
    constexpr int per_warp = qrows/8;
    __shared__ float keys[64][73], values[64][72], queries[qrows][72];
    const int lane = threadIdx.x%32, warp = threadIdx.x/32;
    const int start = blockIdx.x*qrows, head = blockIdx.y;
    const int base = head*n*72;
    for (int i = threadIdx.x; i < qrows*72; i += 256) {
        const int row = start + i/72;
        queries[i/72][i%72] = row < n ? q[row*width+head*72+i%72] : 0.f;
    }
    float z[per_warp][3] = {}, sum[per_warp] = {}, peak[per_warp];
#pragma unroll
    for (int r = 0; r < per_warp; ++r) peak[r] = -INFINITY;
    for (int first = 0; first < n; first += 64) {
        __syncthreads();
#pragma unroll
        for (int i = threadIdx.x; i < 64*72; i += 256) {
            const int p = base + first*72 + i;
            keys[i/72][i%72] = first+i/72 < n ? __half2float(k[p]) : 0.f;
            values[i/72][i%72] = first+i/72 < n ? __half2float(v[p]) : 0.f;
        }
        __syncthreads();
        float dot[per_warp][2] = {};
#pragma unroll 8
        for (int d = 0; d < 72; ++d) {
            const float left = keys[lane][d], right = keys[lane+32][d];
#pragma unroll
            for (int r = 0; r < per_warp; ++r) {
                const float x = queries[warp*per_warp+r][d];
                dot[r][0] = __fmaf_rn(x, left, dot[r][0]);
                dot[r][1] = __fmaf_rn(x, right, dot[r][1]);
            }
        }
#pragma unroll
        for (int r = 0; r < per_warp; ++r) {
            const float x = first+lane    < n ? dot[r][0]*scale : -INFINITY;
            const float y = first+lane+32 < n ? dot[r][1]*scale : -INFINITY;
            float m = fmaxf(peak[r], fmaxf(x,y));
#pragma unroll
            for (int d = 16; d; d >>= 1) m = fmaxf(m, __shfl_xor_sync(warp_mask, m, d));
            if (m > peak[r]) {
                const float factor = scalar_exp(peak[r] - m);
                sum[r] *= factor;
#pragma unroll
                for (int j = 0; j < 3; ++j) z[r][j] *= factor;
                peak[r] = m;
            }
            dot[r][0] = vector_exp(x-m);
            dot[r][1] = vector_exp(y-m);
            // CPU promotes the four 16-lane partials to double before
            // adding them to the running float denominator.
            const float a = reduce16(dot[r][0]), b = reduce16(dot[r][1]);
            double partial = __shfl_sync(warp_mask, a, 0);
            partial += __shfl_sync(warp_mask, a, 16);
            partial += __shfl_sync(warp_mask, b, 0);
            partial += __shfl_sync(warp_mask, b, 16);
            sum[r] = float(double(sum[r]) + partial);
        }
#pragma unroll
        for (int part = 0; part < 2; ++part) {
#pragma unroll 4
            for (int col = 0; col < 32; ++col) {
                const float *row = values[32*part+col];
                const float a = row[lane], b = row[lane+32], c = row[64+lane%8];
#pragma unroll
                for (int r = 0; r < per_warp; ++r) {
                    const float p = __shfl_sync(warp_mask, dot[r][part], col);
                    z[r][0] = __fmaf_rn(p, a, z[r][0]);
                    z[r][1] = __fmaf_rn(p, b, z[r][1]);
                    z[r][2] = __fmaf_rn(p, c, z[r][2]);
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < per_warp; ++r) {
        const int row = start + warp*per_warp + r;
        if (row >= n) continue;
        const float inv = 1.f/sum[r];
        auto *dst = out + row*width + head*72 + lane;
        dst[0] = z[r][0]*inv;
        dst[32] = z[r][1]*inv;
        if (lane < 8) dst[64] = z[r][2]*inv;
    }
}

// Below 64 patches the reference switches to one-key online softmax,
// a four-vector dot plus a scalar tail, and scalar exponentials.
__global__ void short_attention(float *out, const float *q, const half *k, const half *v, int n, float scale) {
    const int lane = threadIdx.x;
    const int base = blockIdx.x*width + blockIdx.y*72;
    q += base;
    float z[3] = {}, sum = 0, peak = -INFINITY;
    for (int j = 0; j < n; ++j) {
        const int i = (blockIdx.y*n + j)*72;
        const int d = lane%16;
        float t[4];
#pragma unroll
        for (int b = 0; b < 4; ++b) t[b] = __half2float(k[i+d+b*16]) * q[d+b*16];
        double dot = reduce16((t[0]+t[1]) + (t[2]+t[3]));
#pragma unroll
        for (int b = 64; b < 72; ++b) dot += double(__half2float(k[i+b])*q[b]);
        const float score = float(dot)*scale;
        const float factor = score > peak ? scalar_exp(peak - score) : 1.f;
        peak = fmaxf(peak,score);
        const float p = scalar_exp(score - peak);
#pragma unroll
        for (int b = 0; b < 3; ++b) {
            const int pos = b*32 + lane;
            if (pos < 72) z[b] = __fmaf_rn(__half2float(v[i+pos]), p, z[b]*factor);
        }
        sum = __fmaf_rn(sum, factor, p);
    }
#pragma unroll
    for (int b = 0; b < 3; ++b)
        if (32*b+lane < 72) out[base+32*b+lane] = z[b]*(1.f/sum);
}
} // namespace
