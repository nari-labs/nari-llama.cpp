// Arithmetic of the pinned AVX512 CPU projector, expressed in CUDA.
// Keep contraction explicit. Reassociation at the FP16 boundaries changes
// a significant fraction of the packed language model's expert selections.
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace {

constexpr int width = 1152;
constexpr unsigned warp_mask = 0xffffffffu;

__device__ __forceinline__ float reduce16(float x) {
    // _mm512_reduce_add_ps: upper + lower halves, repeated down to one.
#pragma unroll
    for (int i = 8; i; i >>= 1)
        x += __shfl_xor_sync(warp_mask, x, i);
    return x;
}

__global__ void patches(half *dst, const float *src, int w, int h) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= w*h*768) return;
    const int tile = i / 768, c = (i / 256) % 3;
    const int x = (tile % w)*16 + i%16, y = (tile / w)*16 + (i/16)%16;
    dst[i] = __float2half_rn(src[x + 16*w*(y + 16*h*c)]);
}

struct Strides { int n0, n1, n2, s0, s1, s2, s3; };

template<class T>
__global__ void contiguous(T *dst, const float *src, int count, Strides s) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const int j = i/s.n0, k = j/s.n1;
    dst[i] = T(src[(i%s.n0)*s.s0 + (j%s.n1)*s.s1 + (k%s.n2)*s.s2 + (k/s.n2)*s.s3]);
}

__global__ void interpolate(float *dst, const float *grid, int w, int h) {
    // The learned 48x48 embedding has 1152 values per grid point.
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= w*h*width) return;
    const int x = index % w, y = (index / w) % h, c = index/(w*h);
    const float u = x / ((w-1)/47.f), v = y / ((h-1)/47.f);
    const int x0 = min(47, int(u)), y0 = min(47, int(v));
    const int x1 = min(47, x0+1), y1 = min(47, y0+1);
    const float dx = u-x0, dy = v-y0;
    const float a = grid[c + width*(x0 + 48*y0)], b = grid[c + width*(x1 + 48*y0)];
    const float d = grid[c + width*(x1 + 48*y1)], e = grid[c + width*(x0 + 48*y1)];
    float val = __fmaf_rn(a*(1-dx), 1-dy, (b*dx)*(1-dy));
    val = __fmaf_rn(e*(1-dx), dy, val);
    dst[index] = __fmaf_rn(d*dx, dy, val);
}

__global__ void binary(float *dst, const float *x, const float *y, int len, int repeat, bool mul) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < len) dst[i] = mul ? x[i]*y[i%repeat] : x[i]+y[i%repeat];
}

__global__ void gelu(float *dst, const float *x, const half *table, int len) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= len) return;
    const float z = x[i];
    dst[i] = z <= -10 ? 0.f : z >= 10 ? z : __half2float(table[__half_as_ushort(__float2half_rn(z))]);
}

__global__ void norm(float *dst, const float *src, float eps) {
    constexpr int lanes = 128;
    __shared__ float x[width], sums[width/16], mean, scale;
    const int id = threadIdx.x, off = blockIdx.x * width;
    for (int i = id; i < width; i += lanes) x[i] = src[off+i];
    __syncthreads();
    if (id == 0) {
        double sum = 0;
        for (int i = 0; i < width; ++i) sum += x[i];
        mean = float(sum) / width;
    }
    __syncthreads();
    for (int i = id; i < width; i += lanes) {
        const float z = x[i] - mean;
        const float sum = reduce16(z*z);
        x[i] = z;
        if (i % 16 == 0) sums[i/16] = sum;
    }
    __syncthreads();
    if (id == 0) {
        double sum = 0;
        for (int i = 0; i < width/16; ++i) sum += sums[i];
        scale = 1.f / sqrtf(float(sum/width) + eps);
    }
    __syncthreads();
    for (int i = id; i < width; i += lanes) dst[off+i] = x[i] * scale;
}

__global__ void rotate(float *dst, const float *qkv, const int *pos, const float2 *trig, int n, int limit) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n*width/2) return;
    const int patch = i / (width/2), offset = (i/36)*72 + i%36;
    const int p = pos[patch + ((i%36)/18)*n];
    if (unsigned(p) >= unsigned(limit)) asm("trap;");
    const float2 cs = trig[p*18 + i%18];
    const float a = qkv[offset + patch*2*width], b = qkv[offset + patch*2*width + 36];
    dst[offset]    = __fmaf_rn(a, cs.x, -b*cs.y);
    dst[offset+36] = __fmaf_rn(a, cs.y,  b*cs.x);
}

// The FP16 patch convolution and the 110 learned matrix products all run
// B18's 16-way dot product. Each half warp holds an 8x8 output tile, with
// lanes advancing along K in steps of 16, then reducing like AVX512.
template<class T>
__global__ void product(float *dst, const half *a, const T *b, int m, int n, int k) {
    constexpr int tile = 8;
    const int g = threadIdx.x/16, lane = threadIdx.x%16;
    const int row = blockIdx.x*32 + (g%4)*tile, col = blockIdx.y*16 + (g/4)*tile;
    // Read a valid tile on tail warps to keep all shuffle masks populated.
    const int ra = min(row, m-1), rb = min(col, n-1);
    float acc[tile][tile] = {};
    for (int i = lane; i < k; i += 16) {
        float av[tile], bv[tile];
#pragma unroll
        for (int j = 0; j < tile; ++j) {
            av[j] = __half2float(a[min(ra+j, m-1)*k + i]);
            bv[j] = float(b[min(rb+j, n-1)*k + i]);
        }
#pragma unroll
        for (int y = 0; y < tile; ++y)
#pragma unroll
            for (int x = 0; x < tile; ++x)
                acc[y][x] = __fmaf_rn(av[x], bv[y], acc[y][x]);
    }
    // Butterfly exchange reduces a pair of products in one shuffle.
#pragma unroll
    for (int block = 0; block < 4; ++block) {
        float tmp[16];
#pragma unroll
        for (int j = 0; j < 16; ++j)
            tmp[j] = acc[2*block+j/8][j%8];
#pragma unroll
        for (int mask = 8; mask; mask >>= 1)
#pragma unroll
            for (int j = 0; j < mask; ++j) {
                const float send = (lane & mask) ? tmp[j] : tmp[j+mask];
                const float keep = (lane & mask) ? tmp[j+mask] : tmp[j];
                tmp[j] = keep + __shfl_xor_sync(warp_mask, send, mask);
            }
        const int x = row + lane%8, y = col + 2*block + lane/8;
        if (x < m && y < n) dst[y*m+x] = tmp[0];
    }
}

} // namespace
