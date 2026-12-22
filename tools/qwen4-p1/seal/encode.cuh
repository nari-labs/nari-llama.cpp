// Compact K4 encoding and per-row scale refit.
#include <cuda_runtime.h>
#include "sealkv/viterbi.cuh"
#include "sealkv/constants.cuh"

namespace p1_seal {
using BF = __nv_bfloat16;
using Counter = unsigned long long;
constexpr unsigned mask = 0xffffffff;
__device__ float signs[128];
__device__ __half lut[1024];
__device__ uint32_t words[512];

static __half *d_lut;
static uint32_t *d_words;
static int configure(const float *s, const uint16_t *cb) {
    uint32_t w[512];
    for (int lane = 0; lane < 32; ++lane) {
        int j = lane % 8, a = 16 * (lane / 8) + (j % 4) + 2 * (j & 4);
        for (int p = 0; p < 16; ++p)
            w[16 * lane + p] = unsigned(cb[64*p+a]) | (unsigned(cb[64*p+a+4]) << 16);
    }
    cudaError_t e;
    if ((e = cudaMemcpyToSymbol(signs, s, sizeof(signs)))) return e;
    if ((e = cudaMemcpyToSymbol(lut, cb, sizeof(lut)))) return e;
    if ((e = cudaMemcpyToSymbol(words, w, sizeof(w)))) return e;
    if ((e = cudaGetSymbolAddress((void **)&d_lut, lut))) return e;
    if ((e = cudaGetSymbolAddress((void **)&d_words, words))) return e;
    return cudaFuncSetAttribute(viterbi_kernel<4,true,64>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                4*WARP_SMEM+2048);
}

// Each lane holds channels lane + 32*j. The signs follow the forward
// transform and precede the inverse, separately for each 128-wide half.
__device__ __forceinline__ void transform(float (&x)[4], int lane) {
    #pragma unroll
    for (int s = 1; s < 32; s *= 2) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float y = __shfl_xor_sync(mask, x[j], s);
            x[j] = lane & s ? y - x[j] : x[j] + y;
        }
    }
    float a=x[0]+x[1], b=x[0]-x[1], c=x[2]+x[3], d=x[2]-x[3];
    x[0]=a+c; x[1]=b+d; x[2]=a-c; x[3]=b-d;
}

__global__ void residuals(const BF *k, const BF *v, const int *blocks, float *base, float *stddev,
                          unsigned char *means, BF *mu_scale) {
    int g=blockIdx.x, tid=threadIdx.x, lane=tid%32, row=tid/32, role=g%4;
    if (g/4 >= blocks[0]) return;
    int block=blocks[g/4+1], b=block*4+role;
    __shared__ float values[16][128], mu[128], mx[128];
    int offset=(block*16+row)*256+(role%2)*128;
    const BF *raw=(role<2?k:v)+offset;
    float x[4];
    #pragma unroll
    for(int j=0;j<4;j++) x[j]=float(raw[lane+32*j]);
    transform(x,lane);
    #pragma unroll
    for(int j=0;j<4;j++) {
        int col=lane+32*j;
        values[row][col]=float(BF(x[j]*signs[col]));
    }
    __syncthreads();
    if (tid<128) {
        float y[16];
        #pragma unroll
        for(int j=0;j<16;j++) y[j]=values[j][tid];
        #pragma unroll
        for(int span=1;span<16;span*=2)
            for(int j=0;j<16;j+=span*2) y[j]+=y[j+span];
        mu[tid]=y[0]*(1.f/16);
        mx[tid]=fabsf(mu[tid]);
    }
    __syncthreads();
    for(int s=64;s;s>>=1) {
        if(tid<s) mx[tid]=fmaxf(mx[tid],mx[tid+s]);
        __syncthreads();
    }
    float ms=float(BF(mx[0]/7.f));
    if(tid==0) mu_scale[b]=BF(ms);
    if(tid<128) {
        int u=max(0,min(15,8+__float2int_rn(mu[tid]/fmaxf(ms,1.e-30f))));
        int hi=__shfl_xor_sync(mask,u,1);
        if(!(tid&1)) means[b*64+tid/2]=u+16*hi;
        mu[tid]=ms*(u-8);
    }
    __syncthreads();
    float sum=0;
    #pragma unroll
    for(int j=0;j<4;j++) {
        int col=lane+32*j;
        x[j]=values[row][col]-mu[col];
        base[(g*16+row)*128+col]=x[j];
        sum+=x[j];
    }
    for(int i=16;i;i/=2) sum+=__shfl_xor_sync(mask,sum,i);
    float var=0;
    for(int j=0;j<4;j++) {
        float a=x[j]-sum*(1.f/128);
        var+=a*a;
    }
    for(int i=16;i;i/=2) var+=__shfl_xor_sync(mask,var,i);
    if(!lane) stddev[g*16+row]=fmaxf(1.e-12f,sqrtf(var*(1.f/128)));
}

__global__ void scatter(const int *blocks,const int *tmp,const BF *sc,int *codes,BF *scales) {
    int g=blockIdx.x;
    if(g/4>=blocks[0]) return;
    int t=threadIdx.x, src=g*16+t/16, dst=(blocks[1+g/4]*16+t/16)*4+g%4;
    codes[dst*16+t%16]=tmp[src*16+t%16];
    if(!(t%16)) scales[dst]=sc[src];
}

__device__ __forceinline__ int boundary(int length) { return ((length+31)&~31)-256; }

__device__ __forceinline__ float sum_warp(float x) {
    for (int d = 16; d; d >>= 1) x += __shfl_xor_sync(mask, x, d);
    return x;
}

// One warp per scale. The scale is the only mutable component. Judge the proposal
// after inverse rotation and BF16 rounding, including the quantized block mean.
__global__ void refit_scales(const BF *k, const BF *v, const int *codes, BF *scales,
                             const unsigned char *means, const BF *mus, Counter *accepted, const int *active) {
    if (active && blockIdx.x>=active[0]*16) return;
    int r = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
    int role = r % 4, b = (r / 64) * 4 + role;
    const BF *raw = (role < 2 ? k : v) + (r / 4) * 256 + (role % 2) * 128;
    auto packed = reinterpret_cast<const unsigned char *>(codes + r * 16);
    float h[4], mu[4], u[4], offset[4], old[4], trial[4];
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        int d = lane + 32 * j, p = d / 2, shift = 4 * (d & 1);
        unsigned w = unsigned(packed[p]) | (unsigned(packed[(p+1)&63]) << 8);
        h[j] = float(lut[(w >> shift) & 1023]);
        mu[j] = (((means[b*64+p] >> shift) & 15) - 8) * float(mus[b]);
        u[j] = h[j] * signs[d];
        offset[j] = mu[j] * signs[d];
        old[j] = (h[j] * float(scales[r]) + mu[j]) * signs[d];
    }
    transform(u, lane);
    transform(offset, lane);
    transform(old, lane);
    float xy = 0, yy = 0;
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        xy += (float(raw[lane+32*j]) - offset[j]) * u[j];
        yy += u[j] * u[j];
    }
    float s = float(BF(fmaxf(0.f, sum_warp(xy) / fmaxf(1e-20f, sum_warp(yy)))));
    #pragma unroll
    for (int j = 0; j < 4; j++)
        trial[j] = (h[j] * s + mu[j]) * signs[lane+32*j];
    transform(trial, lane);
    float before = 0, after = 0;
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        float x = raw[lane+32*j];
        float a = float(BF(old[j])) - x, b = float(BF(trial[j])) - x;
        before += a*a;
        after += b*b;
    }
    bool improve = sum_warp(after) < sum_warp(before);
    if (!lane && improve) {
        scales[r] = BF(s);
        atomicAdd(accepted, 1ULL);
    }
}
} // namespace p1_seal
