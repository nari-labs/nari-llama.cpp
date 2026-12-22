// Copyright 2026 The SealKV Authors. Apache-2.0, see LICENSE.
// Modified from sealkv/csrc/encode_k4.cu for P1.
// Keep the two-pass encoder and bound live blocks and rows on device.
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>

namespace {

#include "encoder_intrinsics.h"

constexpr int T = 128, SR = 64, NENT = 129;
constexpr int ENT = SR * 2;                                   // bytes per history entry
constexpr int WARP_SMEM = NENT * ENT + T * 2 + T;             // history + W row + state record: 16896 B

__device__ __forceinline__ int tpos(int s) { return (s & 3) * 16 + (s >> 2); }
__device__ __forceinline__ __half2 u2h(uint32_t v) { __half2 r; *reinterpret_cast<uint32_t*>(&r) = v; return r; }
__device__ __forceinline__ __half2 hmin3(__half2 a, __half2 b, __half2 c) { return row_min2(row_min2(a, b), c); }

// forward step: Ain / Aout = history entries (bytes), W broadcast value, lane codebook words
__device__ __forceinline__ void fstep(const unsigned char* __restrict__ Ain, unsigned char* __restrict__ Aout,
                                      __half w, const uint32_t (&cbw)[16], int aoff, int wpos4) {
    const uint4 v0 = *reinterpret_cast<const uint4*>(Ain + aoff);
    const uint4 v1 = *reinterpret_cast<const uint4*>(Ain + aoff + 16);
    const uint32_t A[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
    const __half2 W2 = __half2half2(w);
    __half2 c[16];
#pragma unroll
    for (int p = 0; p < 16; ++p) {
        const __half2 d = __hsub2(W2, u2h(cbw[p]));
        const __half2 a = (p & 1) ? __high2half2(u2h(A[p >> 1])) : __low2half2(u2h(A[p >> 1]));
        c[p] = __hfma2(d, d, a);
    }
    const __half2 m1 = hmin3(c[0], c[1], c[2]), m2 = hmin3(c[3], c[4], c[5]), m3 = hmin3(c[6], c[7], c[8]);
    const __half2 m4 = hmin3(c[9], c[10], c[11]), m5 = hmin3(c[12], c[13], c[14]);
    const __half2 m = row_min2(hmin3(m1, m2, m3), hmin3(m4, m5, c[15]));
    *reinterpret_cast<__half2*>(Aout + wpos4) = m;
}

// backtrace step (branch-free): returns full state s = 64p* + state
__device__ __forceinline__ int bstep(const unsigned char* __restrict__ Abefore, __half w,
                                     const __half* __restrict__ cbT, int state, int p) {
    const __half a = *reinterpret_cast<const __half*>(Abefore + 2 * tpos((64 * p + state) >> 4));
    const __half d = __hsub(w, cbT[state * 16 + p]);
    const __half cost = __hfma(d, d, a);
    const uint32_t cand = (static_cast<uint32_t>(__half_as_ushort(cost)) << 16) | static_cast<uint32_t>(p);
    return 64 * static_cast<int>(__reduce_min_sync(ROW_MASK, cand) & 15u) + state;
}

// Backtrace step (same numerics as bstep): state (warp-uniform, the state after this step) -> the state before it.
// Candidate p = lane & 15 (lanes 16..31 duplicate it). The code this step emits is state & 15, whatever the winning
// p is, so callers record the state sequence and pack the codes afterwards.
__device__ __forceinline__ int bstep2(const unsigned char* __restrict__ Aent, __half w, const unsigned char* __restrict__ cbTb,
                                      int state, int p2, uint32_t p) {
    const __half a = *reinterpret_cast<const __half*>(Aent + ((state >> 4) << 5) + p2);
    const __half c = *reinterpret_cast<const __half*>(cbTb + (state << 5) + p2);
    const __half d = __hsub(w, c);
    const __half cost = __hfma(d, d, a);
    const uint32_t cand = __byte_perm(p, static_cast<uint32_t>(__half_as_ushort(cost)), 0x5410);
    const uint32_t r = __reduce_min_sync(ROW_MASK, cand);
    return static_cast<int>(((r & 15u) << 2) | static_cast<uint32_t>(state >> 4));
}

// Backtrace step with a shorter dependency chain: the current state s is carried as (r, hp), s = 4*(r & 15) + hp,
// where r is the previous step's packed min (warp-uniform). Then s >> 4 = (r >> 2) & 3, so a[4p + (s >> 4)] is at
// Akp2 + ((r & 12) << 3), and cb[64p + s] is at cbh + ((r & 15) << 7). Returns the new packed min; the state before
// this step is 4*(r' & 15) + ((r >> 2) & 3).
__device__ __forceinline__ uint32_t bstep3(const unsigned char* __restrict__ Akp2, __half w,
                                           const unsigned char* __restrict__ cbh, uint32_t r, uint32_t p) {
    const __half a = *reinterpret_cast<const __half*>(Akp2 + ((r & 12u) << 3));
    const __half c = *reinterpret_cast<const __half*>(cbh + ((r & 15u) << 7));
    const __half2 d = __hsub2(__half2half2(w), __half2half2(c));
    const __half2 cost = __hfma2(d, d, __half2half2(a));
    const uint32_t cand = __byte_perm(p, *reinterpret_cast<const uint32_t*>(&cost), 0x5410);
    return __reduce_min_sync(ROW_MASK, cand);
}
__device__ __forceinline__ int st_of(uint32_t r, int hp) { return static_cast<int>(((r & 15u) << 2) | static_cast<uint32_t>(hp)); }

// code word from 8 recorded states: byte j of the 8-byte-aligned run holds the state whose low nibble is the code of
// column (base + 7 - j), i.e. nibble position 7 - j of the word
__device__ __forceinline__ uint32_t pack_rev8(const unsigned char* run) {
    const uint2 v = *reinterpret_cast<const uint2*>(run);
    uint32_t w = 0u;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        w |= ((v.x >> (8 * j)) & 15u) << (4 * (7 - j));
        w |= ((v.y >> (8 * j)) & 15u) << (4 * (3 - j));
    }
    return w;
}

template <int WARPS, bool F32, int CTX>
__global__ void __launch_bounds__(32 * WARPS)
viterbi_kernel(const __half* __restrict__ W, const float* __restrict__ X, const float* __restrict__ STD,
               const __half* __restrict__ cb, const uint32_t* __restrict__ cbw_tab, int32_t* __restrict__ codes_a,
               __nv_bfloat16* __restrict__ scale_a, int R, int rin, int rout, int R1, int32_t* __restrict__ codes_b,
               __nv_bfloat16* __restrict__ scale_b, const int* active) {
    if (blockIdx.x * WARPS >= 64 * active[0]) return;
    extern __shared__ __align__(16) unsigned char smem[];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    unsigned char* H = smem + warp * WARP_SMEM;
    __half* Wr = reinterpret_cast<__half*>(H + NENT * ENT);
    unsigned char* S1 = H + NENT * ENT + T * 2;                           // backtrace state record
    __half* cbT = reinterpret_cast<__half*>(smem + WARPS * WARP_SMEM);   // cbT[sr * 16 + p] = cb[64p + sr]
    const unsigned char* cbTb = reinterpret_cast<const unsigned char*>(cbT);
    for (int i = threadIdx.x; i < 1024; i += blockDim.x) cbT[(i & 63) * 16 + (i >> 6)] = cb[i];

    const int h = lane >> 3, j = lane & 7;
    const int aoff = h * 32;                                          // bytes: group h's 16 predecessor costs
    const int wpos4 = 2 * ((j & 3) * 16 + 4 * h + 2 * (j >> 2));      // bytes: tpos(sr1) * 2 (4-byte aligned)
    uint32_t cbw[16];
#pragma unroll
    for (int p = 0; p < 16; ++p) cbw[p] = __ldg(cbw_tab + lane * 16 + p);
    const int sA = 4 * ((2 * lane) & 15) + ((2 * lane) >> 4), sB = 4 * ((2 * lane + 1) & 15) + ((2 * lane + 1) >> 4);
    const int pl = lane & 15, p2 = 2 * pl;
    __syncthreads();

    const __half hinf = __ushort_as_half(0x7C00), hzero = __ushort_as_half(0);
    for (int grow = blockIdx.x * WARPS + warp; grow < R; grow += gridDim.x * WARPS) {
        if (grow >= 64 * active[0]) break;
        const bool second = grow >= R1;
        const int row = second ? grow - R1 : grow;                     // row within its destination
        int32_t* __restrict__ codes = second ? codes_b : codes_a;
        __nv_bfloat16* __restrict__ scale_out = second ? scale_b : scale_a;
        if constexpr (F32) {
            // sf = 2 / std (fp32 IEEE div), xn = fp16_rn(x * sf) (fp32 mul)
            const float sd = STD[grow];
            const float sf = 2.0f / sd;
            const float4 v = reinterpret_cast<const float4*>(X + static_cast<size_t>(grow) * T)[lane];
            __half2 lo = __halves2half2(row_scale_half(v.x, sf), row_scale_half(v.y, sf));
            __half2 hi = __halves2half2(row_scale_half(v.z, sf), row_scale_half(v.w, sf));
            uint2 pk; pk.x = *reinterpret_cast<uint32_t*>(&lo); pk.y = *reinterpret_cast<uint32_t*>(&hi);
            reinterpret_cast<uint2*>(Wr)[lane] = pk;
            if (lane == 0) scale_out[static_cast<size_t>(row / rin) * rout + (row % rin)] = row_bf16(sd / 2.0f);
        } else {
            reinterpret_cast<uint2*>(Wr)[lane] = reinterpret_cast<const uint2*>(W + static_cast<size_t>(grow) * T)[lane];
        }
        reinterpret_cast<uint32_t*>(H)[lane] = 0u;
        __syncwarp();
        // forward1 over 2*CTX columns around the wrap point: steps 0..CTX-1 ping-pong 0 <-> 1 (column CTX-1-t),
        // steps CTX..2CTX-1 entry t-CTX+2 -> t-CTX+3 (column 127+CTX-t). CTX = 64 gives the bit-exact search;
        // CTX < 64 narrows the context used to pick the tail-biting wrap state (not bit-exact).
#pragma unroll 1
        for (int t = 0; t < CTX; t += 2) {
            fstep(H, H + ENT, Wr[CTX - 1 - t], cbw, aoff, wpos4);
            __syncwarp();
            fstep(H + ENT, (t + 2 < CTX) ? H : H + 2 * ENT, Wr[CTX - 2 - t], cbw, aoff, wpos4);
            __syncwarp();
        }
        {
            const unsigned char* src = H + 2 * ENT;
#pragma unroll 2
            for (int t = CTX; t < 2 * CTX; ++t, src += ENT) {
                fstep(src, const_cast<unsigned char*>(src) + ENT, Wr[127 + CTX - t], cbw, aoff, wpos4);
                __syncwarp();
            }
        }
        // terminal argmin over entry CTX+2 (lowest index on ties)
        const unsigned char* Af = H + (CTX + 2) * ENT;
        const int s0 = 2 * lane, s1 = 2 * lane + 1;
        const uint32_t k0 = (static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(Af + 2 * tpos(s0))) << 16) | s0;
        const uint32_t k1 = (static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(Af + 2 * tpos(s1))) << 16) | s1;
        int state = static_cast<int>(__reduce_min_sync(ROW_MASK, min(k0, k1)) & 0xFFFFu);
        // half backtrace t = 127..64: a before step t = entry t - 62, column 191 - t
        {
            uint32_t r = static_cast<uint32_t>(state) >> 2; int hp = state & 3;
#pragma unroll 8
            for (int t = 2 * CTX - 1; t >= CTX; --t) {
                const uint32_t rn = bstep3(H + (t - CTX + 2) * ENT + p2, Wr[127 + CTX - t], cbTb + p2 + (hp << 5), r, pl);
                hp = static_cast<int>((r >> 2) & 3u); r = rn;
            }
            state = st_of(r, hp);
        }
        const int mid = state;
        __syncwarp();
        // forward2: entry 0 = inf except mid; step t: entry t -> t+1, column 127 - t
        reinterpret_cast<__half2*>(H)[lane] = __halves2half2(sA == mid ? hzero : hinf, sB == mid ? hzero : hinf);
        __syncwarp();
        {
            const unsigned char* src = H;
#pragma unroll 2
            for (int t = 0; t < T; ++t, src += ENT) {
                fstep(src, const_cast<unsigned char*>(src) + ENT, Wr[127 - t], cbw, aoff, wpos4);
                __syncwarp();
            }
        }
        // full backtrace from mid, recording the state after each step t (its low nibble is column 127 - t's code);
        // nibble c -> word c >> 3, bits 4 (c & 7): lane l's columns 8l..8l+7 are steps 127-8l-7..127-8l
        {
            uint32_t r = static_cast<uint32_t>(mid) >> 2; int hp = mid & 3;
#pragma unroll 8
            for (int t = T - 1; t >= 0; --t) {
                S1[t] = static_cast<unsigned char>(st_of(r, hp));
                const uint32_t rn = bstep3(H + t * ENT + p2, Wr[127 - t], cbTb + p2 + (hp << 5), r, pl);
                hp = static_cast<int>((r >> 2) & 3u); r = rn;
            }
        }
        __syncwarp();
        if (lane < 16) codes[(static_cast<size_t>(row / rin) * rout + (row % rin)) * 16 + lane] =
            static_cast<int32_t>(pack_rev8(S1 + 120 - 8 * (lane & 15)));
        __syncwarp();
    }
}



}
