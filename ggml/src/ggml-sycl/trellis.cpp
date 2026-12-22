// trellis-coded linear (GGML_OP_TRELLIS, see ggml_trellis_mul_mat) on SYCL.
// The full pipeline runs on the device for the descriptors
// ggml_sycl_trellis_is_device_path() accepts (rows 0/1-block/2-whole-slice, cols
// 1-block/2-whole-slice, one whole part, contiguous-or-padded x): input gather
// (trellis_in_gather_sycl) or row staging, fold_pre -> RHT or whole-slice Hadamard
// -> product (trellis_product_xmx_sycl, ESIMD DPAS, else trellis_product_simple_sycl)
// -> output RHT/post -> output gather (trellis_out_gather_sycl). Everything else keeps
// the CPU-reference fallback at the bottom of ggml_sycl_trellis(): host-staged tensors
// plus ggml_compute_forward_trellis, so an unsupported descriptor stays correct instead
// of aborting.
// The gather kernels are exact ports of ggml/src/ggml-cuda/trellis.cu (USM pointers,
// nd_range grid shaped like the CUDA launch, reqd_sub_group_size). NOTE: the original
// port trellis_gather_sycl / trellis_gather_multi_sycl are still defined below but have
// no call sites left - the staged gather replaced them.
#include <sycl/sycl.hpp>

#include <algorithm>
#include <cstdlib>
#include <type_traits>
#include <vector>

#include "common.hpp"
#include "trellis.hpp"
#include "trellis_xmx.hpp"

#include "ggml-cpu.h"
#include "../ggml-cpu/ggml-cpu-impl.h"
#include "../ggml-cpu/trellis.h"

// dst[t * dst_stride + j] = src[t * src_stride + idx[j]] for j < n, t < rows
// (exact port of trellis_gather, ggml/src/ggml-cuda/trellis.cu:20)
static void trellis_gather_sycl(sycl::queue & q, const float * src, int64_t src_stride,
                                const int32_t * idx, float * dst, int64_t dst_stride,
                                int n, int64_t rows) {
    constexpr int threads = 256;
    const int blocks = std::min<int>((n + threads - 1) / threads, 64);
    const int64_t span = (int64_t) blocks * threads;
    for (int64_t r0 = 0; r0 < rows; r0 += 65535) {
        const int64_t nr = std::min<int64_t>(rows - r0, 65535);
        q.parallel_for(sycl::nd_range<2>(sycl::range<2>((size_t) nr, (size_t) span),
                                         sycl::range<2>(1, threads)),
            [=](sycl::nd_item<2> item) [[intel::reqd_sub_group_size(32)]] {
                const int64_t t = item.get_global_id(0);
                int64_t j = item.get_group(1) * (int64_t) threads + item.get_local_id(1);
                for (; j < n; j += span) {
                    dst[(r0 + t) * dst_stride + j] = src[(r0 + t) * src_stride + idx[j]];
                }
            });
    }
    //SelfReview H2: in-order queue - no host wait (removed).
}

// up to 8 gathers of N x T products at once (an input group's output gathers): segment id
// on the outer axis, dst[t * n + j] = src[t * n + idx[j]] at stride n
// (exact port of trellis_gather_multi, ggml/src/ggml-cuda/trellis.cu:54; wired into the
// group path in stage 2)
struct trellis_gather_seg {
    const float * src;
    const int32_t * idx;
    float * dst;
    int n;
};
struct trellis_gather_set {
    trellis_gather_seg seg[8];
};

static void trellis_gather_multi_sycl(sycl::queue & q, const trellis_gather_set & set, int nseg,
                                      int64_t rows) {
    constexpr int threads = 256;
    int maxn = 1;
    for (int s = 0; s < nseg; ++s) {
        maxn = std::max(maxn, set.seg[s].n);
    }
    const int blocks = std::min<int>((maxn + threads - 1) / threads, 64);
    const int64_t span = (int64_t) blocks * threads;
    q.parallel_for(sycl::nd_range<3>(sycl::range<3>((size_t) nseg, (size_t) rows, (size_t) span),
                                     sycl::range<3>(1, 1, threads)),
        [=](sycl::nd_item<3> item) [[intel::reqd_sub_group_size(32)]] {
            const trellis_gather_seg g = set.seg[item.get_global_id(0)];
            const int64_t t = item.get_global_id(1);
            int64_t j = item.get_group(2) * (int64_t) threads + item.get_local_id(2);
            for (; j < g.n; j += span) {
                g.dst[t * g.n + j] = g.src[t * g.n + g.idx[j]];
            }
        });
    //SelfReview H2: in-order queue - no host wait (removed).
}

// Stage 2 v1: device product WITHOUT sub_group assumptions.
// One work-item computes one output row for one batch column, serially over K.
// Grid = (N, T), local = (1, 1) so every work-item is independent - no barriers,
// no reductions, no lane-order dependence. Parallelism = N*T work-items.
// Correctness first (this is the spec's 1e-5 gate); a sub_group/SGEMM variant is
// stage 3 once the device path is proven.
static float trellis_value_sycl(uint32_t state) {
    const uint32_t x = state * 0x83DCD12Du;
    return (float)((int)(((x >> 2) & 63) + ((x >> 10) & 63) + ((x >> 18) & 63) + ((x >> 26) & 63)) - 126);
}
// NeonRank5 (docs/NEON_XMX_REVIEW_2026-11-27.md section 2 rank #5): the gathers
// used a bare sycl::range<2> launch, so the runtime picked the work-group shape.
// For prime/small T it picks badly (observed (1,16) and (7,16)), leaving the
// sub-group partially idle. An explicit nd_range with a fixed 256-wide local
// range and a declared sub-group size removes the guesswork.
static constexpr int TRELLIS_GATHER_WG = 256;

// Stage 3c: output gather on device - y_dst[t*N + i] = y_src[t*N + gout[i]].
static void trellis_out_gather_sycl(sycl::queue & q, const float * src,
                                    const int32_t * gout, float * dst,
                                    int64_t N, int64_t T) {
    if (N <= 0 || T <= 0) return;
    const int64_t nblk = (N + TRELLIS_GATHER_WG - 1) / TRELLIS_GATHER_WG;
    q.parallel_for(
        sycl::nd_range<2>(sycl::range<2>((size_t) T, (size_t)(nblk * TRELLIS_GATHER_WG)),
                          sycl::range<2>(1, TRELLIS_GATHER_WG)),
        [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
            const int64_t t = (int64_t) it.get_global_id(0);
            const int64_t i = (int64_t) it.get_global_id(1);
            if (i < N) {
                dst[t * N + i] = src[t * N + gout[(size_t) i]];
            }
        });
    //SelfReview H2: in-order queue - no host wait (removed).
}

// Stage 3c: input gather on device - v[j] = x[gin[j]] per row of K.
// NeonRank7: src_stride is the SOURCE row stride in floats. It equals K for a
// packed x and K + pad for a padded batch view. Reading src[t * K + ...] here
// (the pre-Rank7 form) silently indexes the wrong row for every t > 0 as soon
// as x is padded, which the harness catches as ERR ~1.5 on the x_pad cases.
static void trellis_in_gather_sycl(sycl::queue & q, const float * src, int64_t src_stride,
                                   const int32_t * gin, float * dstf,
                                   int64_t K, int64_t T) {
    if (K <= 0 || T <= 0) return;
    const int64_t nblk = (K + TRELLIS_GATHER_WG - 1) / TRELLIS_GATHER_WG;
    q.parallel_for(
        sycl::nd_range<2>(sycl::range<2>((size_t) T, (size_t)(nblk * TRELLIS_GATHER_WG)),
                          sycl::range<2>(1, TRELLIS_GATHER_WG)),
        [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
            const int64_t t = (int64_t) it.get_global_id(0);
            const int64_t j = (int64_t) it.get_global_id(1);
            if (j < K) {
                dstf[t * K + j] = src[t * src_stride + gin[(size_t) j]];
            }
        });
    //SelfReview H2: in-order queue - no host wait (removed).
}

// NeonRank7: stage a padded x (row stride x_stride floats) into a packed
// K x T buffer on the device. Only reached when nb[1] != K*sizeof(float).
static void trellis_stage_x_sycl(sycl::queue & q, const float * src, float * dst,
                                 int64_t K, int64_t T, int64_t src_stride) {
    if (K <= 0 || T <= 0) return;
    const int64_t nblk = (K + TRELLIS_GATHER_WG - 1) / TRELLIS_GATHER_WG;
    q.parallel_for(
        sycl::nd_range<2>(sycl::range<2>((size_t) T, (size_t)(nblk * TRELLIS_GATHER_WG)),
                          sycl::range<2>(1, TRELLIS_GATHER_WG)),
        [=](sycl::nd_item<2> it) {
            const int64_t t = (int64_t) it.get_global_id(0);
            const int64_t j = (int64_t) it.get_global_id(1);
            if (j < K) {
                dst[t * K + j] = src[t * src_stride + j];
            }
        });
}

// Stage 3: fold pre[j] into a staged x (K x T), device-side.
// NeonRank4 (docs/NEON_XMX_REVIEW_2026-11-27.md section 2 rank #4): the old
// form was a flat range<1>(K*T) with a 64-bit `idx % K` per element. The 2D
// launch makes the column the fast axis so `pre[j]` is indexed directly - no
// integer division in the inner loop - and the row/column split is explicit.
static void trellis_fold_pre_sycl(sycl::queue & q, float * xr,
                                  const float * pre, int64_t K, int64_t T) {
    if (K <= 0 || T <= 0) return;
    const int64_t nblk = (K + TRELLIS_GATHER_WG - 1) / TRELLIS_GATHER_WG;
    q.parallel_for(
        sycl::nd_range<2>(sycl::range<2>((size_t) T, (size_t)(nblk * TRELLIS_GATHER_WG)),
                          sycl::range<2>(1, TRELLIS_GATHER_WG)),
        [=](sycl::nd_item<2> it) {
            const int64_t t = (int64_t) it.get_global_id(0);
            const int64_t j = (int64_t) it.get_global_id(1);
            if (j < K) {
                xr[t * K + j] *= pre[j];
            }
        });
    //SelfReview H2: in-order queue - no host wait (removed).
}

// Neon section 1: fold s16[j/16] into x, compute the per-token dynamic scale
// x_norm[t] = max(|x*s16|)/256, and convert to fp16 x_h. This is the FP16
// dynamic-range guard the review requires (section 3 note 1): without it an
// adversarial row with |x*s16| > 65504 overflows fp16 to Inf, or underflows to
// zero, and the 1e-5 NMSE gate fails.
//
// One work-group of 256 (SG16) per token. The two reductions are over a
// sub-group first, then across the 16 sub-group leaders through SLM.
static void trellis_prep_x_fp16_sycl(sycl::queue & q,
                                     const float * __restrict__ x_in,
                                     const sycl::half * __restrict__ s16,
                                     sycl::half * __restrict__ x_h,
                                     float * __restrict__ x_norm,
                                     int64_t K, int64_t T) {
    constexpr int WG = 256;
    constexpr int NSG = WG / 16;
    q.submit([&](sycl::handler & cgh) {
        sycl::local_accessor<float, 1> smax(sycl::range<1>(NSG), cgh);
        cgh.parallel_for(
            sycl::nd_range<2>(sycl::range<2>((size_t) T, WG), sycl::range<2>(1, WG)),
            [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(16)]] {
                const int64_t t   = (int64_t) item.get_global_id(0);
                const int     tid = (int) item.get_local_id(1);
                const auto    sg  = item.get_sub_group();
                const float * xr  = x_in + t * K;

                float lmax = 0.0f;
                for (int64_t j = tid; j < K; j += WG) {
                    lmax = sycl::fmax(lmax, sycl::fabs(xr[j] * (float) s16[j >> 4]));
                }
                lmax = sycl::reduce_over_group(sg, lmax, sycl::maximum<float>());
                if (sg.get_local_linear_id() == 0) smax[sg.get_group_linear_id()] = lmax;
                item.barrier(sycl::access::fence_space::local_space);

                if (sg.get_group_linear_id() == 0) {
                    const int lane = (int) sg.get_local_linear_id();
                    float v = (lane < NSG) ? smax[lane] : 0.0f;
                    v = sycl::reduce_over_group(sg, v, sycl::maximum<float>());
                    if (lane == 0) {
                        // norm = max/256 keeps the largest |x_h| at 256, safely
                        // inside fp16 range; degenerate rows fall back to 1.
                        const float norm = (v > 0.0f && sycl::isfinite(v)) ? (v * (1.0f / 256.0f)) : 1.0f;
                        smax[0]   = 1.0f / norm;
                        x_norm[t] = norm;
                    }
                }
                item.barrier(sycl::access::fence_space::local_space);

                const float inv_norm = smax[0];
                sycl::half * xh_row = x_h + t * K;
                for (int64_t j = tid; j < K; j += WG) {
                    xh_row[j] = sycl::half(xr[j] * (float) s16[j >> 4] * inv_norm);
                }
            });
    });
}

// Neon section 1 entry point: the XMX/DPAS product. Returns false (having done
// nothing) when the shape or the device does not qualify, so the caller keeps
// trellis_product_simple_sycl.
static bool trellis_product_xmx_sycl(ggml_backend_sycl_context & ctx, sycl::queue & q,
                                     const uint32_t * codes, const sycl::half * scales,
                                     const float * x, const float * post, float * y,
                                     int bits, int64_t K, int64_t N, int64_t T) {
#if defined(GGML_SYCL_MMVQ_HAS_XMX) && defined(GGML_SYCL_SUPPORT_XMX)
    if (!ggml_sycl_xmx_enabled(ctx.device)) return false;
    if (!ggml_sycl_trellis_xmx::supported(bits, K, N, T)) return false;
    using namespace ggml_sycl_trellis_xmx;

    ggml_sycl_pool_alloc<sycl::half> x_h_buf(ctx.pool());
    ggml_sycl_pool_alloc<float>      x_norm_buf(ctx.pool());
    sycl::half * x_h = x_h_buf.alloc((size_t)(K * T));
    float * x_norm   = x_norm_buf.alloc((size_t) T);
    if (x_h == nullptr || x_norm == nullptr) return false;

    // Measured 2026-11-27: this prep is ~2% of total time (tg32 5.51 -> 5.64
    // with it skipped, an upper bound since skipping corrupts results). It is
    // NOT the bottleneck, so it is deliberately left simple and correct here.
    trellis_prep_x_fp16_sycl(q, x, scales, x_h, x_norm, K, T);
    switch (bits) {
        case 1: dispatch_trellis_xmx_bits<1>(q, codes, x_h, x_norm, post, y, K, N, T); return true;
        case 2: dispatch_trellis_xmx_bits<2>(q, codes, x_h, x_norm, post, y, K, N, T); return true;
        case 3: dispatch_trellis_xmx_bits<3>(q, codes, x_h, x_norm, post, y, K, N, T); return true;
        case 4: dispatch_trellis_xmx_bits<4>(q, codes, x_h, x_norm, post, y, K, N, T); return true;
        case 5: dispatch_trellis_xmx_bits<5>(q, codes, x_h, x_norm, post, y, K, N, T); return true;
        case 6: dispatch_trellis_xmx_bits<6>(q, codes, x_h, x_norm, post, y, K, N, T); return true;
        case 7: dispatch_trellis_xmx_bits<7>(q, codes, x_h, x_norm, post, y, K, N, T); return true;
        case 8: dispatch_trellis_xmx_bits<8>(q, codes, x_h, x_norm, post, y, K, N, T); return true;
        default: return false;
    }
#else
    GGML_UNUSED(ctx); GGML_UNUSED(q); GGML_UNUSED(codes); GGML_UNUSED(scales);
    GGML_UNUSED(x); GGML_UNUSED(post); GGML_UNUSED(y); GGML_UNUSED(bits);
    GGML_UNUSED(K); GGML_UNUSED(N); GGML_UNUSED(T);
    return false;
#endif
}

static void trellis_product_simple_sycl(sycl::queue & q,
        const uint32_t * codes, const sycl::half * scales,
        const float * x, const float * pre, const float * post, float * y,
        int bits, int64_t K, int64_t N, int64_t T) {
    const int32_t total = 256 * bits;
    const int32_t nw = 8 * bits;
    //PerfFix (sycl-neon audit MEDIUM): range<2>(T,N) makes row the fastest-varying
    //axis so consecutive work-items write contiguous y[col*N + row]; the old
    //range<2>(N,T) put the batch on the fast axis (stride-N uncoalesced writes).
    //Read the two tile words DIRECTLY instead of copying all nw (up to 48) words
    //into a private buf[49] on every j: CPU does tile[w] | tile[(w+1)%nw];
    //word+1<nw?word+1:0 is byte-identical and removes the GRF spill + ~24x loads.
    q.parallel_for(sycl::range<2>((size_t)T, (size_t)N),
        [=](sycl::item<2> it) {
            const int64_t col = (int64_t)it.get_id(0);
            const int64_t row = (int64_t)it.get_id(1);
            const uint32_t * wbase = codes + (uint64_t)(row/16)*(K/16)*nw;
            float acc = 0.f;
            for (int64_t j = 0; j < K; ++j) {
                const int32_t c = (int32_t)(j % 16), r = (int32_t)(row % 16);
                const int32_t p = 8*(4*(r % 8) + (c % 8)/2) + 4*(r/8) + 2*(c/8) + c%2;
                const int32_t start = ((p + 1) * bits - 16 + total) % total;
                const int32_t word = start >> 5;
                const int32_t ts = 48 - (start & 31);
                const uint32_t * tile = wbase + (uint64_t)(j/16)*nw;
                const uint64_t pair = ((uint64_t)tile[word] << 32) |
                                      tile[word + 1 < nw ? word + 1 : 0];
                const uint32_t state = (uint32_t)(pair >> ts) & 0xFFFFu;
                float term = trellis_value_sycl(state) * (float)scales[j/16] * x[(uint64_t)col*K + j];
                if (pre != nullptr) term *= pre[j];
                acc += term;
            }
            float out_v = acc;
            if (post != nullptr) out_v *= post[(size_t)row];
            y[(uint64_t)col * N + row] = out_v;
        });
    //SelfReview H2: in-order queue - no host wait (removed).
}

// Stage 3: device-side RHT, exact port of trl_fwht (ggml-trellis.cpp:58-71)
// + ggml_trellis_rht (:171-177). Normalize constant = (float)pow(block,-0.5)
// computed in double, matching the CPU bit-for-bit in constant form.
//
// NeonRank2 (docs/NEON_XMX_REVIEW_2026-11-27.md section 2 rank #2): the old
// kernel launched range<1>(rows), i.e. ONE work-item per row that then walked
// every segment in a serial global-memory butterfly loop. At T=1 that is a
// single work-item doing the entire transform on the whole GPU. The fast path
// below parallelises across (row, segment) and holds a whole segment in
// registers, so the butterflies never touch global memory.
//
// Two paths, because a register array cannot be sized at run time:
//   * block in {16,32,64,128,256} -> sub-group XOR shuffles plus register
//     butterflies, one sub-group per segment. The block is a template
//     parameter so `reg[block/SG]` is a compile-time bound.
//   * any other block (e.g. 2, 512, 2048, 8192 - all present in
//     test-backend-ops) -> the original per-row serial kernel, unchanged.
//     Keeping it is not laziness: it is the only correct form for blocks that
//     are not a positive multiple of the sub-group size, and it is what the
//     harness already validated.
static void trellis_rht_row_sycl(sycl::queue & q, float * v, int64_t rows,
                                 int64_t block, int64_t n_total) {
    const float c = (float) sycl::pow((double) block, -0.5);
    const int64_t nseg = n_total / block;
    q.parallel_for(sycl::range<1>((size_t) rows),
        [=](sycl::item<1> it) {
            float * u = v + it.get_id(0) * n_total;
            for (int64_t s = 0; s < nseg; ++s) {
                float * b = u + s * block;
                for (int64_t h = 1; h < block; h *= 2) {
                    for (int64_t i = 0; i < block; i += 2 * h) {
                        for (int64_t j = i; j < i + h; ++j) {
                            const float a = b[j], d = b[j + h];
                            b[j] = a + d;
                            b[j + h] = a - d;
                        }
                    }
                }
                for (int64_t i = 0; i < block; ++i) b[i] *= c;
            }
        });
}

// Wide blocks (>= 512): one work-group of 256 per segment, the segment staged
// in shared local memory and the butterflies done with work-group barriers.
// This is the fwht_kernel_wide shape the review points at (section 2 rank #2,
// "for block >= 512 ... 1 WG256 + SLM per segment"), which is what upstream
// ggml/src/ggml-sycl/fwht.cpp does. No register array is involved, so `block`
// stays a run-time value and any power-of-two block up to the SLM ceiling works.
static void trellis_rht_wide_sycl(sycl::queue & q, float * v, int64_t rows,
                                  int64_t block, int64_t n_total) {
    constexpr int NT = 256;
    const float c = (float) sycl::pow((double) block, -0.5);
    const int64_t nseg = n_total / block;
    const size_t total_wgs = (size_t)(rows * nseg);
    q.submit([&](sycl::handler & cgh) {
        sycl::local_accessor<float, 1> smem(sycl::range<1>((size_t) block), cgh);
        cgh.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(total_wgs, NT), sycl::range<2>(1, NT)),
            [=](sycl::nd_item<2> item) {
                const int64_t gseg = (int64_t) item.get_group(0);
                const int     tid  = (int) item.get_local_id(1);
                const int64_t row  = gseg / nseg;
                const int64_t seg  = gseg % nseg;
                float * b = v + row * n_total + seg * block;

                for (int64_t i = tid; i < block; i += NT) smem[i] = b[i];
                item.barrier(sycl::access::fence_space::local_space);

                const int64_t half_total = block >> 1;
                for (int64_t h = 1; h < block; h <<= 1) {
                    for (int64_t idx = tid; idx < half_total; idx += NT) {
                        const int64_t grp = idx / h;
                        const int64_t ofs = idx % h;
                        const int64_t p0  = grp * (2 * h) + ofs;
                        const float x0 = smem[p0], x1 = smem[p0 + h];
                        smem[p0]     = x0 + x1;
                        smem[p0 + h] = x0 - x1;
                    }
                    // Every work-item reaches this barrier: the loop bounds above
                    // are uniform across the work-group, so no divergence.
                    item.barrier(sycl::access::fence_space::local_space);
                }
                for (int64_t i = tid; i < block; i += NT) b[i] = smem[i] * c;
            });
    });
}

static void trellis_rht_sycl(sycl::queue & q, float * v, int64_t rows,
                             int64_t block, int64_t n_total) {
    constexpr int SG = 16;                  // Battlemage native sub-group (dossier section 6)
    if (block <= 0 || n_total <= 0 || rows <= 0 || (block & (block - 1)) != 0 || n_total % block != 0) {
        return;
    }
    // Wide path for blocks too large to hold in per-lane registers, bounded by
    // the device's actual SLM ceiling (block * 4 bytes must fit).
    if (block >= 512) {
        size_t slm_cap = 0;
        try {
            slm_cap = q.get_device().get_info<sycl::info::device::local_mem_size>();
        } catch (...) {
            slm_cap = 0;
        }
        if (slm_cap != 0 && (size_t) block * sizeof(float) + 1024 <= slm_cap) {
            trellis_rht_wide_sycl(q, v, rows, block, n_total);
            return;
        }
        trellis_rht_row_sycl(q, v, rows, block, n_total);
        return;
    }
    if (block < SG || block > 256 || (block % SG) != 0) {
        trellis_rht_row_sycl(q, v, rows, block, n_total);
        return;
    }
    const float c = (float) sycl::pow((double) block, -0.5);
    const int64_t nseg = n_total / block;
    constexpr int SEGS_PER_WG = 8;          // 128 work-items per work-group
    const int64_t total_segs = rows * nseg;
    const int64_t n_wgs = (total_segs + SEGS_PER_WG - 1) / SEGS_PER_WG;

    auto launch = [&](auto block_tag) {
        constexpr int B  = decltype(block_tag)::value;
        constexpr int EL = B / SG;          // compile-time: no VLA
        q.parallel_for(sycl::nd_range<2>(sycl::range<2>((size_t)(n_wgs * SEGS_PER_WG), SG),
                                         sycl::range<2>(SEGS_PER_WG, SG)),
            [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(SG)]] {
                const int64_t gseg = (int64_t) item.get_global_id(0);
                if (gseg >= total_segs) return;   // safe: no work-group barrier below
                const int64_t row = gseg / nseg;
                const int64_t seg = gseg % nseg;
                float * b = v + row * n_total + seg * B;

                const auto sg = item.get_sub_group();
                const int lane = (int) sg.get_local_linear_id();
                float reg[EL];
                #pragma unroll
                for (int i = 0; i < EL; ++i) reg[i] = b[i * SG + lane];
                // Stages 1..log2(SG): butterfly across lanes via XOR shuffle.
                #pragma unroll
                for (int h = 1; h < SG; h <<= 1) {
                    #pragma unroll
                    for (int i = 0; i < EL; ++i) {
                        const float x0 = reg[i];
                        const float x1 = sycl::permute_group_by_xor(sg, x0, h);
                        reg[i] = ((lane & h) == 0) ? (x0 + x1) : (x1 - x0);
                    }
                }
                // Stages log2(SG)..log2(B): butterfly across per-lane registers.
                #pragma unroll
                for (int h = SG; h < B; h <<= 1) {
                    const int step = h / SG;
                    #pragma unroll
                    for (int i = 0; i < EL; i += 2 * step) {
                        #pragma unroll
                        for (int k = 0; k < step; ++k) {
                            const float x0 = reg[i + k], x1 = reg[i + k + step];
                            reg[i + k]        = x0 + x1;
                            reg[i + k + step] = x0 - x1;
                        }
                    }
                }
                #pragma unroll
                for (int i = 0; i < EL; ++i) b[i * SG + lane] = reg[i] * c;
            });
    };
    switch (block) {
        case 16:  launch(std::integral_constant<int, 16>{});  break;
        case 32:  launch(std::integral_constant<int, 32>{});  break;
        case 64:  launch(std::integral_constant<int, 64>{});  break;
        case 128: launch(std::integral_constant<int, 128>{}); break;
        case 256: launch(std::integral_constant<int, 256>{}); break;
        default:  trellis_rht_row_sycl(q, v, rows, block, n_total); break;
    }
    //SelfReview H2: in-order queue - no host wait (removed).
}

// Stage 3b: fold post[n] into an N x T y buffer on device.
// NeonRank4: 2D launch, column on the fast axis, no `idx % N` per element.
static void trellis_fold_post_sycl(sycl::queue & q, float * y,
                                   const float * post, int64_t N, int64_t T) {
    if (N <= 0 || T <= 0) return;
    const int64_t nblk = (N + TRELLIS_GATHER_WG - 1) / TRELLIS_GATHER_WG;
    q.parallel_for(
        sycl::nd_range<2>(sycl::range<2>((size_t) T, (size_t)(nblk * TRELLIS_GATHER_WG)),
                          sycl::range<2>(1, TRELLIS_GATHER_WG)),
        [=](sycl::nd_item<2> it) {
            const int64_t t = (int64_t) it.get_global_id(0);
            const int64_t n = (int64_t) it.get_global_id(1);
            if (n < N) {
                y[t * N + n] *= post[n];
            }
        });
    //SelfReview H2: in-order queue - no host wait (removed).
}

// Stage 3d: device-side whole-slice Hadamard (kind=2) — ports
// ggml_trellis_hadfull_slice (ggml-trellis.cpp:179-219), trl_cross (:226 area),
// trl_stored and trl_make_parts. One work-item per (row, shard).

static inline int trl_chi_sycl(int d, int q) {
    //Fix: CPU ggml-trellis.cpp:20 reduces d modulo q BEFORE testing residues.
    //Without it the lower triangle of H_m (b<a -> d<0) is always -1:
    //1072/4624 entries of H_68 wrong, the root cause of the ERR 0.8-4.3
    //on kind=2 transforms.
    d = ((d % q) + q) % q;
    if (d == 0) return 0;
    for (int i = 1; i < q; ++i) if ((i * i) % q == d) return 1;
    return -1;
}
// h[a][b] entry of the Paley Hadamard of order m (m-1 = q prime 1 mod 4).
static inline int trl_hm_sycl(int m, int a, int b) {
    const int q = m - 1;
    const int s = a == 0 ? (b > 0 ? 1 : 0) : (b == 0 ? -1 : trl_chi_sycl(b - a, q));
    return s + (a == b ? 1 : 0);
}
static inline int64_t trl_pow2_sycl(int64_t v) { return v > 0 && (v & (v - 1)) == 0; }
static inline float trl_inv_sqrt_sycl(int64_t n2) {
    return (float) sycl::pow((double) n2, -0.5);
}

static inline int trl_hadfull_m_sycl(int64_t len) {
    const int64_t cands[4] = { 1, 12, 20, 68 };
    for (int i = 0; i < 4; ++i) {
        const int64_t b = cands[i];
        if (len >= b && len % b == 0 && trl_pow2_sycl(len / b)) return (int) b;
    }
    return 0;
}

// parts layout (trl_make_parts) for the no-parts and with-parts cases.
static bool trl_make_parts_sycl(const int32_t * parts, int nparts, int shards,
                                int64_t n, int64_t out_start[GGML_TRELLIS_MAX_PARTS],
                                int64_t out_shard[GGML_TRELLIS_MAX_PARTS],
                                int64_t out_cum[GGML_TRELLIS_MAX_PARTS + 1], int & out_n) {
    //StructuralFix (sycl-neon audit CRITICAL): align with CPU trl_make_parts.
    if (shards < 1) return false;
    if (parts == nullptr || nparts == 0) {
        out_n = 1;
        out_start[0] = 0;
        out_shard[0] = n / shards;
        if (out_shard[0] == 0) return false;
        out_cum[0] = 0;
        out_cum[1] = out_shard[0];
        return out_shard[0] * shards == n;
    }
    if (nparts < 1 || nparts > GGML_TRELLIS_MAX_PARTS) return false;
    out_n = nparts;
    int64_t tot = 0;
    for (int i = 0; i < nparts; ++i) { out_start[i] = tot; tot += parts[i]; }
    if (tot != n) return false;
    int64_t cum = 0;
    for (int i = 0; i < nparts; ++i) {
        if (parts[i] <= 0 || parts[i] % shards) return false;  //StructuralFix (CPU trl_make_parts:93)
        out_shard[i] = parts[i] / shards;
        out_cum[i] = cum; cum += out_shard[i];
    }
    out_cum[out_n] = cum;
    return true;
}

// in-place Sylvester butterflies (trl_fwht) on a private local buffer.
static inline void trl_fwht_local(float * u, int64_t block, float c) {
    for (int64_t h = 1; h < block; h *= 2)
        for (int64_t i = 0; i < block; i += 2 * h)
            for (int64_t j = i; j < i + h; ++j) {
                const float a = u[j], b = u[j + h];
                u[j] = a + b; u[j + h] = a - b;
            }
    for (int64_t i = 0; i < block; ++i) u[i] *= c;
}

//StructuralFix (sycl-neon audit CRITICAL): compute the parts layout on the HOST.
//dst->op_params+7 lives in host memory; dereferencing that raw pointer inside a
//device lambda page-faults on discrete Battlemage. A by-value POD is safe.
struct trl_parts_dev {
    int n;
    int64_t start[GGML_TRELLIS_MAX_PARTS], shard[GGML_TRELLIS_MAX_PARTS],
            cum[GGML_TRELLIS_MAX_PARTS + 1];
};
static bool trl_parts_host(trl_parts_dev & p, const int32_t * parts, int nparts,
                           int shards, int64_t n) {
    int nn = 0;
    if (!trl_make_parts_sycl(parts, nparts, shards, n, p.start, p.shard, p.cum, nn)) return false;
    p.n = nn;
    return true;
}

// v: rows x n_total floats. tmp must hold 2*n_total floats.
// NeonRank1 fallback: one work-item per row, all shards of that row, serial
// FWHT + m x m cross product through the global `tmp` scratch. Used only when
// the slice does not fit in the device's shared local memory (see the fast
// path below); correctness-identical to the CPU reference.
static void trellis_hadfull_row_scratch_sycl(sycl::queue & q, float * v, int64_t rows,
                                     const trl_parts_dev & parts_dev, int shards,
                                     bool inverse, const float * pre, const float * post,
                                     int64_t n_total, float * tmp) {
    if (parts_dev.n == 0) return;
    //PerfFix + fix (sycl-neon audit HIGH): len/m/run are loop-invariant; compute
    //them and the two pow() constants ON THE HOST. trl_inv_sqrt_sycl uses
    //sycl::pow(double), which injects an aspect::fp64 requirement into the
    //kernel - unsupported on Battlemage Xe2 without software emulation.
    const int64_t len = n_total / shards;
    const int m = trl_hadfull_m_sycl(len);
    const int64_t run = m ? len / m : 0;
    const float c_run = m ? trl_inv_sqrt_sycl(run) : 0.f;
    const float c_m   = m ? trl_inv_sqrt_sycl(m) : 0.f;
    q.parallel_for(sycl::range<1>((size_t) rows),
        [=](sycl::item<1> it) {
            if (m == 0) return;
            const int64_t row = (int64_t) it.get_id(0);
            float * base = v + row * n_total;
            float * mytmp = tmp + row * 2 * n_total;
            const int64_t * start = parts_dev.start;
            const int64_t * shard = parts_dev.shard;
            const int64_t * cum   = parts_dev.cum;
            const int pn = parts_dev.n;
            float * a = mytmp; float * b = mytmp + len;
            for (int r = 0; r < shards; ++r) {
                for (int64_t l = 0; l < len; ++l) {
                    // trl_stored: find the part containing l
                    int i = 0;
                    while (i + 1 < pn && l >= cum[i + 1]) ++i;
                    const int64_t si = start[i] + (int64_t) r * shard[i] + (l - cum[i]);
                    a[l] = pre != nullptr ? base[si] * pre[si] : base[si];
                }
                float * res = a;
                if (m == 1) {
                    trl_fwht_local(a, len, c_run);
                } else if (!inverse) {
                    for (int i = 0; i < m; ++i) trl_fwht_local(a + i * run, run, c_run);
                    // trl_cross: out[a*run+j] = c * sum_b h[a][b] * in[b*run+j]
                    for (int aa = 0; aa < m; ++aa) {
                        for (int64_t j = 0; j < run; ++j) b[aa * run + j] = 0.f;
                        for (int bb = 0; bb < m; ++bb) {
                            const float s = (float) trl_hm_sycl(m, aa, bb);
                            const float * vv = a + bb * run;
                            for (int64_t j = 0; j < run; ++j) b[aa * run + j] += s * vv[j];
                        }
                        for (int64_t j = 0; j < run; ++j) b[aa * run + j] *= c_m;
                    }
                    res = b;
                } else {
                    for (int aa = 0; aa < m; ++aa) {
                        for (int64_t j = 0; j < run; ++j) b[aa * run + j] = 0.f;
                        for (int bb = 0; bb < m; ++bb) {
                            const float s = (float) trl_hm_sycl(m, bb, aa);
                            const float * vv = a + bb * run;
                            for (int64_t j = 0; j < run; ++j) b[aa * run + j] += s * vv[j];
                        }
                        for (int64_t j = 0; j < run; ++j) b[aa * run + j] *= c_m;
                    }
                    for (int i = 0; i < m; ++i) trl_fwht_local(b + i * run, run, c_run);
                    res = b;
                }
                for (int64_t l = 0; l < len; ++l) {
                    int i = 0;
                    while (i + 1 < pn && l >= cum[i + 1]) ++i;
                    const int64_t si = start[i] + (int64_t) r * shard[i] + (l - cum[i]);
                    base[si] = post != nullptr ? res[l] * post[si] : res[l];
                }
            }
        });
    //SelfReview H2: in-order queue - no host wait (removed).
}

// NeonRank1 (docs/NEON_XMX_REVIEW_2026-11-27.md section 2 rank #1): the old
// kernel launched range<1>(rows) and each work-item walked every shard with a
// serial FWHT plus an m x m cross product, computing trl_hm per matrix entry
// with an O(m) modulo loop (~310k modulos on ONE lane for m=68). At T=1 that is
// one work-item on the entire GPU for the whole transform.
//
// This path: one work-group (NT=256, SG16) per (row, shard), the shard staged
// in shared local memory, a parallel FWHT, a parallel cross product, and the
// Paley matrix replaced by a host-precomputed quadratic-residue bitmask (no
// modulo loop at all). The whole shard stays in SLM, so the global `tmp`
// scratch is untouched.
//
// Threshold: the ping-pong buffers need 2*len floats when m > 1 (len when
// m == 1). Whether that fits is asked of the DEVICE at runtime rather than
// hard-coded, because the per-work-group SLM ceiling is a device property and
// an over-large local_accessor is a hard CL_OUT_OF_RESOURCES at dispatch, not a
// fallback. Slices that do not fit keep the scratch path above.
static void trellis_hadfull_row_sycl(sycl::queue & q, float * v, int64_t rows,
                                     const trl_parts_dev & parts_dev, int shards,
                                     bool inverse, const float * pre, const float * post,
                                     int64_t n_total, float * tmp) {
    if (parts_dev.n == 0 || shards < 1) return;
    const int64_t len = n_total / shards;
    const int m = trl_hadfull_m_sycl(len);
    if (m == 0) {
        trellis_hadfull_row_scratch_sycl(q, v, rows, parts_dev, shards, inverse, pre, post, n_total, tmp);
        return;
    }
    const int64_t run = len / m;
    const float c_run = trl_inv_sqrt_sycl(run);
    const float c_m   = trl_inv_sqrt_sycl(m);

    // Device SLM ceiling, not a guess. Read it from THIS queue's device on every
    // call: a static cache would pin whichever device ran first, and on a
    // multi-GPU box that is the wrong answer for the second device. Reserve
    // headroom - a request at exactly the reported limit leaves the driver no
    // room for its own bookkeeping.
    size_t slm_cap = 0;
    try {
        slm_cap = q.get_device().get_info<sycl::info::device::local_mem_size>();
    } catch (...) {
        slm_cap = 0;   // unknown -> use the scratch path, never an over-large accessor
    }
    const size_t need_bytes = (size_t)((m > 1 ? 2 * len : len)) * sizeof(float);
    if (slm_cap == 0 || need_bytes + 1024 > slm_cap) {
        trellis_hadfull_row_scratch_sycl(q, v, rows, parts_dev, shards, inverse, pre, post, n_total, tmp);
        return;
    }

    // Host-precomputed quadratic residues of q = m - 1 (m <= 68 -> q <= 67, so
    // two 64-bit words cover it). trl_chi(d,q) is +1 iff d is a non-zero
    // quadratic residue mod q, and hm() below reproduces trl_hm_sycl exactly.
    uint64_t qr_lo = 0, qr_hi = 0;
    const int q_ord = m - 1;
    if (q_ord > 1) {
        for (int i = 1; i < q_ord; ++i) {
            const int r = (i * i) % q_ord;
            if (r < 64) qr_lo |= (uint64_t(1) << r);
            else        qr_hi |= (uint64_t(1) << (r - 64));
        }
    }

    constexpr int NT = 256;
    const size_t total_wgs = (size_t)(rows * shards);
    q.submit([&](sycl::handler & cgh) {
        sycl::local_accessor<float, 1> smem(sycl::range<1>((size_t)(m > 1 ? 2 * len : len)), cgh);
        cgh.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(total_wgs, NT), sycl::range<2>(1, NT)),
            [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(16)]] {
                const int64_t wg  = (int64_t) item.get_group(0);
                const int64_t row = wg / shards;
                const int     r   = (int)(wg % shards);
                const int     tid = (int) item.get_local_id(1);

                float * base = v + row * n_total;
                // Ping-pong: `a` is [0, len), `b` is [len, 2*len). When m == 1
                // there is no cross product, so a single buffer suffices and
                // b_off is never used.
                const int64_t b_off = (m > 1) ? len : 0;

                // trl_stored(l): the global index of element l of this shard.
                auto stored_idx = [&](int64_t l) -> int64_t {
                    int i = 0;
                    while (i + 1 < parts_dev.n && l >= parts_dev.cum[i + 1]) ++i;
                    return parts_dev.start[i] + (int64_t) r * parts_dev.shard[i] + (l - parts_dev.cum[i]);
                };
                // h[a][b] of the Paley Hadamard, bitmask form (== trl_hm_sycl).
                auto hm = [&](int aa, int bb) -> float {
                    if (aa == 0) return 1.0f;
                    if (bb == 0) return -1.0f;
                    if (aa == bb) return 1.0f;
                    int d = bb - aa;
                    if (d < 0) d += q_ord;
                    const bool is_qr = (d < 64) ? (((qr_lo >> d) & 1u) != 0)
                                                : (((qr_hi >> (d - 64)) & 1u) != 0);
                    return is_qr ? 1.0f : -1.0f;
                };
                // Parallel FWHT of each of the m segments of `run`, in SLM.
                auto slm_fwht_all = [&](int64_t off) {
                    const int64_t half_total = (int64_t) m * (run >> 1);
                    for (int64_t h = 1; h < run; h <<= 1) {
                        for (int64_t idx = tid; idx < half_total; idx += NT) {
                            const int64_t seg = idx / (run >> 1);
                            const int64_t loc = idx % (run >> 1);
                            const int64_t grp = loc / h;
                            const int64_t ofs = loc % h;
                            const int64_t p0  = off + seg * run + grp * (2 * h) + ofs;
                            const float x0 = smem[p0], x1 = smem[p0 + h];
                            smem[p0]     = x0 + x1;
                            smem[p0 + h] = x0 - x1;
                        }
                        item.barrier(sycl::access::fence_space::local_space);
                    }
                    for (int64_t l = tid; l < len; l += NT) smem[off + l] *= c_run;
                    item.barrier(sycl::access::fence_space::local_space);
                };

                // 1. Load the shard into SLM (folding `pre` on the way in).
                for (int64_t l = tid; l < len; l += NT) {
                    const int64_t si = stored_idx(l);
                    smem[l] = (pre != nullptr) ? (base[si] * pre[si]) : base[si];
                }
                item.barrier(sycl::access::fence_space::local_space);

                if (m == 1) {
                    slm_fwht_all(0);
                } else if (!inverse) {
                    slm_fwht_all(0);
                    for (int64_t idx = tid; idx < len; idx += NT) {
                        const int     aa = (int)(idx / run);
                        const int64_t j  = idx - (int64_t) aa * run;
                        float sum = 0.0f;
                        for (int bb = 0; bb < m; ++bb) sum += hm(aa, bb) * smem[bb * run + j];
                        smem[b_off + idx] = sum * c_m;
                    }
                    item.barrier(sycl::access::fence_space::local_space);
                } else {
                    for (int64_t idx = tid; idx < len; idx += NT) {
                        const int     aa = (int)(idx / run);
                        const int64_t j  = idx - (int64_t) aa * run;
                        float sum = 0.0f;
                        for (int bb = 0; bb < m; ++bb) sum += hm(bb, aa) * smem[bb * run + j];
                        smem[b_off + idx] = sum * c_m;
                    }
                    item.barrier(sycl::access::fence_space::local_space);
                    slm_fwht_all(b_off);
                }

                // 2. Store back (folding `post` on the way out).
                const int64_t res_off = (m == 1) ? 0 : b_off;
                for (int64_t l = tid; l < len; l += NT) {
                    const int64_t si = stored_idx(l);
                    base[si] = (post != nullptr) ? (smem[res_off + l] * post[si]) : smem[res_off + l];
                }
            });
    });
}

// NeonRank3 (docs/NEON_XMX_REVIEW_2026-11-27.md section 2 rank #3): the graph
// guard in ggml-sycl.cpp used to disable SYCL command graphs for EVERY graph
// containing a trellis node. That was correct when the device pipeline still had
// per-stage host waits, but those were removed in c81191ca4 and this path is now
// purely in-order submission with no host synchronisation, so a trellis graph is
// capturable. Only the CPU-fallback shape (which does host memcpy().wait() per
// row and runs the CPU reference) is genuinely uncapturable.
//
// THE ONE PREDICATE: this function is the single definition of "the device path
// handles this node". The dispatcher below and the graph guard both call it, so
// they cannot disagree - a second hand-written copy of these conditions is
// exactly how the graph guard and the dispatch drift apart.
bool ggml_sycl_trellis_is_device_path(const ggml_tensor * dst) {
    if (dst == nullptr || dst->op != GGML_OP_TRELLIS) return false;
    const ggml_tensor * w = dst->src[0];
    const ggml_tensor * x = dst->src[1];
    if (w == nullptr || x == nullptr) return false;
    if (w->type == GGML_TYPE_F32 || !ggml_is_trellis_type(w->type)) return false;
    if (dst->type != GGML_TYPE_F32) return false;
    // s16 must be F16: the product reads it as sycl::half (asserted at the
    // host boundary in the dispatcher).
    if (dst->src[2] == nullptr || dst->src[2]->type != GGML_TYPE_F16) return false;

    const int32_t * d = (const int32_t *) dst->op_params;
    const int nparts = d[6];
    const bool cols_rht = d[3] == 1 && d[4] > 0 && (d[4] & (d[4] - 1)) == 0 && w->ne[0] % d[4] == 0;
    const bool rows_rht = d[0] == 1 && d[1] > 0 && (d[1] & (d[1] - 1)) == 0 && w->ne[1] % d[1] == 0;
    const bool rows_simple = d[0] == 0 && d[1] == 0 && d[2] == 1;
    const auto hadfull_ok = [](int64_t n, int shards) {
        if (shards < 1) return false;
        const int64_t len = n / shards;
        const int64_t cands[4] = { 1, 12, 20, 68 };
        for (int i = 0; i < 4; ++i) {
            const int64_t b = cands[i];
            if (len >= b && len % b == 0 && len / b > 0 && ((len / b) & ((len / b) - 1)) == 0) return true;
        }
        return false;
    };
    const bool cols_full = d[3] == 2 && hadfull_ok(w->ne[0], d[5]);
    const bool rows_full = d[0] == 2 && hadfull_ok(w->ne[1], d[2]);
    // NeonRank7: a padded batch view is accepted when its row stride is a whole
    // number of floats and the higher strides are consistent - the staging
    // kernel reads it directly. Anything else still takes the CPU fallback.
    const bool x_stride_ok = (x->nb[1] % sizeof(float)) == 0 &&
                             x->nb[2] == x->nb[1] * (size_t) x->ne[1] &&
                             x->nb[3] == x->nb[2] * (size_t) x->ne[2];
    return (rows_simple || rows_rht || rows_full) && (cols_rht || cols_full) &&
           (cols_full || d[5] == 1) && (rows_full || nparts == 1) &&
           (rows_full || d[7] == w->ne[1]) &&
           x_stride_ok;
}

void ggml_sycl_trellis(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * w    = dst->src[0];
    const ggml_tensor * x    = dst->src[1];
    const ggml_tensor * pin  = dst->src[5];

    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(w->type == GGML_TYPE_F32 || ggml_is_trellis_type(w->type));

    sycl::queue * q = ctx.stream();
    //SelfReview H2: the dpct default queue is in-order (helper.hpp:731/795).
    //The device pipeline relies on submission order instead of per-stage waits.
    GGML_ASSERT(q->is_in_order());

    const int K = (int) w->ne[0];
    const int64_t T = x->ne[1] * x->ne[2] * x->ne[3];

    // Stage 2: descriptors the device path handles (rows 0/1-block/2-whole-slice,
    // cols 1-block/2-whole-slice, one whole part, contiguous-or-padded x) run the
    // REAL product on device. Everything else keeps the CPU-reference fallback.
    // The decision is ggml_sycl_trellis_is_device_path(), shared with the graph
    // guard so the two can never disagree (NeonRank3).
    const int32_t * d = (const int32_t *) dst->op_params;
    const int nparts = d[6];
    const bool cols_rht    = d[3] == 1 && d[4] > 0 && (d[4] & (d[4] - 1)) == 0 && K % d[4] == 0;
    const bool rows_rht    = d[0] == 1 && d[1] > 0 && (d[1] & (d[1] - 1)) == 0 && w->ne[1] % d[1] == 0;
    const bool pout_gather = dst->src[6] != nullptr && dst->src[6]->type == GGML_TYPE_I32;
    const bool pin_gather  = dst->src[5] != nullptr && dst->src[5]->type == GGML_TYPE_I32;
    // kind=2 (whole-slice Hadamard): valid when len=n/shards has a hadfull m.
    const auto hadfull_ok = [](int64_t n, int shards) {
        if (shards < 1) return false;
        const int64_t len = n / shards;
        const int64_t cands[4] = { 1, 12, 20, 68 };
        for (int i = 0; i < 4; ++i) {
            const int64_t b = cands[i];
            if (len >= b && len % b == 0 && len / b > 0 && ((len / b) & ((len / b) - 1)) == 0) return true;
        }
        return false;
    };
    const bool cols_full = d[3] == 2 && hadfull_ok(K, d[5]);
    const bool rows_full = d[0] == 2 && hadfull_ok(w->ne[1], d[2]);
    // kind=2 (whole-slice Hadamard) is ENABLED on device. The two root causes of
    // the earlier ERR 0.8-4.3 failures were found and fixed in b1a1879be:
    // trl_chi_sycl's missing modulo-q normalization (1072/4624 H_68 entries
    // wrong) and double application of post around T_rows^T. With both fixed,
    // the full 381/381 harness (including kind=2 rows/cols) passes on device.
    // Note: NariQ 3.0bpw throughput is still low; the scalar product kernel
    // (no XMX) is the suspected bottleneck, tracked separately.
    const bool simple = ggml_sycl_trellis_is_device_path(dst);
    if (simple) {
        const int64_t x_stride = (int64_t)(x->nb[1] / sizeof(float));
        const int bits = (int) w->type - (int) GGML_TYPE_TRL1 + 1;
        const int64_t N = w->ne[1];
        const int64_t block = d[4];
        const int64_t rblock = d[1];
        const bool need_out_rht = rows_rht && rblock > 1;
        // rows_kind=1: the product writes y WITHOUT post; post folds after the
        // device RHT, matching the CPU order (product -> RHT -> *post).
        //Fix: rows_kind=2 (whole-slice output) folds post INSIDE the hadfull
        //slice (as the CPU does), so the product must NOT apply it; otherwise
        //post is multiplied twice (diag(post)*T_rows^T*diag(post)).
        const float * post_arg = (need_out_rht || rows_full)
                                 ? nullptr : (const float *) dst->src[4]->data;
        // Stage 3c: with an input gather the product reads a staged gathered copy;
        // with an output gather the product writes a staging buffer that is then
        // gathered into dst. dst stays the destination either way.
        //SelfReview H1: pool allocation is RAII and checked; no raw malloc_device leak.
        ggml_sycl_pool_alloc<float> x_arg_buf(ctx.pool());
        float * x_arg = x_arg_buf.alloc((size_t) K * T);
        GGML_ASSERT(x_arg != nullptr);
        if (pin_gather) {
            trellis_in_gather_sycl(*q, (const float *) x->data, x_stride,
                                   (const int32_t *) dst->src[5]->data, x_arg, K, T);
        } else if (x_stride == K) {
            //SelfReview H2: in-order queue - memcpy ordered without host wait.
            q->memcpy(x_arg, x->data, (size_t) K * T * sizeof(float));
        } else {
            //NeonRank7: padded batch view - copy row by row on the device.
            trellis_stage_x_sycl(*q, (const float *) x->data, x_arg, K, T, x_stride);
        }
        float * y_arg = (float *) dst->data;
        ggml_sycl_pool_alloc<float> gathered_out_buf(ctx.pool());
        float * gathered_out = nullptr;
        if (pout_gather) {
            gathered_out_buf.alloc((size_t) N * T);
            gathered_out = gathered_out_buf.get();
            GGML_ASSERT(gathered_out != nullptr);
            y_arg = gathered_out;
        }
        const bool need_stage = pin_gather || pout_gather;
        // scratch for the hadfull slices: 2*n floats per row (CPU: tmp, tmp+len).
        //StructuralFix (sycl-neon audit HIGH): allocate scratch ONLY when a
        //hadfull side is active (old unconditional 2*T*max(K,N) reserved 4+ GB
        //for a large lm_head with no kind=2 side).
        //GateFix (haiku-55 BLOCK): the scratch kernel strides rows by
        //row*2*n_total (n_total = K for cols_full, N for rows_full, NOT divided
        //by shards), so the buffer MUST be sized by that same stride.
        //NeonRank6 (docs/NEON_XMX_REVIEW_2026-11-27.md section 2 rank #6): the
        //SLM fast path never touches `tmp`, so only allocate it when at least
        //one active hadfull side will actually take the scratch fallback. That
        //turns the 2*T*max(K,N) reservation into 0 for every shape that fits in
        //SLM, which is all of the benchmarked ones.
        const int64_t ntotal_k = cols_full ? (int64_t) K : 0;
        const int64_t ntotal_n = rows_full ? (int64_t) w->ne[1] : 0;
        const int64_t max_total = ntotal_k > ntotal_n ? ntotal_k : ntotal_n;
        size_t slm_cap = 0;
        try {
            slm_cap = q->get_device().get_info<sycl::info::device::local_mem_size>();
        } catch (...) {
            slm_cap = 0;
        }
        const auto needs_scratch = [&](int64_t n_total, int shards) -> bool {
            if (n_total <= 0 || shards < 1) return false;
            const int64_t len = n_total / shards;
            const int m = trl_hadfull_m_sycl(len);
            if (m == 0) return true;                    // no hadfull shape -> scratch path
            const size_t need = (size_t)((m > 1 ? 2 * len : len)) * sizeof(float);
            return slm_cap == 0 || need + 1024 > slm_cap;
        };
        const bool scratch_needed =
            (cols_full && needs_scratch((int64_t) K, d[5])) ||
            (rows_full && needs_scratch((int64_t) w->ne[1], d[2]));
        ggml_sycl_pool_alloc<float> scratch_buf(ctx.pool());
        float * scratch = (max_total > 0 && scratch_needed)
                          ? scratch_buf.alloc((size_t)(T * 2 * max_total)) : nullptr;
        if (max_total > 0 && scratch_needed) GGML_ASSERT(scratch != nullptr);
        // CPU order (ggml-cpu/trellis.cpp:377-389): v[j]=x*pre -> input side
        // (cols_rht: per-segment RHT; cols_full: per-shard whole-slice Hadamard)
        // -> *s16, then the product, then the output side and post.
        if (cols_full) {
            // CPU order (ggml-cpu/trellis.cpp:377-388): v[j]=x*pre FIRST, then
            // hadfull_slice with pre=nullptr/post=nullptr (the s16 fold happens in
            // the product). post belongs to the OUTPUT side only.
            trellis_fold_pre_sycl(*q, x_arg, (const float *) dst->src[3]->data, K, T);
            trl_parts_dev cparts{};
            GGML_ASSERT(trl_parts_host(cparts, nullptr, 0, d[5], K));
            trellis_hadfull_row_sycl(*q, x_arg, T, cparts, d[5],
                                     false, nullptr, nullptr, K, scratch);
        } else if (cols_rht && block > 1) {
            trellis_fold_pre_sycl(*q, x_arg, (const float *) dst->src[3]->data, K, T);
            trellis_rht_sycl(*q, x_arg, T, block, K);
        } else {
            trellis_fold_pre_sycl(*q, x_arg, (const float *) dst->src[3]->data, K, T);
        }
        //SelfReview LOW: the product kernel reads s16 as sycl::half; assert the
        //contract at the host boundary (CPU reference also assumes F16).
        GGML_ASSERT(dst->src[2]->type == GGML_TYPE_F16);
        // Neon section 1: try the XMX/DPAS product first; it returns false when
        // the device or shape does not qualify, in which case the proven scalar
        // kernel runs. Both paths receive x_arg, which already has `pre` folded
        // by trellis_fold_pre_sycl above; the XMX path additionally folds s16 and
        // normalises per token inside trellis_prep_x_fp16_sycl, exactly as the
        // scalar kernel folds s16 per 16-element block.
        const bool used_xmx = trellis_product_xmx_sycl(ctx, *q,
            (const uint32_t *) w->data, (const sycl::half *) dst->src[2]->data,
            x_arg, post_arg, y_arg, bits, K, N, T);
        if (!used_xmx) {
            trellis_product_simple_sycl(*q,
                (const uint32_t *) w->data, (const sycl::half *) dst->src[2]->data,
                x_arg, nullptr, post_arg, y_arg, bits, K, N, T);
        }
        if (rows_full) {
            // CPU (:432-434): the OUTPUT slice folds post inside (post=b). inverse=true.
            trl_parts_dev rparts{};
            GGML_ASSERT(trl_parts_host(rparts, nparts > 0 ? d + 7 : nullptr, nparts, d[2], N));
            trellis_hadfull_row_sycl(*q, y_arg, T, rparts, d[2],
                                     true, nullptr, (const float *) dst->src[4]->data, N, scratch);
        } else if (need_out_rht) {
            trellis_rht_sycl(*q, y_arg, T, rblock, N);
            trellis_fold_post_sycl(*q, y_arg, (const float *) dst->src[4]->data, N, T);
        }
        //SelfReview H1: pool allocs free themselves on scope exit; no manual sycl::free.
        if (pout_gather) {
            trellis_out_gather_sycl(*q, gathered_out,
                                    (const int32_t *) dst->src[6]->data,
                                    (float *) dst->data, N, T);
            // gathered_out_buf frees itself on scope exit.
        }
        GGML_UNUSED(need_stage);
        return;
    }
    GGML_UNUSED(pin);

    //SelfReview C2: stage into SHALLOW tensor copies. Never mutate the real
    //dst->src[i]->data pointers (shared weights / cross-stream race / UAF on
    //exception). std::vector buffers are RAII, so a thrown sycl::exception
    //during memcpy leaves the global tensors untouched.
    //SelfReview C2: the CPU reference reads packed [ne0,ne1,...] floats.
    //Non-contiguous views are PACKED into host buffers via row-wise D2H copy
    //(never assert contiguity - the harness exercises strided x_pad tensors).
    ggml_tensor tmp_dst = *dst;
    ggml_tensor tmp_src[GGML_MAX_SRC] = {};
    std::vector<uint8_t> host_bufs[GGML_MAX_SRC];
    for (int i = 0; i < GGML_MAX_SRC; ++i) {
        ggml_tensor * t = dst->src[i];
        if (t == nullptr) {
            tmp_dst.src[i] = nullptr;
            continue;
        }
        int dup = -1;
        for (int j = 0; j < i; ++j) {
            if (dst->src[j] == t) { dup = j; break; }
        }
        if (dup >= 0) {
            tmp_dst.src[i] = &tmp_src[dup];
            continue;
        }
        tmp_src[i] = *t;
        const size_t sz = ggml_nbytes(t);
        host_bufs[i].resize(sz > 0 ? sz : 1);
        if (sz > 0) {
            //SelfReview C2: pack rows into a contiguous host buffer. A view's
            //nb[1] may exceed the packed row stride; copy row-by-row instead.
            const size_t row_bytes = ggml_row_size(t->type, t->ne[0]);  //GateFix: quantized block-aware
            if (ggml_is_contiguous(t)) {
                q->memcpy(host_bufs[i].data(), t->data, sz).wait();
            } else {
                //GateFix (haiku-55 BLOCK): address each row by its full
                //(i1,i2,i3) stride sum - nb[1] alone is wrong when
                //nb[2] != nb[1]*ne[1] or nb[3] != nb[2]*ne[2].
                int64_t packed = 0;
                for (int64_t i3 = 0; i3 < t->ne[3]; ++i3) {
                    for (int64_t i2 = 0; i2 < t->ne[2]; ++i2) {
                        for (int64_t i1 = 0; i1 < t->ne[1]; ++i1) {
                            const size_t src_off = (size_t)(i1 * t->nb[1] + i2 * t->nb[2] + i3 * t->nb[3]);
                            q->memcpy(host_bufs[i].data() + (size_t) packed * row_bytes,
                                      (const uint8_t *) t->data + src_off, row_bytes).wait();
                            ++packed;
                        }
                    }
                }
            }
        }
        //Rewrite strides to packed so the CPU reference reads the packed buffer.
        tmp_src[i].nb[0] = ggml_type_size(t->type);
        tmp_src[i].nb[1] = ggml_row_size(t->type, t->ne[0]);  //GateFix: quantized block-aware
        for (int dd = 2; dd < GGML_MAX_DIMS; ++dd) tmp_src[i].nb[dd] = tmp_src[i].nb[dd-1] * (size_t) t->ne[dd-1];
        tmp_src[i].data = host_bufs[i].data();
        tmp_dst.src[i]  = &tmp_src[i];
    }
    const size_t dst_sz = ggml_nbytes(dst);
    std::vector<uint8_t> dst_host(dst_sz > 0 ? dst_sz : 1);
    tmp_dst.data = dst_host.data();

    // The CPU trellis reference calls ggml_barrier(), which dereferences
    // params.threadpool. A null threadpool segfaults (proved with gdb).
    ggml_threadpool_params tpp = ggml_threadpool_params_default(1);
    struct ggml_threadpool * tp = ggml_threadpool_new(&tpp);
    GGML_ASSERT(tp != nullptr);

    ggml_compute_params params;
    params.ith        = 0;
    params.nth        = 1;
    params.wsize      = ggml_compute_forward_trellis_work_size(&tmp_dst, 1);
    std::vector<uint8_t> wbuf(params.wsize > 0 ? params.wsize : 1);
    params.wdata      = wbuf.data();
    params.threadpool = tp;
    params.use_ref    = false;
    ggml_compute_forward_trellis(&params, &tmp_dst);
    ggml_threadpool_free(tp);

    if (dst_sz > 0) q->memcpy(dst->data, dst_host.data(), dst_sz).wait();
}
