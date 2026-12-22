#ifndef GGML_SYCL_TRELLIS_XMX_HPP
#define GGML_SYCL_TRELLIS_XMX_HPP

#include "common.hpp"

#if defined(GGML_SYCL_MMVQ_HAS_XMX) && defined(GGML_SYCL_SUPPORT_XMX)

#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <utility>

namespace ggml_sycl_trellis_xmx {

namespace esimd = sycl::ext::intel::esimd;
namespace xmx   = sycl::ext::intel::esimd::xmx;

constexpr int SG     = 16;
constexpr int K_TILE = 16;
constexpr int N_TILE = 16;

inline bool supported(int bits, int64_t K, int64_t N, int64_t T) {
    if (bits < 1 || bits > 8) return false;
    if (K % K_TILE != 0 || N % N_TILE != 0) return false;
    if (T < 1) return false;
    return true;
}

// Load N_WORDS uint32_t using <= 128-byte (32-word) LSC block_load bursts.
// N_WORDS is always a multiple of 8 (NW = 8*BITS, or 2*NW = 16*BITS).
template <int N_WORDS>
static ESIMD_INLINE esimd::simd<uint32_t, N_WORDS> trellis_load_words(const uint32_t * ptr) {
    esimd::simd<uint32_t, N_WORDS> dst;
    constexpr int N32 = N_WORDS / 32;
    // if constexpr, NOT a plain for: with N_WORDS < 32 the loop body would still be
    // instantiated and select<32,1> on a shorter simd is a hard static_assert.
    if constexpr (N32 > 0) {
        #pragma unroll
        for (int i = 0; i < N32; ++i) {
            dst.template select<32, 1>(i * 32) = esimd::block_load<uint32_t, 32>(ptr + i * 32);
        }
    }
    constexpr int REM = N_WORDS - N32 * 32;
    constexpr int OFF = N32 * 32;
    if constexpr (REM == 24) {
        dst.template select<16, 1>(OFF)      = esimd::block_load<uint32_t, 16>(ptr + OFF);
        dst.template select<8,  1>(OFF + 16) = esimd::block_load<uint32_t, 8>(ptr + OFF + 16);
    } else if constexpr (REM == 16) {
        dst.template select<16, 1>(OFF)      = esimd::block_load<uint32_t, 16>(ptr + OFF);
    } else if constexpr (REM == 8) {
        dst.template select<8,  1>(OFF)      = esimd::block_load<uint32_t, 8>(ptr + OFF);
    }
    return dst;
}

// Wrap-padded view of one tile (NW + 2 words) so every strided 8-lane slice
// (including wrap-around at word 0 / NW-1) is a direct compile-time select.
template <int BITS>
static ESIMD_INLINE esimd::simd<uint32_t, 8 * BITS + 2> trellis_make_pad(
        const esimd::simd<uint32_t, 8 * BITS> & tw) {
    constexpr int NW = 8 * BITS;
    esimd::simd<uint32_t, NW + 2> tw_pad;
    tw_pad[0] = tw[NW - 1];
    tw_pad.template select<NW, 1>(1) = tw;
    tw_pad[NW + 1] = tw[0];
    return tw_pad;
}

// 8 lanes at a compile-time stride: r[i] = tw_pad[OFF + i*BITS], all indices constant.
template <int BITS, int OFF>
static ESIMD_INLINE esimd::simd<uint32_t, 8> trellis_pack8(
        const esimd::simd<uint32_t, 8 * BITS + 2> & tw_pad) {
    esimd::simd<uint32_t, 8> r;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        r[i] = tw_pad[OFF + i * BITS];
    }
    return r;
}

// Compile-time constant extraction of 8 lanes (r_lo = 0..7) for fixed (BITS, R_HI, S, C_LO).
// Zero iselect(), zero indirect a0 addressing, zero runtime index/shift math.
template <int BITS, int R_HI, int S, int C_LO>
static ESIMD_INLINE esimd::simd<uint32_t, 8> trellis_extract_state_8(
        const esimd::simd<uint32_t, 8 * BITS + 2> & tw_pad) {
    constexpr int NW         = 8 * BITS;
    constexpr int TOTAL      = 256 * BITS;
    constexpr int P_BASE     = 4 * R_HI + 8 * (S & 3) + 2 * (S >> 2) + C_LO;
    constexpr int START_BASE = ((P_BASE + 1) * BITS - 16 + TOTAL) % TOTAL;
    constexpr int W0_BASE    = START_BASE >> 5;
    constexpr int B          = START_BASE & 31;
    constexpr int OFF0       = (W0_BASE == NW - 1) ? 0 : (W0_BASE + 1);

    // select<8, BITS> is rejected for non-power-of-2 BITS (3,5,6,7): ESIMD's
    // region stride cannot be arbitrary. Use an explicit compile-time pack of 8
    // scalar reads with CONSTANT indices - still no a0 indirect addressing, which
    // is the whole point (iselect was the slow path).
    const esimd::simd<uint32_t, 8> w0 = trellis_pack8<BITS, OFF0>(tw_pad);
    if constexpr (B == 0) {
        return w0 >> 16u;
    } else if constexpr (B == 16) {
        return w0 & 0xFFFFu;
    } else if constexpr (B < 16) {
        return (w0 >> (uint32_t)(16 - B)) & 0xFFFFu;
    } else {
        const esimd::simd<uint32_t, 8> w1 = trellis_pack8<BITS, OFF0 + 1>(tw_pad);
        return ((w0 << (uint32_t)(B - 16)) | (w1 >> (uint32_t)(48 - B))) & 0xFFFFu;
    }
}

// ---------------------------------------------------------------------------------------------
// Superword extraction (BITS <= 5). ONE 32-bit window per lane covers all FOUR columns of a group.
//
// Math verified independently (tools/sycl-carbon/trellis_ref_model.py: 40/40 groups match the
// reference on all four columns; general proof in docs/prompts/ supplied by a second-opinion
// model). For a fixed group g = S&3 the four columns
//     c0=(S=g,C_LO=0)  c1=(g,1)  c2=(g+4,0)  c3=(g+4,1)
// have P_BASE = 8g + {0,1,2,3}, so their STARTs differ by exactly BITS bits and their 16-bit
// states occupy one contiguous window of 16 + 3*BITS <= 31 bits (BITS <= 5).
//
// sw is LEFT-aligned: sw bit (31-k) = stream bit (START_0 + k). Then column c's state is
//     (sw >> (16 - c*BITS)) & 0xFFFF        - all shifts non-negative for BITS <= 5.
// Lane-invariance is the key fact: trellis_pack8 advances i*BITS DWORDS = 32*i*BITS bits, so the
// intra-dword offset is (B + c*BITS) mod 32 and does NOT depend on the lane.
template <int BITS, int R_HI, int G>
static ESIMD_INLINE esimd::simd<uint32_t, 8> trellis_extract_sw8(
        const esimd::simd<uint32_t, 8 * BITS + 2> & tw_pad) {
    static_assert(BITS >= 1 && BITS <= 5, "superword window is 16+3*BITS <= 31 only for BITS <= 5");
    constexpr int NW         = 8 * BITS;
    constexpr int TOTAL      = 256 * BITS;
    constexpr int P_BASE     = 4 * R_HI + 8 * G;
    constexpr int START_BASE = ((P_BASE + 1) * BITS - 16 + TOTAL) % TOTAL;
    constexpr int W0_BASE    = START_BASE >> 5;
    constexpr int B          = START_BASE & 31;
    constexpr int OFF0       = (W0_BASE == NW - 1) ? 0 : (W0_BASE + 1);

    const esimd::simd<uint32_t, 8> w0 = trellis_pack8<BITS, OFF0>(tw_pad);
    if constexpr (B == 0) {
        return w0;
    } else {
        // funnel shift: the window straddles the w0/w1 dword boundary by construction
        const esimd::simd<uint32_t, 8> w1 = trellis_pack8<BITS, OFF0 + 1>(tw_pad);
        return (w0 << (uint32_t) B) | (w1 >> (uint32_t)(32 - B));
    }
}

// The four columns of group G from one superword, for both R_HI halves (lanes 0-7 and 8-15).
// Column -> destination is (S, C_LO) = (G,0), (G,1), (G+4,0), (G+4,1), matching the reference.
template <int BITS, int G>
static ESIMD_INLINE void trellis_decode_group4_vnni(
        const esimd::simd<uint32_t, 8 * BITS + 2> & tw_pad,
        esimd::simd<sycl::half, 256> & B) {
    esimd::simd<uint32_t, 16> sw;
    sw.template select<8, 1>(0) = trellis_extract_sw8<BITS, 0, G>(tw_pad);
    sw.template select<8, 1>(8) = trellis_extract_sw8<BITS, 1, G>(tw_pad);
    // left-aligned: column c occupies sw bits [31-c*BITS .. 16-c*BITS]
    ((void) 0);
    const esimd::simd<uint32_t, 16> s0 = (sw >> (uint32_t)(16 - 0 * BITS)) & 0xFFFFu;
    const esimd::simd<uint32_t, 16> s1 = (sw >> (uint32_t)(16 - 1 * BITS)) & 0xFFFFu;
    const esimd::simd<uint32_t, 16> s2 = (sw >> (uint32_t)(16 - 2 * BITS)) & 0xFFFFu;
    const esimd::simd<uint32_t, 16> s3 = (sw >> (uint32_t)(16 - 3 * BITS)) & 0xFFFFu;
    auto emit = [&](const esimd::simd<uint32_t, 16> & state, int S, int C_LO) {
        const esimd::simd<uint32_t, 16> x  = state * 0x83DCD12Du;
        esimd::simd<uint32_t, 16> u = (x >> 2u) & 0x3F3F3F3Fu;
        const esimd::simd<int32_t, 16> v = esimd::dp4a<int32_t, int32_t, int32_t, int32_t, 16>(
            esimd::simd<int32_t, 16>(-126), u.template bit_cast_view<int32_t>(),
            esimd::simd<int32_t, 16>(0x01010101));
        B.template select<16, 2>(S * 32 + C_LO) = esimd::convert<sycl::half>(v);
    };
    emit(s0, G,     0);
    emit(s1, G,     1);
    emit(s2, G + 4, 0);
    emit(s3, G + 4, 1);
}

template <int BITS, int S, int C_LO>
static ESIMD_INLINE void trellis_decode_col_vnni(
        const esimd::simd<uint32_t, 8 * BITS + 2> & tw_pad,
        esimd::simd<sycl::half, 256> & B) {
    esimd::simd<uint32_t, 16> state;
    state.template select<8, 1>(0) = trellis_extract_state_8<BITS, 0, S, C_LO>(tw_pad);
    state.template select<8, 1>(8) = trellis_extract_state_8<BITS, 1, S, C_LO>(tw_pad);

    // 4x6-bit sum. Each byte of u is in [0,63] (< 127), so a u8 dot-product
    // against all-ones is EXACTLY the byte-wise sum - no saturation, no precision
    // loss. Verified independently: SWAR and byte-wise agree on 200k random cases.
    // ONE hardware dp4a replaces the previous 6-op SWAR sequence
    // (shr, add, shr, add, and, sub) => 5 fewer SIMD16 ops per column.
    const esimd::simd<uint32_t, 16> x = state * 0x83DCD12Du;
    esimd::simd<uint32_t, 16> u = (x >> 2u) & 0x3F3F3F3Fu;   // non-const: bit_cast_view needs a mutable view
    const esimd::simd<int32_t, 16>  v = esimd::dp4a<int32_t, int32_t, int32_t, int32_t, 16>(
        esimd::simd<int32_t, 16>(-126),
        u.template bit_cast_view<int32_t>(),
        esimd::simd<int32_t, 16>(0x01010101)) ;

    B.template select<16, 2>(S * 32 + C_LO) = esimd::convert<sycl::half>(v);
}

template <int BITS, std::size_t... G_IDX>
static ESIMD_INLINE esimd::simd<sycl::half, 256> trellis_decode_tile_from_pad(
        const esimd::simd<uint32_t, 8 * BITS + 2> & tw_pad,
        std::index_sequence<G_IDX...>) {
    esimd::simd<sycl::half, 256> B;
    if constexpr (BITS <= 5) {
        // one superword per group covers four columns: 4 groups replace 16 column extractions
        ((trellis_decode_group4_vnni<BITS, (int) G_IDX>(tw_pad, B)), ...);
    } else {
        ((trellis_decode_col_vnni<BITS, (int) G_IDX, 0>(tw_pad, B),
          trellis_decode_col_vnni<BITS, (int) G_IDX, 1>(tw_pad, B)), ...);
    }
    return B;
}

// Groups to iterate: 4 for the superword path (BITS<=5), 8 for per-column.
template <int BITS> struct trellis_ngroups { static constexpr int value = (BITS <= 5) ? 4 : 8; };

template <int BITS>
static ESIMD_INLINE esimd::simd<sycl::half, 256> trellis_decode_tile_vnni(const uint32_t * tile) {
    constexpr int NW = 8 * BITS;
    const esimd::simd<uint32_t, NW> tw = trellis_load_words<NW>(tile);
    return trellis_decode_tile_from_pad<BITS>(
        trellis_make_pad<BITS>(tw),
        std::make_index_sequence<(std::size_t) trellis_ngroups<BITS>::value>{});
}

template <int BITS, int RC, int MTILES>
static ESIMD_INLINE void trellis_accum_tile(
        const esimd::simd<sycl::half, 256> & B,
        const sycl::half * x_h,
        int64_t K, int64_t T, int64_t t_base, int64_t kt,
        esimd::simd<float, RC * N_TILE> (&acc)[MTILES]) {
    if constexpr (RC == 1 && MTILES == 1) {
        const esimd::simd<sycl::half, K_TILE> A =
            esimd::block_load<sycl::half, K_TILE>(x_h + t_base * K + kt * K_TILE);
        acc[0] = xmx::dpas<8, 1, float>(acc[0], B, A);
    } else {
        #pragma unroll
        for (int mt = 0; mt < MTILES; ++mt) {
            esimd::simd<sycl::half, RC * K_TILE> A = 0;
            const int64_t t0 = t_base + mt * RC;
            #pragma unroll
            for (int m = 0; m < RC; ++m) {
                const int64_t t = t0 + m;
                if (t < T) {
                    A.template select<K_TILE, 1>(m * K_TILE) =
                        esimd::block_load<sycl::half, K_TILE>(x_h + t * K + kt * K_TILE);
                }
            }
            acc[mt] = xmx::dpas<8, RC, float>(acc[mt], B, A);
        }
    }
}

template <int BITS, int RC, int MTILES, int WG_K>
static void launch_trellis_xmx_esimd(sycl::queue & q,
                                     const uint32_t * codes,
                                     const sycl::half * x_h,
                                     const float * x_norm,
                                     const float * post,
                                     float * y,
                                     int64_t K, int64_t N, int64_t T) {
    constexpr int NW = 8 * BITS;
    const int64_t n_tiles_n = N / N_TILE;
    const int64_t n_tiles_k = K / K_TILE;
    const int64_t m_step    = (int64_t) RC * MTILES;
    const int64_t n_tiles_m = (T + m_step - 1) / m_step;

    sycl::nd_range<2> ndr(
        sycl::range<2>((size_t) n_tiles_m, (size_t)(n_tiles_n * WG_K)),
        sycl::range<2>(1, (size_t) WG_K));

    q.parallel_for(ndr, [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
        const int64_t m_grp  = (int64_t) item.get_group(0);
        const int64_t n_grp  = (int64_t) item.get_group(1);
        const int     tid_k  = (int) item.get_local_id(1);
        const int64_t t_base = m_grp * m_step;
        const int64_t n0     = n_grp * N_TILE;
        const uint32_t * wbase = codes + (uint64_t) n_grp * (uint64_t) n_tiles_k * NW;

        esimd::simd<float, RC * N_TILE> acc[MTILES];
        #pragma unroll
        for (int mt = 0; mt < MTILES; ++mt) acc[mt] = 0.0f;

        // Pair-tile path for BITS <= 5 (keeps tw2 <= 80 words = 5 GRFs; avoids
        // 256-GRF mode for BITS 6..8 where single-tile loads are already >= 192B).
        if constexpr (BITS <= 5) {
            const int64_t n_pairs = n_tiles_k / 2;
            // PERTURBATION (measurement, not committed as a win): software prefetch one
            // pair-iteration ahead. The serial K loop issues block_load and immediately
            // stalls on tw2; the hardware counters show ~46% L1 hit with L3 misses
            // dominating (streaming weights), so the next pair's lines are a candidate
            // for hiding that latency. 2*NW words = 8*NW bytes.
            constexpr int64_t PF_BYTES = (int64_t)(2 * NW) * 4;
            for (int64_t kp = tid_k; kp < n_pairs; kp += WG_K) {
                const int64_t kt = kp * 2;
                if (kp + WG_K < n_pairs) {
                    // Prefetch the WHOLE next tile pair, one cacheline at a time.
                    //
                    // The gather form prefetch<T, N, VS>(p, byte_offsets, mask) was wrong
                    // here: passing byte_offsets = simd(0) makes all N lanes prefetch the
                    // SAME word at offset 0, so the 2nd and 3rd cachelines of the 192-byte
                    // tile pair were never touched - it only looked like it worked.
                    // Use the single-address form (usm-pf-8) at 0/64/128 bytes instead.
                    const uint32_t * pf = wbase + (kt + 2 * WG_K) * NW;
                    constexpr int PF_BYTES = 2 * NW * 4;
                    constexpr int PF_LINES = (PF_BYTES + 63) / 64;
                    #pragma unroll
                    for (int li = 0; li < PF_LINES; ++li) {
                        esimd::prefetch<uint32_t, 1>(
                            pf, (uint32_t)(li * 64),
                            esimd::properties(esimd::cache_hint_L1<esimd::cache_hint::cached>,
                                              esimd::cache_hint_L2<esimd::cache_hint::cached>));
                    }
                }
                esimd::simd<uint32_t, 2 * NW> tw2 =
                    trellis_load_words<2 * NW>(wbase + kt * NW);
                {
                    // select<> on a const simd is a const view; take a mutable copy
                    // of each half so trellis_make_pad can read it normally.
                    esimd::simd<uint32_t, NW> t0 = tw2.template select<NW, 1>(0);
                    const esimd::simd<sycl::half, 256> B = trellis_decode_tile_from_pad<BITS>(
                        trellis_make_pad<BITS>(t0),
                        std::make_index_sequence<(std::size_t) trellis_ngroups<BITS>::value>{});
                    trellis_accum_tile<BITS, RC, MTILES>(B, x_h, K, T, t_base, kt, acc);
                }
                {
                    esimd::simd<uint32_t, NW> t1 = tw2.template select<NW, 1>(NW);
                    const esimd::simd<sycl::half, 256> B = trellis_decode_tile_from_pad<BITS>(
                        trellis_make_pad<BITS>(t1),
                        std::make_index_sequence<(std::size_t) trellis_ngroups<BITS>::value>{});
                    trellis_accum_tile<BITS, RC, MTILES>(B, x_h, K, T, t_base, kt + 1, acc);
                }
            }
            if ((n_tiles_k & 1) != 0 && tid_k == 0) {
                const int64_t kt = n_tiles_k - 1;
                const esimd::simd<sycl::half, 256> B = trellis_decode_tile_vnni<BITS>(wbase + kt * NW);
                trellis_accum_tile<BITS, RC, MTILES>(B, x_h, K, T, t_base, kt, acc);
            }
        } else {
            for (int64_t kt = tid_k; kt < n_tiles_k; kt += WG_K) {
                const esimd::simd<sycl::half, 256> B = trellis_decode_tile_vnni<BITS>(wbase + kt * NW);
                trellis_accum_tile<BITS, RC, MTILES>(B, x_h, K, T, t_base, kt, acc);
            }
        }

        if constexpr (WG_K == 1) {
            const esimd::simd<float, N_TILE> post_v = (post != nullptr)
                ? esimd::block_load<float, N_TILE>(post + n0)
                : esimd::simd<float, N_TILE>(1.0f);
            #pragma unroll
            for (int mt = 0; mt < MTILES; ++mt) {
                const int64_t t0 = t_base + mt * RC;
                #pragma unroll
                for (int m = 0; m < RC; ++m) {
                    const int64_t t = t0 + m;
                    if (t < T) {
                        esimd::simd<float, N_TILE> out = acc[mt].template select<N_TILE, 1>(m * N_TILE);
                        out *= x_norm[t];
                        if (post != nullptr) out *= post_v;
                        esimd::block_store<float, N_TILE>(y + t * N + n0, out);
                    }
                }
            }
        } else {
            static_assert(MTILES == 1, "WG_K > 1 is only used at decode sizes (MTILES == 1)");
            constexpr uint32_t SLM_BYTES = (uint32_t)(WG_K * RC * N_TILE * sizeof(float));
            esimd::slm_init<SLM_BYTES>();
            #pragma unroll
            for (int m = 0; m < RC; ++m) {
                esimd::slm_block_store<float, N_TILE>(
                    (uint32_t)((tid_k * RC + m) * N_TILE * sizeof(float)),
                    acc[0].template select<N_TILE, 1>(m * N_TILE));
            }
            esimd::barrier();
            if (tid_k == 0) {
                const esimd::simd<float, N_TILE> post_v = (post != nullptr)
                    ? esimd::block_load<float, N_TILE>(post + n0)
                    : esimd::simd<float, N_TILE>(1.0f);
                #pragma unroll
                for (int m = 0; m < RC; ++m) {
                    const int64_t t = t_base + m;
                    if (t < T) {
                        esimd::simd<float, N_TILE> sum = acc[0].template select<N_TILE, 1>(m * N_TILE);
                        #pragma unroll
                        for (int k = 1; k < WG_K; ++k) {
                            sum += esimd::slm_block_load<float, N_TILE>(
                                (uint32_t)((k * RC + m) * N_TILE * sizeof(float)));
                        }
                        sum *= x_norm[t];
                        if (post != nullptr) sum *= post_v;
                        esimd::block_store<float, N_TILE>(y + t * N + n0, sum);
                    }
                }
            }
        }
    });
}

template <int BITS>
static void dispatch_trellis_xmx_bits(sycl::queue & q, const uint32_t * codes,
                                      const sycl::half * x_h, const float * x_norm,
                                      const float * post, float * y,
                                      int64_t K, int64_t N, int64_t T) {
    const bool small_n = (N / N_TILE) < 512;
    const int64_t n_tiles_k = K / K_TILE;
    if (T == 1) {
        if (small_n && n_tiles_k >= 32)
            launch_trellis_xmx_esimd<BITS, 1, 1, 16>(q, codes, x_h, x_norm, post, y, K, N, T);
        else if (n_tiles_k >= 16)
            launch_trellis_xmx_esimd<BITS, 1, 1, 8>(q, codes, x_h, x_norm, post, y, K, N, T);
        else
            launch_trellis_xmx_esimd<BITS, 1, 1, 4>(q, codes, x_h, x_norm, post, y, K, N, T);
    } else if (T == 2) {
        if (small_n) launch_trellis_xmx_esimd<BITS, 2, 1, 8>(q, codes, x_h, x_norm, post, y, K, N, T);
        else         launch_trellis_xmx_esimd<BITS, 2, 1, 4>(q, codes, x_h, x_norm, post, y, K, N, T);
    } else if (T <= 4) {
        if (small_n) launch_trellis_xmx_esimd<BITS, 4, 1, 4>(q, codes, x_h, x_norm, post, y, K, N, T);
        else         launch_trellis_xmx_esimd<BITS, 4, 1, 2>(q, codes, x_h, x_norm, post, y, K, N, T);
    } else if (T <= 8) {
        if (small_n) launch_trellis_xmx_esimd<BITS, 8, 1, 4>(q, codes, x_h, x_norm, post, y, K, N, T);
        else         launch_trellis_xmx_esimd<BITS, 8, 1, 1>(q, codes, x_h, x_norm, post, y, K, N, T);
    } else if (T < 32) {
        launch_trellis_xmx_esimd<BITS, 8, 2, 1>(q, codes, x_h, x_norm, post, y, K, N, T);
    } else {
        launch_trellis_xmx_esimd<BITS, 8, 4, 1>(q, codes, x_h, x_norm, post, y, K, N, T);
    }
}

} // namespace ggml_sycl_trellis_xmx

#endif // GGML_SYCL_MMVQ_HAS_XMX && GGML_SYCL_SUPPORT_XMX
#endif // GGML_SYCL_TRELLIS_XMX_HPP
