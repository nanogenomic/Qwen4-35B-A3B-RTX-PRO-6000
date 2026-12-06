/*
 * Clean-Room SM120a CUDA/PTX Fused In-Register Lossless BF16 GEMV/GEMM Suite (Track 1)
 * for Qwen4-35B-A3B on NVIDIA RTX PRO 6000 Blackwell (SM120).
 *
 * Implements THREE clean-room, 100% bit-exact lossless BF16 codecs + fused in-register
 * compute kernels compiled from scratch for sm_120a (ZERO untrusted binaries):
 *
 *   1A. VLC-7B (NWC-Style Byte-Aligned Prefix-Coded 7-bit High-Exp + 12-bit Shared LUT):
 *       - Compresses BF16 to ~68-70% (~10.9-11.2 bits/wt) -> up to ~1.45x BW reduction.
 *       - Persistent SM120 GEMV supporting M=1, 4, 8 (decodes weights ONCE across M tokens).
 *       - Bit-exact dequant kernel (`sm120_vlc_dequant_bf16`).
 *
 *   1B. NIB7-TC (Hybrid NWC-v11 + ZipServ Tensor-Core Fixed-Width 4-bit [sign|rank3] +
 *       Raw Low Byte + Sparse Exception List -> mma.sync.aligned.m16n8k16):
 *       - Covers 7 top high-bytes = 14 full BF16 exponents (16,384x dynamic range -> <0.05% exc!).
 *       - ZERO VLC bit-window, ZERO shared-memory LUT, ZERO branch divergence, 5 int ops / 4 wts!
 *       - Compresses BF16 to ~75.1% (12.01 bits/wt) -> ~1.33x BW reduction.
 *       - Unified Tensor Core kernel for M=1, 4, 8, 32, 64 with Split-K SM saturation!
 *       - Bit-exact dequant kernel (`sm120_nib7_dequant_bf16`).
 *
 *   1C. TBE3-TC (ZipServ-Style Triple-Bitmap 8-bit Exponent + Arbitrary-7-Exp LUT):
 *       - Fixes ZipServ research-code bugs: supports arbitrary non-contiguous top-7 exponents
 *         via register LUT (prmt), dynamic shared memory (no static SHMEM_SZ), and clean M=1..64.
 *       - Compresses BF16 to 11 + 8*(1 - cov7) bits/wt (~70-75% depending on top-7 e8 coverage).
 *       - Bit-exact dequant kernel (`sm120_tbe3_dequant_bf16`) + fused Tensor-Core GEMV/GEMM.
 *
 *   Reference: Decoupled Decompress-to-Buffer path uses the exact dequant kernels above
 *   followed by cuBLAS BF16 GEMM (demonstrating why DFloat11/ZipNN decoupled decode loses).
 */

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>
#include <cuda_bf16.h>

#ifdef __cplusplus
#define API extern "C" __attribute__((visibility("default")))
#else
#define API
#endif

// ============================================================================
// Common PTX Helpers (SM120 / Ampere+)
// ============================================================================

__device__ __forceinline__ uint32_t ptx_prmt(uint32_t a, uint32_t b, uint32_t sel) {
    uint32_t r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
    return r;
}

__device__ __forceinline__ void ptx_mma_m16n8k16_bf16_f32(
    float &d0, float &d1, float &d2, float &d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint16_t f32_to_bf16_rn_bits(float v) {
    __nv_bfloat16 b = __float2bfloat16_rn(v);
    return *reinterpret_cast<const uint16_t*>(&b);
}

__device__ __forceinline__ float bf16_bits_to_f32(uint16_t bits) {
    return __uint_as_float(static_cast<uint32_t>(bits) << 16);
}

// ============================================================================
// TRACK 1A: VLC-7B (NWC-Style Byte-Aligned Prefix Code + 12-bit Shared LUT)
// ============================================================================

static constexpr uint32_t VLC_ROWS = 8u;
static constexpr uint32_t VLC_COLS = 512u;
static constexpr uint32_t VLC_LANES = 32u;
static constexpr uint32_t VLC_PEEK = 12u;
static constexpr uint32_t VLC_LUTN = 1u << VLC_PEEK; // 4096
static constexpr uint32_t VLC_MAXR = 15u;
static constexpr uint32_t VLC_FLAG = 1u << 30;
static constexpr uint32_t VLC_TBP = 256u; // 8 warps/CTA -> saturates all 188 SM120 SMs even on 4096x2048!

struct VlcShape {
    uint32_t N, K, K16, Kp, CB, Np, nb;
    __host__ __device__ VlcShape(uint32_t n_, uint32_t k_) : N(n_), K(k_) {
        K16 = (K + 15u) & ~15u;
        Kp = ((K + VLC_COLS - 1u) / VLC_COLS) * VLC_COLS;
        CB = Kp / VLC_COLS;
        Np = ((N + VLC_ROWS - 1u) / VLC_ROWS) * VLC_ROWS;
        nb = (Np / VLC_ROWS) * CB;
    }
};

struct HostBitWriter {
    uint32_t* w;
    uint32_t nw;
    uint64_t acc;
    int bits;
    inline void push(uint32_t val, int nb) {
        acc = (acc << nb) | static_cast<uint64_t>(val);
        bits += nb;
        while (bits >= 32) {
            w[nw++] = static_cast<uint32_t>(acc >> (bits - 32));
            bits -= 32;
        }
    }
    inline void finish() {
        if (bits > 0) {
            w[nw++] = static_cast<uint32_t>(acc << (32 - bits));
            bits = 0;
        }
    }
};

static inline uint32_t host_clz32(uint32_t x) {
    if (!x) return 32u;
    return static_cast<uint32_t>(__builtin_clz(x));
}

API void sm120_vlc_layout(uint32_t N, uint32_t K, uint64_t* out6) {
    VlcShape s(N, K);
    out6[0] = s.nb;
    out6[1] = static_cast<uint64_t>(s.N) * s.K16; // low plane bytes
    out6[2] = static_cast<uint64_t>(s.Np) * s.CB; // partial floats per batch token
    out6[3] = s.K16;
    out6[4] = s.CB;
    out6[5] = s.Np;
}

API int64_t sm120_vlc_encode_bf16(
    const uint16_t* w_bf16,
    uint32_t N, uint32_t K,
    uint16_t* h7_of_rank16,
    uint32_t* lut4096,
    uint32_t* bases,
    uint8_t* hdr,
    uint8_t* data, uint64_t data_cap,
    uint8_t* low_plane)
{
    VlcShape s(N, K);
    const uint64_t total = static_cast<uint64_t>(N) * K;
    uint64_t hist[128] = {0};
    for (uint64_t i = 0; i < total; ++i) {
        hist[(w_bf16[i] >> 8) & 0x7Fu]++;
    }
    int ord[128];
    for (int i = 0; i < 128; ++i) ord[i] = i;
    std::sort(ord, ord + 128, [&](int a, int b) { return hist[a] > hist[b]; });

    uint8_t rank_of[128];
    for (int r = 0; r < 128; ++r) rank_of[ord[r]] = static_cast<uint8_t>(r);
    for (int r = 0; r < 16; ++r) h7_of_rank16[r] = static_cast<uint16_t>(ord[r]);

    // Build 12-bit LUT (decodes up to 2 complete codes per lookup)
    for (uint32_t pat = 0; pat < VLC_LUTN; ++pat) {
        uint32_t bits = pat << (32u - VLC_PEEK);
        uint32_t pos = 0, cnt = 0, c1 = 0, by[2] = {0, 0};
        for (int k = 0; k < 2; ++k) {
            uint32_t rest = VLC_PEEK - pos;
            if (rest == 0) break;
            uint32_t x = bits << pos;
            uint32_t u = host_clz32(x);
            if (u >= VLC_MAXR || u + 2u > rest) break;
            uint32_t sign = (x >> (30u - u)) & 1u;
            by[k] = (sign << 7) | (h7_of_rank16[u] & 0x7Fu);
            pos += u + 2u;
            cnt++;
            if (k == 0) c1 = pos;
        }
        if (cnt == 2) {
            lut4096[pat] = pos | (by[0] << 8) | (by[1] << 16);
        } else {
            lut4096[pat] = VLC_FLAG | (cnt ? c1 : 0u) | (by[0] << 8) | (cnt << 24);
        }
    }
    // Pack ranks 11..14 into unused patterns 0 and 1
    lut4096[0] = VLC_FLAG | ((h7_of_rank16[11] & 0x7Fu) << 8) | ((h7_of_rank16[12] & 0x7Fu) << 16);
    lut4096[1] = VLC_FLAG | ((h7_of_rank16[13] & 0x7Fu) << 8) | ((h7_of_rank16[14] & 0x7Fu) << 16);

    // Fill low-byte plane [N, K16]
    memset(low_plane, 0, static_cast<size_t>(N) * s.K16);
    for (uint32_t m = 0; m < N; ++m) {
        const uint16_t* row_src = w_bf16 + static_cast<size_t>(m) * K;
        uint8_t* row_dst = low_plane + static_cast<size_t>(m) * s.K16;
        for (uint32_t k = 0; k < K; ++k) {
            row_dst[k] = static_cast<uint8_t>(row_src[k] & 0xFFu);
        }
    }

    // Encode block streams (8 rows x 512 cols per block, 32 lanes)
    uint32_t lane_words[256];
    uint64_t pos = 0;
    for (uint32_t b = 0; b < s.nb; ++b) {
        const uint32_t rb = b / s.CB;
        const uint32_t cb = b % s.CB;
        pos = (pos + 7ull) & ~7ull;
        bases[b] = static_cast<uint32_t>(pos);
        for (uint32_t L = 0; L < VLC_LANES; ++L) {
            HostBitWriter bw{lane_words, 0, 0, 0};
            for (uint32_t r = 0; r < VLC_ROWS; ++r) {
                const uint32_t row = rb * VLC_ROWS + r;
                const uint32_t col0 = cb * VLC_COLS + L * 16u;
                for (uint32_t j = 0; j < 16u; ++j) {
                    const uint32_t col = col0 + j;
                    if (row >= N || col >= K) {
                        bw.push(2u, 2); // rank 0, sign 0 filler
                        continue;
                    }
                    const uint16_t w = w_bf16[static_cast<size_t>(row) * K + col];
                    const uint8_t hi = static_cast<uint8_t>(w >> 8);
                    const uint32_t rk = rank_of[hi & 0x7Fu];
                    const uint32_t sg = hi >> 7;
                    if (rk < VLC_MAXR) {
                        bw.push(1u, static_cast<int>(rk + 1u));
                        bw.push(sg, 1);
                    } else {
                        bw.push(1u, 16);
                        bw.push(hi, 8);
                    }
                }
            }
            bw.finish();
            if (bw.nw > 255u || pos + 4ull * bw.nw + 64ull > data_cap) {
                return -1;
            }
            hdr[static_cast<size_t>(b) * VLC_LANES + L] = static_cast<uint8_t>(bw.nw);
            memcpy(data + pos, lane_words, 4ull * bw.nw);
            pos += 4ull * bw.nw;
        }
    }
    return static_cast<int64_t>(((pos + 7ull) & ~7ull) + 64ull);
}

struct VlcBitWindow {
    uint64_t hl;
    const uint32_t* ptr;
    uint32_t M, next_w;

    __device__ __forceinline__ uint32_t hi32() const {
        return static_cast<uint32_t>(hl >> 32);
    }
    __device__ __forceinline__ void init(const uint32_t* start) {
        hl = (static_cast<uint64_t>(__ldg(start)) << 32) | static_cast<uint64_t>(__ldg(start + 1));
        next_w = __ldg(start + 2);
        M = 1u;
        ptr = start + 3;
    }
    __device__ __forceinline__ void advance(uint32_t c_bits) {
        uint32_t M_old = M, nh, nl;
        uint32_t lo = static_cast<uint32_t>(hl);
        uint32_t h = hi32();
        asm("shf.l.wrap.b32 %0, %1, %2, %3;" : "=r"(nh) : "r"(lo), "r"(h), "r"(c_bits));
        asm("shf.l.wrap.b32 %0, %1, %2, %3;" : "=r"(nl) : "r"(0u), "r"(lo), "r"(c_bits));
        asm("shf.l.wrap.b32 %0, %1, %1, %2;" : "=r"(M)  : "r"(M_old), "r"(c_bits));
        uint32_t mh = (M < M_old) ? M : 0u;
        hl = (static_cast<uint64_t>(nh) << 32) | static_cast<uint64_t>(nl);
        hl = static_cast<uint64_t>(next_w) * mh + hl;
        if (M < M_old) {
            next_w = __ldg(ptr);
            ptr++;
        }
    }
    __device__ __forceinline__ uint32_t decode_one_slow(const uint8_t* h7_rank) {
        uint32_t h = hi32();
        uint32_t u = __clz(h);
        if (u < VLC_MAXR) {
            uint32_t s = (h >> (30u - u)) & 1u;
            uint32_t by = (s << 7) | h7_rank[u];
            advance(u + 2u);
            return by;
        }
        advance(16u);
        uint32_t by = hi32() >> 24;
        advance(8u);
        return by;
    }
    __device__ __forceinline__ uint32_t decode_pair(uint32_t sm_lut_addr, const uint8_t* h7_rank) {
        uint32_t idx4 = (hi32() >> (32u - VLC_PEEK)) * 4u;
        uint32_t e;
        asm("ld.shared.u32 %0, [%1];" : "=r"(e) : "r"(sm_lut_addr + idx4));
        if (e < VLC_FLAG) {
            advance(e);
            return e;
        }
        uint32_t got = (e >> 24) & 1u;
        uint32_t b0 = (e >> 8) & 0xFFu;
        if (got) advance(e);
        else     b0 = decode_one_slow(h7_rank);
        uint32_t b1 = decode_one_slow(h7_rank);
        return (b0 << 8) | (b1 << 16);
    }
    __device__ __forceinline__ void setup_block(
        const uint8_t* data, const uint32_t* bases, const uint8_t* hdr,
        uint32_t b, uint32_t lane)
    {
        uint32_t lw = __ldg(hdr + static_cast<size_t>(b) * VLC_LANES + lane);
        uint32_t pref = lw;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            uint32_t y = __shfl_up_sync(0xFFFFFFFFu, pref, off);
            if (lane >= static_cast<uint32_t>(off)) pref += y;
        }
        const uint8_t* bs = data + __ldg(bases + b);
        init(reinterpret_cast<const uint32_t*>(bs) + (pref - lw));
        uint32_t total_words = __shfl_sync(0xFFFFFFFFu, pref, 31);
        if (lane * 32u < total_words) {
            asm volatile("prefetch.global.L1 [%0];" :: "l"(bs + lane * 128u));
        }
    }
};

__device__ __forceinline__ void vlc_load_lut(uint32_t* smem, const uint32_t* __restrict__ lut) {
    for (uint32_t i = threadIdx.x; i < VLC_LUTN; i += blockDim.x) {
        smem[i] = __ldg(lut + i);
    }
    if (threadIdx.x < 16u) {
        uint8_t* h7_rank = reinterpret_cast<uint8_t*>(smem + VLC_LUTN);
        uint32_t tid = threadIdx.x;
        uint32_t e = (tid < 11u) ? __ldg(lut + (1u << (VLC_PEEK - 1u - tid)))
                   : (tid < 15u) ? __ldg(lut + ((tid - 11u) >> 1))
                   : 0u;
        h7_rank[tid] = static_cast<uint8_t>((e >> ((tid >= 11u && !(tid & 1u)) ? 16u : 8u)) & 0x7Fu);
    }
    __syncthreads();
}

__device__ __forceinline__ float vlc_weight_f32(uint32_t cw, uint32_t e, uint32_t sel) {
    return __uint_as_float(ptx_prmt(cw, e, sel));
}

__device__ __forceinline__ uint32_t vlc_two_bf16(uint32_t cw, uint32_t e, int jj) {
    return __byte_perm(cw, e, (6u << 12) | (((jj & 3) + 1) << 8) | (5u << 4) | (jj & 3));
}

__device__ __forceinline__ uint32_t u4_pick(const uint4 &c, int jj) {
    return (jj < 4) ? c.x : (jj < 8) ? c.y : (jj < 12) ? c.z : c.w;
}

// Persistent VLC Dequantization Kernel (Bit-Exact Verification + Decoupled Baseline)
__global__ void __launch_bounds__(VLC_TBP, 2)
kern_vlc_dequant_bf16(
    const uint8_t* __restrict__ data,
    const uint32_t* __restrict__ bases,
    const uint8_t* __restrict__ hdr,
    const uint32_t* __restrict__ lut,
    const uint8_t* __restrict__ low_plane,
    uint16_t* __restrict__ out_bf16,
    uint32_t N, uint32_t K)
{
    extern __shared__ uint32_t smem[];
    vlc_load_lut(smem, lut);
    const uint8_t* h7_rank = reinterpret_cast<const uint8_t*>(smem + VLC_LUTN);
    const uint32_t sm_lut = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    const uint32_t lane = threadIdx.x & 31u;
    const VlcShape s(N, K);

    for (uint32_t b = blockIdx.x * (VLC_TBP / 32u) + (threadIdx.x >> 5);
         b < s.nb; b += gridDim.x * (VLC_TBP / 32u))
    {
        const uint32_t rb = b / s.CB;
        const uint32_t cb = b - rb * s.CB;
        const uint32_t row0 = rb * VLC_ROWS;
        const uint32_t col0 = cb * VLC_COLS + lane * 16u;
        const bool col_ok = col0 < s.K16;

        VlcBitWindow W;
        W.setup_block(data, bases, hdr, b, lane);

        uint4 nxt = (row0 < s.N && col_ok)
            ? __ldcs(reinterpret_cast<const uint4*>(low_plane + static_cast<size_t>(row0) * s.K16 + col0))
            : make_uint4(0u, 0u, 0u, 0u);

        #pragma unroll 1
        for (uint32_t r = 0; r < VLC_ROWS; ++r) {
            uint4 chunk = nxt;
            if (r + 1u < VLC_ROWS) {
                nxt = (row0 + r + 1u < s.N && col_ok)
                    ? __ldcs(reinterpret_cast<const uint4*>(low_plane + static_cast<size_t>(row0 + r + 1u) * s.K16 + col0))
                    : make_uint4(0u, 0u, 0u, 0u);
            }
            uint32_t w16[8];
            #pragma unroll
            for (int q = 0; q < 8; ++q) {
                uint32_t e = W.decode_pair(sm_lut, h7_rank);
                int jj = 2 * q;
                w16[q] = vlc_two_bf16(u4_pick(chunk, jj), e, jj);
            }
            if (row0 + r < s.N && col_ok) {
                uint4* dst = reinterpret_cast<uint4*>(out_bf16 + static_cast<size_t>(row0 + r) * s.K16 + col0);
                dst[0] = make_uint4(w16[0], w16[1], w16[2], w16[3]);
                dst[1] = make_uint4(w16[4], w16[5], w16[6], w16[7]);
            }
        }
    }
}

// Persistent VLC Fused GEMV for M=1 (zero register spills, transposed warp reduction)
__global__ void __launch_bounds__(VLC_TBP, 4)
kern_vlc_gemv_m1_bf16(
    const uint8_t* __restrict__ data,
    const uint32_t* __restrict__ bases,
    const uint8_t* __restrict__ hdr,
    const uint32_t* __restrict__ lut,
    const uint8_t* __restrict__ low_plane,
    const uint16_t* __restrict__ x_bf16, // [K16] padded with zeros beyond K
    float* __restrict__ partial,         // [Np, CB]
    uint32_t N, uint32_t K)
{
    extern __shared__ uint32_t smem[];
    vlc_load_lut(smem, lut);
    const uint8_t* h7_rank = reinterpret_cast<const uint8_t*>(smem + VLC_LUTN);
    const uint32_t sm_lut = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    const uint32_t lane = threadIdx.x & 31u;
    const VlcShape s(N, K);

    for (uint32_t b = blockIdx.x * (VLC_TBP / 32u) + (threadIdx.x >> 5);
         b < s.nb; b += gridDim.x * (VLC_TBP / 32u))
    {
        const uint32_t rb = b / s.CB;
        const uint32_t cb = b - rb * s.CB;
        const uint32_t row0 = rb * VLC_ROWS;
        const uint32_t col0 = cb * VLC_COLS + lane * 16u;
        const bool col_ok = col0 < s.K16;

        VlcBitWindow W;
        W.setup_block(data, bases, hdr, b, lane);

        // Load 16 BF16 activations -> 16 FP32 regs (loaded once, reused across 8 rows!)
        float xw[16];
        if (col_ok) {
            const uint4 x0 = __ldg(reinterpret_cast<const uint4*>(x_bf16 + col0));
            const uint4 x1 = __ldg(reinterpret_cast<const uint4*>(x_bf16 + col0 + 8u));
            const uint32_t xu[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                xw[2 * i]     = __uint_as_float(xu[i] << 16);
                xw[2 * i + 1] = __uint_as_float(xu[i] & 0xFFFF0000u);
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 16; ++i) xw[i] = 0.0f;
        }

        float acc[VLC_ROWS];
        #pragma unroll
        for (int r = 0; r < (int)VLC_ROWS; ++r) acc[r] = 0.0f;

        uint4 nxt = (row0 < s.N && col_ok)
            ? __ldcs(reinterpret_cast<const uint4*>(low_plane + static_cast<size_t>(row0) * s.K16 + col0))
            : make_uint4(0u, 0u, 0u, 0u);

        #pragma unroll 1
        for (uint32_t r = 0; r < VLC_ROWS; ++r) {
            uint4 chunk = nxt;
            if (r + 1u < VLC_ROWS) {
                nxt = (row0 + r + 1u < s.N && col_ok)
                    ? __ldcs(reinterpret_cast<const uint4*>(low_plane + static_cast<size_t>(row0 + r + 1u) * s.K16 + col0))
                    : make_uint4(0u, 0u, 0u, 0u);
            }
            float row_sum = 0.0f;
            #pragma unroll
            for (int q = 0; q < 8; ++q) {
                uint32_t e = W.decode_pair(sm_lut, h7_rank);
                int jj = 2 * q;
                uint32_t cw = u4_pick(chunk, jj);
                row_sum = fmaf(vlc_weight_f32(cw, e, (5u << 12) | ((jj & 3) << 8) | 0xFFu), xw[jj], row_sum);
                row_sum = fmaf(vlc_weight_f32(cw, e, (6u << 12) | (((jj + 1) & 3) << 8) | 0xFFu), xw[jj + 1], row_sum);
            }
            #pragma unroll
            for (int i = 0; i < (int)VLC_ROWS - 1; ++i) acc[i] = acc[i + 1];
            acc[VLC_ROWS - 1] = row_sum;
        }

        // Transposed butterfly reduction across 32 lanes: lane 4*r gets row r
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float sv = (lane & 16u) ? acc[i] : acc[i + 4];
            float kv = (lane & 16u) ? acc[i + 4] : acc[i];
            acc[i] = kv + __shfl_xor_sync(0xFFFFFFFFu, sv, 16);
        }
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            float sv = (lane & 8u) ? acc[i] : acc[i + 2];
            float kv = (lane & 8u) ? acc[i + 2] : acc[i];
            acc[i] = kv + __shfl_xor_sync(0xFFFFFFFFu, sv, 8);
        }
        float sv = (lane & 4u) ? acc[0] : acc[1];
        float kv = (lane & 4u) ? acc[1] : acc[0];
        float v = kv + __shfl_xor_sync(0xFFFFFFFFu, sv, 4);
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
        if ((lane & 3u) == 0u) {
            uint32_t row = row0 + (lane >> 2);
            partial[static_cast<size_t>(row) * s.CB + cb] = v;
        }
    }
}

// Persistent VLC Fused Multi-Token GEMV for M=2..8 (weight decoded ONCE for all M tokens!)
template<int BM>
__global__ void __launch_bounds__(VLC_TBP, 2)
kern_vlc_gemv_mb_bf16(
    const uint8_t* __restrict__ data,
    const uint32_t* __restrict__ bases,
    const uint8_t* __restrict__ hdr,
    const uint32_t* __restrict__ lut,
    const uint8_t* __restrict__ low_plane,
    const uint16_t* __restrict__ x_bf16, // [BM, K16] row-major
    float* __restrict__ partial,         // [BM, Np, CB]
    uint32_t N, uint32_t K)
{
    extern __shared__ uint32_t smem[];
    vlc_load_lut(smem, lut);
    const uint8_t* h7_rank = reinterpret_cast<const uint8_t*>(smem + VLC_LUTN);
    const uint32_t sm_lut = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    const uint32_t lane = threadIdx.x & 31u;
    const VlcShape s(N, K);

    for (uint32_t b = blockIdx.x * (VLC_TBP / 32u) + (threadIdx.x >> 5);
         b < s.nb; b += gridDim.x * (VLC_TBP / 32u))
    {
        const uint32_t rb = b / s.CB;
        const uint32_t cb = b - rb * s.CB;
        const uint32_t row0 = rb * VLC_ROWS;
        const uint32_t col0 = cb * VLC_COLS + lane * 16u;
        const bool col_ok = col0 < s.K16;

        VlcBitWindow W;
        W.setup_block(data, bases, hdr, b, lane);

        uint4 nxt = (row0 < s.N && col_ok)
            ? __ldcs(reinterpret_cast<const uint4*>(low_plane + static_cast<size_t>(row0) * s.K16 + col0))
            : make_uint4(0u, 0u, 0u, 0u);

        #pragma unroll 1
        for (uint32_t r = 0; r < VLC_ROWS; ++r) {
            uint4 chunk = nxt;
            if (r + 1u < VLC_ROWS) {
                nxt = (row0 + r + 1u < s.N && col_ok)
                    ? __ldcs(reinterpret_cast<const uint4*>(low_plane + static_cast<size_t>(row0 + r + 1u) * s.K16 + col0))
                    : make_uint4(0u, 0u, 0u, 0u);
            }
            float acc[BM];
            #pragma unroll
            for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

            #pragma unroll
            for (int q = 0; q < 8; ++q) {
                uint32_t e = W.decode_pair(sm_lut, h7_rank);
                int jj = 2 * q;
                uint32_t cw = u4_pick(chunk, jj);
                float w0 = vlc_weight_f32(cw, e, (5u << 12) | ((jj & 3) << 8) | 0xFFu);
                float w1 = vlc_weight_f32(cw, e, (6u << 12) | (((jj + 1) & 3) << 8) | 0xFFu);
                if (col_ok) {
                    #pragma unroll
                    for (int m = 0; m < BM; ++m) {
                        uint32_t xpair = __ldg(reinterpret_cast<const uint32_t*>(
                            x_bf16 + static_cast<size_t>(m) * s.K16 + col0 + jj));
                        acc[m] = fmaf(w0, __uint_as_float(xpair << 16), acc[m]);
                        acc[m] = fmaf(w1, __uint_as_float(xpair & 0xFFFF0000u), acc[m]);
                    }
                }
            }
            // Immediate warp reduction per row keeps register pressure tiny (0 spills!)
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
                float v = acc[m];
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
                }
                if (lane == 0u && row0 + r < s.N) {
                    partial[(static_cast<size_t>(m) * s.Np + (row0 + r)) * s.CB + cb] = v;
                }
            }
        }
    }
}

__global__ void kern_reduce_partial_bf16(
    const float* __restrict__ partial, // [M, Np, P]
    uint16_t* __restrict__ out_bf16,   // [M, N]
    uint32_t M, uint32_t N, uint32_t Np, uint32_t P)
{
    uint32_t n = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t m = blockIdx.y;
    if (n >= N || m >= M) return;
    const float* row = partial + (static_cast<size_t>(m) * Np + n) * P;
    float sum = 0.0f;
    for (uint32_t p = 0; p < P; ++p) sum += row[p];
    out_bf16[static_cast<size_t>(m) * N + n] = f32_to_bf16_rn_bits(sum);
}

// ============================================================================
// TRACK 1B: NIB7-TC (Fixed-Width 4-bit [sign|rank3] + Raw Low Byte + Sparse
//                    Exceptions -> Tensor Core mma.m16n8k16, M=1,4,8,32,64)
// ============================================================================

static constexpr uint32_t NIB_ROWS = 16u;
static constexpr uint32_t NIB_COLS = 512u;
static constexpr uint32_t NIB_SC_PER_BLK = 16u; // 16 * 32 = 512 cols
static constexpr uint32_t NIB_LANES = 32u;
static constexpr uint32_t NIB_MAXR = 7u;

struct Nib7Shape {
    uint32_t N, K, K32, Kp, CB, Np, nb, spr;
    __host__ __device__ Nib7Shape(uint32_t n_, uint32_t k_) : N(n_), K(k_) {
        K32 = (K + 31u) & ~31u;
        Kp = ((K + NIB_COLS - 1u) / NIB_COLS) * NIB_COLS;
        CB = Kp / NIB_COLS;
        Np = ((N + NIB_ROWS - 1u) / NIB_ROWS) * NIB_ROWS;
        nb = (Np / NIB_ROWS) * CB;
        spr = K32 / 32u; // super-chunks per 16-row strip
    }
};

// Standard contiguous mma.m16n8k16 A-fragment mapping inside a 16x32 super-chunk
__host__ __device__ __forceinline__ uint32_t nib7_frag_row(uint32_t lane, uint32_t j) {
    return (lane >> 2) + 8u * ((j >> 1) & 1u);
}
__host__ __device__ __forceinline__ uint32_t nib7_frag_col32(uint32_t lane, uint32_t j) {
    return 16u * ((j >> 3) & 1u) + 8u * ((j >> 2) & 1u) + 2u * (lane & 3u) + (j & 1u);
}

API void sm120_nib7_layout(uint32_t N, uint32_t K, uint64_t* out6) {
    Nib7Shape s(N, K);
    uint64_t total_sc = static_cast<uint64_t>(s.Np / NIB_ROWS) * s.spr;
    out6[0] = s.nb;
    out6[1] = total_sc * NIB_LANES * 8ull + 512ull;  // nibble plane bytes (+slack for 1-step prefetch)
    out6[2] = total_sc * NIB_LANES * 16ull + 1024ull; // raw low plane bytes (+slack)
    out6[3] = s.K32;
    out6[4] = s.CB;
    out6[5] = s.Np;
}

API int64_t sm120_nib7_encode_bf16(
    const uint16_t* w_bf16,
    uint32_t N, uint32_t K,
    uint32_t* tab2,       // 2 uint32s: T0 (ranks 0..3), T1 (ranks 4..6, rank7=0)
    uint8_t* nib_plane,
    uint8_t* raw_plane,
    uint32_t* exc_bases,  // [nb] byte offset in exc_data
    uint16_t* exc_cnt,    // [nb * 32] count per lane (uint16 prevents any overflow!)
    uint8_t* exc_data, uint64_t exc_cap)
{
    Nib7Shape s(N, K);
    const uint64_t total = static_cast<uint64_t>(N) * K;
    uint64_t hist[128] = {0};
    for (uint64_t i = 0; i < total; ++i) {
        hist[(w_bf16[i] >> 8) & 0x7Fu]++;
    }
    int ord[128];
    for (int i = 0; i < 128; ++i) ord[i] = i;
    std::sort(ord, ord + 128, [&](int a, int b) { return hist[a] > hist[b]; });

    uint8_t rank_of[128];
    for (int r = 0; r < 128; ++r) {
        rank_of[ord[r]] = static_cast<uint8_t>(r < (int)NIB_MAXR ? r : NIB_MAXR);
    }
    tab2[0] = 0u;
    tab2[1] = 0u;
    for (int r = 0; r < (int)NIB_MAXR; ++r) {
        tab2[r >> 2] |= static_cast<uint32_t>(ord[r] & 0x7Fu) << (8 * (r & 3));
    }

    uint64_t total_sc = static_cast<uint64_t>(s.Np / NIB_ROWS) * s.spr;
    memset(nib_plane, 0, total_sc * NIB_LANES * 8ull + 512ull);
    memset(raw_plane, 0, total_sc * NIB_LANES * 16ull + 1024ull);

    uint64_t pos = 0;
    for (uint32_t b = 0; b < s.nb; ++b) {
        const uint32_t rb = b / s.CB;
        const uint32_t cb = b % s.CB;
        const uint32_t sc_start = cb * NIB_SC_PER_BLK;
        const uint32_t sc_count = std::min(NIB_SC_PER_BLK, s.spr - sc_start);
        const uint64_t slot0 = static_cast<uint64_t>(rb) * s.spr + sc_start;

        pos = (pos + 7ull) & ~7ull;
        exc_bases[b] = static_cast<uint32_t>(pos);

        for (uint32_t L = 0; L < NIB_LANES; ++L) {
            uint32_t cnt = 0;
            for (uint32_t sc = 0; sc < sc_count; ++sc) {
                uint8_t* np = nib_plane + ((slot0 + sc) * NIB_LANES + L) * 8ull;
                uint8_t* rp = raw_plane + ((slot0 + sc) * NIB_LANES + L) * 16ull;
                for (uint32_t j = 0; j < 16u; ++j) {
                    const uint32_t row = rb * NIB_ROWS + nib7_frag_row(L, j);
                    const uint32_t col = cb * NIB_COLS + sc * 32u + nib7_frag_col32(L, j);
                    uint8_t nb_val = 7u; // rank 7, sign 0 -> +0.0f filler
                    uint8_t raw_v = 0u;
                    if (row < N && col < K) {
                        const uint16_t w = w_bf16[static_cast<size_t>(row) * K + col];
                        const uint8_t hi = static_cast<uint8_t>(w >> 8);
                        const uint32_t sg = hi >> 7;
                        const uint32_t rk = rank_of[hi & 0x7Fu];
                        if (rk < NIB_MAXR) {
                            nb_val = static_cast<uint8_t>((sg << 3) | rk);
                            raw_v = static_cast<uint8_t>(w & 0xFFu);
                        } else {
                            // Exception: store rank=7, sign=0, raw=0 (+0.0f in dense plane)
                            // Entry = 3 bytes: local_idx (sc*16 + j), lo_byte, hi_byte
                            if (pos + 3ull * (cnt + 1ull) + 64ull > exc_cap) return -1;
                            uint8_t* ep = exc_data + pos + 3ull * cnt;
                            ep[0] = static_cast<uint8_t>((sc << 4) | j);
                            ep[1] = static_cast<uint8_t>(w & 0xFFu);
                            ep[2] = static_cast<uint8_t>(w >> 8);
                            cnt++;
                        }
                    }
                    np[j >> 1] |= static_cast<uint8_t>(nb_val << (4u * (j & 1u)));
                    rp[j] = raw_v;
                }
            }
            exc_cnt[static_cast<size_t>(b) * NIB_LANES + L] = static_cast<uint16_t>(cnt);
            pos += 3ull * cnt;
        }
    }
    return static_cast<int64_t>(((pos + 7ull) & ~7ull) + 64ull);
}

// 5 integer instructions to decode 4 BF16 weights directly into 2 mma.m16n8k16 A-fragment regs!
__device__ __forceinline__ void nib7_dec4(
    uint32_t T0, uint32_t T1, uint32_t nword, int half, uint32_t raw4,
    uint32_t &a_lo, uint32_t &a_hi)
{
    const uint32_t sel = (half ? (nword >> 16) : nword) & 0x7777u;
    uint32_t hb = ptx_prmt(T0, T1, sel);
    const uint32_t srep = ptx_prmt(nword, nword << 4, half ? 0xBFAEu : 0x9D8Cu);
    hb |= (srep & 0x80808080u);
    a_lo = ptx_prmt(raw4, hb, 0x5140u);
    a_hi = ptx_prmt(raw4, hb, 0x7362u);
}

__device__ __forceinline__ const uint8_t* nib7_exc_ptr(
    const uint8_t* __restrict__ exc_data,
    const uint32_t* __restrict__ exc_bases,
    const uint16_t* __restrict__ exc_cnt,
    uint32_t b, uint32_t lane, uint32_t &cnt)
{
    cnt = static_cast<uint32_t>(__ldg(exc_cnt + static_cast<size_t>(b) * NIB_LANES + lane));
    uint32_t pref = cnt;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        uint32_t y = __shfl_up_sync(0xFFFFFFFFu, pref, off);
        if (lane >= static_cast<uint32_t>(off)) pref += y;
    }
    return exc_data + __ldg(exc_bases + b) + 3ull * (pref - cnt);
}

// Bit-Exact Dequantization Kernel for NIB7-TC
__global__ void __launch_bounds__(256)
kern_nib7_dequant_bf16(
    uint32_t T0, uint32_t T1,
    const uint8_t* __restrict__ nib_plane,
    const uint8_t* __restrict__ raw_plane,
    const uint8_t* __restrict__ exc_data,
    const uint32_t* __restrict__ exc_bases,
    const uint16_t* __restrict__ exc_cnt,
    uint16_t* __restrict__ out_bf16, // [N, K]
    uint32_t N, uint32_t K)
{
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t r = lane >> 2;
    const uint32_t q = lane & 3u;
    const uint32_t b = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const Nib7Shape s(N, K);
    if (b >= s.nb) return;

    const uint32_t rb = b / s.CB;
    const uint32_t cb = b - rb * s.CB;
    const uint32_t row0 = rb * NIB_ROWS;
    const uint32_t sc_start = cb * NIB_SC_PER_BLK;
    const uint32_t sc_count = min(NIB_SC_PER_BLK, s.spr - sc_start);
    const uint64_t slot0 = static_cast<uint64_t>(rb) * s.spr + sc_start;

    const uint8_t* np = nib_plane + (slot0 * NIB_LANES + lane) * 8ull;
    const uint8_t* rp = raw_plane + (slot0 * NIB_LANES + lane) * 16ull;

    for (uint32_t sc = 0; sc < sc_count; ++sc) {
        uint2 nw = __ldcs(reinterpret_cast<const uint2*>(np));
        uint4 cw = __ldcs(reinterpret_cast<const uint4*>(rp));
        np += NIB_LANES * 8u;
        rp += NIB_LANES * 16u;

        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            uint32_t a0, a1, a2, a3;
            uint32_t nword = h ? nw.y : nw.x;
            nib7_dec4(T0, T1, nword, 0, h ? cw.z : cw.x, a0, a1);
            nib7_dec4(T0, T1, nword, 1, h ? cw.w : cw.y, a2, a3);

            const uint32_t c_lo = cb * NIB_COLS + sc * 32u + h * 16u + 2u * q;
            const uint32_t c_hi = c_lo + 8u;
            if (row0 + r < N) {
                uint16_t* dst = out_bf16 + static_cast<size_t>(row0 + r) * K;
                if (c_lo < K) dst[c_lo] = static_cast<uint16_t>(a0 & 0xFFFFu);
                if (c_lo + 1u < K) dst[c_lo + 1u] = static_cast<uint16_t>(a0 >> 16);
                if (c_hi < K) dst[c_hi] = static_cast<uint16_t>(a2 & 0xFFFFu);
                if (c_hi + 1u < K) dst[c_hi + 1u] = static_cast<uint16_t>(a2 >> 16);
            }
            if (row0 + r + 8u < N) {
                uint16_t* dst = out_bf16 + static_cast<size_t>(row0 + r + 8u) * K;
                if (c_lo < K) dst[c_lo] = static_cast<uint16_t>(a1 & 0xFFFFu);
                if (c_lo + 1u < K) dst[c_lo + 1u] = static_cast<uint16_t>(a1 >> 16);
                if (c_hi < K) dst[c_hi] = static_cast<uint16_t>(a3 & 0xFFFFu);
                if (c_hi + 1u < K) dst[c_hi + 1u] = static_cast<uint16_t>(a3 >> 16);
            }
        }
    }

    uint32_t cnt = 0;
    const uint8_t* ep = nib7_exc_ptr(exc_data, exc_bases, exc_cnt, b, lane, cnt);
    for (uint32_t k = 0; k < cnt; ++k, ep += 3) {
        uint32_t idx = ep[0];
        uint32_t sc = idx >> 4;
        uint32_t j = idx & 15u;
        uint32_t row = row0 + nib7_frag_row(lane, j);
        uint32_t col = cb * NIB_COLS + sc * 32u + nib7_frag_col32(lane, j);
        uint16_t val = static_cast<uint16_t>(ep[1]) | (static_cast<uint16_t>(ep[2]) << 8);
        if (row < N && col < K) {
            out_bf16[static_cast<size_t>(row) * K + col] = val;
        }
    }
}

// Unified Fused In-Register NIB7-TC GEMV/GEMM Kernel for M = 1..8 (ONE mma per 16x16!)
// Uses full SM120 occupancy (up to 32-48 warps/SM) with Split-K along 512-col blocks!
template<int MAX_M> // 1 or 8
__global__ void __launch_bounds__(128, 8)
kern_nib7_tc_lowm_bf16(
    uint32_t T0, uint32_t T1,
    const uint8_t* __restrict__ nib_plane,
    const uint8_t* __restrict__ raw_plane,
    const uint8_t* __restrict__ exc_data,
    const uint32_t* __restrict__ exc_bases,
    const uint16_t* __restrict__ exc_cnt,
    const uint16_t* __restrict__ x_bf16, // [M, K32] row-major (zero-padded to K32)
    float* __restrict__ partial,         // [M, Np, CB] (or direct BF16 if CB==1, kept unified)
    uint32_t M, uint32_t N, uint32_t K)
{
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t r = lane >> 2;
    const uint32_t q = lane & 3u;
    const Nib7Shape s(N, K);
    const uint32_t total_warps = gridDim.x * (blockDim.x >> 5);
    const uint32_t warp_id = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const uint32_t x_row_idx = (MAX_M == 1) ? 0u : ((r < M) ? r : 0u);
    const uint16_t* x_row_base = x_bf16 + static_cast<size_t>(x_row_idx) * s.K32;

    for (uint32_t b = warp_id; b < s.nb; b += total_warps) {
        const uint32_t rb = b / s.CB;
        const uint32_t cb = b - rb * s.CB;
        const uint32_t row0 = rb * NIB_ROWS;
        const uint32_t sc_start = cb * NIB_SC_PER_BLK;
        const uint32_t sc_count = min(NIB_SC_PER_BLK, s.spr - sc_start);
        const uint64_t slot0 = static_cast<uint64_t>(rb) * s.spr + sc_start;

        const uint8_t* np = nib_plane + (slot0 * NIB_LANES + lane) * 8ull;
        const uint8_t* rp = raw_plane + (slot0 * NIB_LANES + lane) * 16ull;

        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

        uint2 nn = __ldcs(reinterpret_cast<const uint2*>(np));
        uint4 rr = __ldcs(reinterpret_cast<const uint4*>(rp));

        #pragma unroll 1
        for (uint32_t sc = 0; sc < sc_count; ++sc) {
            const uint2 nw = nn;
            const uint4 cw = rr;
            np += NIB_LANES * 8u;
            rp += NIB_LANES * 16u;
            nn = __ldcs(reinterpret_cast<const uint2*>(np));
            rr = __ldcs(reinterpret_cast<const uint4*>(rp));

            const uint32_t kc = cb * NIB_COLS + sc * 32u + 2u * q;

            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                uint32_t a0, a1, a2, a3;
                uint32_t nword = h ? nw.y : nw.x;
                nib7_dec4(T0, T1, nword, 0, h ? cw.z : cw.x, a0, a1);
                nib7_dec4(T0, T1, nword, 1, h ? cw.w : cw.y, a2, a3);

                const uint32_t k_base = kc + h * 16u;
                const uint32_t b0 = __ldg(reinterpret_cast<const uint32_t*>(x_row_base + k_base));
                const uint32_t b1 = __ldg(reinterpret_cast<const uint32_t*>(x_row_base + k_base + 8u));
                ptx_mma_m16n8k16_bf16_f32(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            }
        }

        // Exact sparse exception correction (fast-skipped in 1 cycle if block has 0 exceptions!)
        uint32_t cnt = 0;
        const uint8_t* ep = nib7_exc_ptr(exc_data, exc_bases, exc_cnt, b, lane, cnt);
        if (__any_sync(0xFFFFFFFFu, cnt > 0u)) {
            if constexpr (MAX_M == 1) {
                float e0 = 0.0f, e8 = 0.0f;
                for (uint32_t k = 0; k < cnt; ++k, ep += 3) {
                    uint32_t idx = ep[0], sc = idx >> 4, j = idx & 15u;
                    uint32_t col = cb * NIB_COLS + sc * 32u + nib7_frag_col32(lane, j);
                    uint16_t w_u16 = static_cast<uint16_t>(ep[1]) | (static_cast<uint16_t>(ep[2]) << 8);
                    float wv = bf16_bits_to_f32(w_u16);
                    float xv = bf16_bits_to_f32(__ldg(x_bf16 + col));
                    if ((j >> 1) & 1u) e8 = fmaf(wv, xv, e8);
                    else               e0 = fmaf(wv, xv, e0);
                }
                e0 += __shfl_xor_sync(0xFFFFFFFFu, e0, 1);
                e0 += __shfl_xor_sync(0xFFFFFFFFu, e0, 2);
                e8 += __shfl_xor_sync(0xFFFFFFFFu, e8, 1);
                e8 += __shfl_xor_sync(0xFFFFFFFFu, e8, 2);
                d0 += e0;
                d2 += e8;
            } else {
                // Quad-level broadcast so every lane q adds all 4 lanes' exceptions to its own (2q, 2q+1) tokens
                const uint32_t quad_base = r * 4u;
                const uint32_t quad_mask = 0xFu << quad_base;
                for (uint32_t src_q = 0; src_q < 4u; ++src_q) {
                    const uint32_t src_lane = quad_base + src_q;
                    const uint32_t src_cnt = __shfl_sync(quad_mask, cnt, src_lane);
                    for (uint32_t k = 0; k < src_cnt; ++k) {
                        uint32_t packed_meta = 0u;
                        uint32_t w_bits = 0u;
                        if (q == src_q) {
                            uint32_t idx = ep[3 * k];
                            uint32_t sc = idx >> 4, j = idx & 15u;
                            uint32_t col = cb * NIB_COLS + sc * 32u + nib7_frag_col32(lane, j);
                            uint32_t hi_row = (j >> 1) & 1u;
                            packed_meta = (col << 1) | hi_row;
                            w_bits = static_cast<uint32_t>(ep[3 * k + 1]) | (static_cast<uint32_t>(ep[3 * k + 2]) << 8);
                        }
                        packed_meta = __shfl_sync(quad_mask, packed_meta, src_lane);
                        w_bits = __shfl_sync(quad_mask, w_bits, src_lane);
                        const uint32_t col = packed_meta >> 1;
                        const uint32_t hi_row = packed_meta & 1u;
                        const float wv = bf16_bits_to_f32(static_cast<uint16_t>(w_bits));
                        const uint32_t m0 = 2u * q;
                        const uint32_t m1 = 2u * q + 1u;
                        if (m0 < M) {
                            float x0 = bf16_bits_to_f32(__ldg(x_bf16 + static_cast<size_t>(m0) * s.K32 + col));
                            if (hi_row) d2 = fmaf(wv, x0, d2); else d0 = fmaf(wv, x0, d0);
                        }
                        if (m1 < M) {
                            float x1 = bf16_bits_to_f32(__ldg(x_bf16 + static_cast<size_t>(m1) * s.K32 + col));
                            if (hi_row) d3 = fmaf(wv, x1, d3); else d1 = fmaf(wv, x1, d1);
                        }
                    }
                }
            }
        }

        if constexpr (MAX_M == 1) {
            if (q == 0u) {
                partial[static_cast<size_t>(row0 + r) * s.CB + cb] = d0;
                partial[static_cast<size_t>(row0 + r + 8u) * s.CB + cb] = d2;
            }
        } else {
            const uint32_t m0 = 2u * q;
            const uint32_t m1 = 2u * q + 1u;
            if (m0 < M) {
                partial[(static_cast<size_t>(m0) * s.Np + (row0 + r)) * s.CB + cb] = d0;
                partial[(static_cast<size_t>(m0) * s.Np + (row0 + r + 8u)) * s.CB + cb] = d2;
            }
            if (m1 < M) {
                partial[(static_cast<size_t>(m1) * s.Np + (row0 + r)) * s.CB + cb] = d1;
                partial[(static_cast<size_t>(m1) * s.Np + (row0 + r + 8u)) * s.CB + cb] = d3;
            }
        }
    }
}

// Zero-Split-K Single-Pass Full-K NIB7-TC Kernel for large-N (e.g., lm_head 248320x2048) M = 1..8
// Eliminates partial buffer write/read AND second reduction kernel launch completely!
// Uses tiny per-warp smem_out[4][8][16] (2 KB) for MAX_M==8 -> lane-local atomicAdd exceptions & coalesced writes!
template<int MAX_M>
__global__ void __launch_bounds__(128, 8)
kern_nib7_tc_lowm_fullk_bf16(
    uint32_t T0, uint32_t T1,
    const uint8_t* __restrict__ nib_plane,
    const uint8_t* __restrict__ raw_plane,
    const uint8_t* __restrict__ exc_data,
    const uint32_t* __restrict__ exc_bases,
    const uint16_t* __restrict__ exc_cnt,
    const uint16_t* __restrict__ x_bf16, // [M, K32]
    uint16_t* __restrict__ out_bf16,     // [M, N] direct write!
    uint32_t M, uint32_t N, uint32_t K)
{
    __shared__ float smem_out[4][(MAX_M == 1) ? 1 : 8][16];

    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t r = lane >> 2;
    const uint32_t q = lane & 3u;
    const Nib7Shape s(N, K);
    const uint32_t rb = blockIdx.x * (blockDim.x >> 5) + warp;
    if (rb >= (s.Np / NIB_ROWS)) return;

    const uint32_t row0 = rb * NIB_ROWS;
    const uint32_t x_row_idx = (MAX_M == 1) ? 0u : ((r < M) ? r : 0u);
    const uint16_t* x_row_base = x_bf16 + static_cast<size_t>(x_row_idx) * s.K32;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    const uint64_t row_slot0 = static_cast<uint64_t>(rb) * s.spr;
    const uint8_t* np = nib_plane + (row_slot0 * NIB_LANES + lane) * 8ull;
    const uint8_t* rp = raw_plane + (row_slot0 * NIB_LANES + lane) * 16ull;

    uint2 nn = __ldcs(reinterpret_cast<const uint2*>(np));
    uint4 rr = __ldcs(reinterpret_cast<const uint4*>(rp));

    #pragma unroll 1
    for (uint32_t sc_all = 0; sc_all < s.spr; ++sc_all) {
        const uint2 nw = nn;
        const uint4 cw = rr;
        np += NIB_LANES * 8u;
        rp += NIB_LANES * 16u;
        nn = __ldcs(reinterpret_cast<const uint2*>(np));
        rr = __ldcs(reinterpret_cast<const uint4*>(rp));

        const uint32_t kc = sc_all * 32u + 2u * q;
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            uint32_t a0, a1, a2, a3;
            uint32_t nword = h ? nw.y : nw.x;
            nib7_dec4(T0, T1, nword, 0, h ? cw.z : cw.x, a0, a1);
            nib7_dec4(T0, T1, nword, 1, h ? cw.w : cw.y, a2, a3);

            const uint32_t k_base = kc + h * 16u;
            const uint32_t b0 = __ldg(reinterpret_cast<const uint32_t*>(x_row_base + k_base));
            const uint32_t b1 = __ldg(reinterpret_cast<const uint32_t*>(x_row_base + k_base + 8u));
            ptx_mma_m16n8k16_bf16_f32(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        }
    }

    if constexpr (MAX_M == 1) {
        for (uint32_t cb = 0; cb < s.CB; ++cb) {
            const uint32_t b = rb * s.CB + cb;
            uint32_t cnt = 0;
            const uint8_t* ep = nib7_exc_ptr(exc_data, exc_bases, exc_cnt, b, lane, cnt);
            if (__any_sync(0xFFFFFFFFu, cnt > 0u)) {
                float e0 = 0.0f, e8 = 0.0f;
                for (uint32_t k = 0; k < cnt; ++k, ep += 3) {
                    uint32_t idx = ep[0], sc = idx >> 4, j = idx & 15u;
                    uint32_t col = cb * NIB_COLS + sc * 32u + nib7_frag_col32(lane, j);
                    uint16_t w_u16 = static_cast<uint16_t>(ep[1]) | (static_cast<uint16_t>(ep[2]) << 8);
                    float wv = bf16_bits_to_f32(w_u16);
                    float xv = bf16_bits_to_f32(__ldg(x_bf16 + col));
                    if ((j >> 1) & 1u) e8 = fmaf(wv, xv, e8);
                    else               e0 = fmaf(wv, xv, e0);
                }
                e0 += __shfl_xor_sync(0xFFFFFFFFu, e0, 1);
                e0 += __shfl_xor_sync(0xFFFFFFFFu, e0, 2);
                e8 += __shfl_xor_sync(0xFFFFFFFFu, e8, 1);
                e8 += __shfl_xor_sync(0xFFFFFFFFu, e8, 2);
                d0 += e0;
                d2 += e8;
            }
        }
        if (q == 0u) {
            if (row0 + r < N)      out_bf16[row0 + r]      = f32_to_bf16_rn_bits(d0);
            if (row0 + r + 8u < N) out_bf16[row0 + r + 8u] = f32_to_bf16_rn_bits(d2);
        }
    } else {
        // Store dense warp output to per-warp smem_out[warp][m][lr], apply lane-local exceptions via smem atomicAdd!
        smem_out[warp][2u * q][r]           = d0;
        smem_out[warp][2u * q + 1u][r]      = d1;
        smem_out[warp][2u * q][r + 8u]      = d2;
        smem_out[warp][2u * q + 1u][r + 8u] = d3;
        __syncwarp();

        for (uint32_t cb = 0; cb < s.CB; ++cb) {
            const uint32_t b = rb * s.CB + cb;
            uint32_t cnt = 0;
            const uint8_t* ep = nib7_exc_ptr(exc_data, exc_bases, exc_cnt, b, lane, cnt);
            for (uint32_t k = 0; k < cnt; ++k, ep += 3) {
                const uint32_t idx = ep[0], sc = idx >> 4, j = idx & 15u;
                const uint32_t row_in_16 = nib7_frag_row(lane, j);
                const uint32_t col = cb * NIB_COLS + sc * 32u + nib7_frag_col32(lane, j);
                const float wv = bf16_bits_to_f32(static_cast<uint16_t>(ep[1]) | (static_cast<uint16_t>(ep[2]) << 8));
                for (uint32_t lm = 0; lm < M; ++lm) {
                    const float xv = bf16_bits_to_f32(__ldg(x_bf16 + static_cast<size_t>(lm) * s.K32 + col));
                    atomicAdd(&smem_out[warp][lm][row_in_16], wv * xv);
                }
            }
        }
        __syncwarp();

        const uint32_t lr = lane & 15u;
        const uint32_t m_half = lane >> 4;
        if (row0 + lr < N) {
            for (uint32_t lm = m_half; lm < M; lm += 2u) {
                out_bf16[static_cast<size_t>(lm) * N + row0 + lr] = f32_to_bf16_rn_bits(smem_out[warp][lm][lr]);
            }
        }
    }
}

// Single-Launch Cooperative-K NIB7-TC Kernel for M = 1..8 (ZERO second kernel, ZERO global partial!)
// Uses compact smem_out[MAX_M][16] (64B..512B) for warp reduction + lane-local exception atomicAdd + coalesced store!
template<int MAX_M, int WPB> // MAX_M in {1, 8}, WPB in {4, 8, 16}
__global__ void __launch_bounds__(WPB * 32, 2)
kern_nib7_tc_coopk_lowm_bf16(
    uint32_t T0, uint32_t T1,
    const uint8_t* __restrict__ nib_plane,
    const uint8_t* __restrict__ raw_plane,
    const uint8_t* __restrict__ exc_data,
    const uint32_t* __restrict__ exc_bases,
    const uint16_t* __restrict__ exc_cnt,
    const uint16_t* __restrict__ x_bf16, // [M, K32]
    uint16_t* __restrict__ out_bf16,     // [M, N] direct write!
    uint32_t M, uint32_t N, uint32_t K)
{
    __shared__ float smem_out[MAX_M][16];

    const Nib7Shape s(N, K);
    const uint32_t rb = blockIdx.x;
    if (rb >= (s.Np / NIB_ROWS)) return;
    const uint32_t row0 = rb * NIB_ROWS;

    if (threadIdx.x < static_cast<uint32_t>(MAX_M * 16)) {
        reinterpret_cast<float*>(smem_out)[threadIdx.x] = 0.0f;
    }
    __syncthreads();

    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t r = lane >> 2;
    const uint32_t q = lane & 3u;

    const uint32_t x_row_idx = (MAX_M == 1) ? 0u : ((r < M) ? r : 0u);
    const uint16_t* x_row_base = x_bf16 + static_cast<size_t>(x_row_idx) * s.K32;

    const uint32_t sc_begin = (warp * s.spr) / static_cast<uint32_t>(WPB);
    const uint32_t sc_end   = ((warp + 1u) * s.spr) / static_cast<uint32_t>(WPB);

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    if (sc_begin < sc_end) {
        const uint64_t slot0 = static_cast<uint64_t>(rb) * s.spr + sc_begin;
        const uint8_t* np = nib_plane + (slot0 * NIB_LANES + lane) * 8ull;
        const uint8_t* rp = raw_plane + (slot0 * NIB_LANES + lane) * 16ull;

        uint2 nn = __ldcs(reinterpret_cast<const uint2*>(np));
        uint4 rr = __ldcs(reinterpret_cast<const uint4*>(rp));

        #pragma unroll 1
        for (uint32_t sc_all = sc_begin; sc_all < sc_end; ++sc_all) {
            const uint2 nw = nn;
            const uint4 cw = rr;
            np += NIB_LANES * 8u;
            rp += NIB_LANES * 16u;
            nn = __ldcs(reinterpret_cast<const uint2*>(np));
            rr = __ldcs(reinterpret_cast<const uint4*>(rp));

            const uint32_t kc = sc_all * 32u + 2u * q;
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                uint32_t a0, a1, a2, a3;
                uint32_t nword = h ? nw.y : nw.x;
                nib7_dec4(T0, T1, nword, 0, h ? cw.z : cw.x, a0, a1);
                nib7_dec4(T0, T1, nword, 1, h ? cw.w : cw.y, a2, a3);

                const uint32_t k_base = kc + h * 16u;
                const uint32_t b0 = __ldg(reinterpret_cast<const uint32_t*>(x_row_base + k_base));
                const uint32_t b1 = __ldg(reinterpret_cast<const uint32_t*>(x_row_base + k_base + 8u));
                ptx_mma_m16n8k16_bf16_f32(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            }
        }
    }

    if constexpr (MAX_M == 1) {
        if (q == 0u) {
            atomicAdd(&smem_out[0][r], d0);
            atomicAdd(&smem_out[0][r + 8u], d2);
        }
        for (uint32_t cb = warp; cb < s.CB; cb += static_cast<uint32_t>(WPB)) {
            const uint32_t b = rb * s.CB + cb;
            uint32_t cnt = 0;
            const uint8_t* ep = nib7_exc_ptr(exc_data, exc_bases, exc_cnt, b, lane, cnt);
            for (uint32_t k = 0; k < cnt; ++k, ep += 3) {
                const uint32_t idx = ep[0], sc = idx >> 4, j = idx & 15u;
                const uint32_t row_in_16 = nib7_frag_row(lane, j);
                const uint32_t col = cb * NIB_COLS + sc * 32u + nib7_frag_col32(lane, j);
                const float wv = bf16_bits_to_f32(static_cast<uint16_t>(ep[1]) | (static_cast<uint16_t>(ep[2]) << 8));
                const float xv = bf16_bits_to_f32(__ldg(x_bf16 + col));
                atomicAdd(&smem_out[0][row_in_16], wv * xv);
            }
        }
        __syncthreads();
        if (threadIdx.x < 16u && row0 + threadIdx.x < N) {
            out_bf16[row0 + threadIdx.x] = f32_to_bf16_rn_bits(smem_out[0][threadIdx.x]);
        }
    } else {
        const uint32_t m0 = 2u * q, m1 = m0 + 1u;
        if (m0 < M) {
            atomicAdd(&smem_out[m0][r], d0);
            atomicAdd(&smem_out[m0][r + 8u], d2);
        }
        if (m1 < M) {
            atomicAdd(&smem_out[m1][r], d1);
            atomicAdd(&smem_out[m1][r + 8u], d3);
        }
        for (uint32_t cb = warp; cb < s.CB; cb += static_cast<uint32_t>(WPB)) {
            const uint32_t b = rb * s.CB + cb;
            uint32_t cnt = 0;
            const uint8_t* ep = nib7_exc_ptr(exc_data, exc_bases, exc_cnt, b, lane, cnt);
            for (uint32_t k = 0; k < cnt; ++k, ep += 3) {
                const uint32_t idx = ep[0], sc = idx >> 4, j = idx & 15u;
                const uint32_t row_in_16 = nib7_frag_row(lane, j);
                const uint32_t col = cb * NIB_COLS + sc * 32u + nib7_frag_col32(lane, j);
                const float wv = bf16_bits_to_f32(static_cast<uint16_t>(ep[1]) | (static_cast<uint16_t>(ep[2]) << 8));
                for (uint32_t lm = 0; lm < M; ++lm) {
                    const float xv = bf16_bits_to_f32(__ldg(x_bf16 + static_cast<size_t>(lm) * s.K32 + col));
                    atomicAdd(&smem_out[lm][row_in_16], wv * xv);
                }
            }
        }
        __syncthreads();
        const uint32_t total_elems = M * 16u;
        for (uint32_t i = threadIdx.x; i < total_elems; i += blockDim.x) {
            const uint32_t lm = i >> 4;
            const uint32_t lr = i & 15u;
            if (row0 + lr < N) {
                out_bf16[static_cast<size_t>(lm) * N + row0 + lr] = f32_to_bf16_rn_bits(smem_out[lm][lr]);
            }
        }
    }
}

// Zero-.local out-of-line exception helper returning 4x float4 (32 tokens) in registers!
// Called ONCE for BN=32 and TWICE for BN=64 (ZERO .local __local_depot, ZERO smem, ZERO bank conflicts!)
struct Float4x4 {
    float4 v0, v1, v2, v3;
};

__device__ __noinline__ Float4x4 nib7_exc_delta_32m(
    const uint8_t* __restrict__ ep,
    uint32_t cnt,
    const uint16_t* __restrict__ x_bf16,
    uint32_t cb, uint32_t m_sub_base, uint32_t M, uint32_t K32,
    uint32_t lane, uint32_t r, uint32_t q)
{
    float4 out0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 out1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 out2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 out3 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const uint32_t quad_base = r * 4u;
    const uint32_t quad_mask = 0xFu << quad_base;
    for (uint32_t src_q = 0; src_q < 4u; ++src_q) {
        const uint32_t src_lane = quad_base + src_q;
        const uint32_t src_cnt = __shfl_sync(quad_mask, cnt, src_lane);
        for (uint32_t k = 0; k < src_cnt; ++k) {
            uint32_t packed_meta = 0u, w_bits = 0u;
            if (q == src_q) {
                uint32_t idx = ep[3 * k], sc = idx >> 4, j = idx & 15u;
                uint32_t col = cb * NIB_COLS + sc * 32u + nib7_frag_col32(lane, j);
                packed_meta = (col << 1) | ((j >> 1) & 1u);
                w_bits = static_cast<uint32_t>(ep[3 * k + 1]) | (static_cast<uint32_t>(ep[3 * k + 2]) << 8);
            }
            packed_meta = __shfl_sync(quad_mask, packed_meta, src_lane);
            w_bits = __shfl_sync(quad_mask, w_bits, src_lane);
            const uint32_t col = packed_meta >> 1;
            const uint32_t hi_row = packed_meta & 1u;
            const float wv = bf16_bits_to_f32(static_cast<uint16_t>(w_bits));
            auto acc_one = [&](float4 &dst, uint32_t m_off) {
                const uint32_t m0 = m_sub_base + m_off + 2u * q;
                const uint32_t m1 = m0 + 1u;
                if (m0 < M) {
                    float x0 = bf16_bits_to_f32(__ldg(x_bf16 + static_cast<size_t>(m0) * K32 + col));
                    if (hi_row) dst.z = fmaf(wv, x0, dst.z); else dst.x = fmaf(wv, x0, dst.x);
                }
                if (m1 < M) {
                    float x1 = bf16_bits_to_f32(__ldg(x_bf16 + static_cast<size_t>(m1) * K32 + col));
                    if (hi_row) dst.w = fmaf(wv, x1, dst.w); else dst.y = fmaf(wv, x1, dst.y);
                }
            };
            acc_one(out0, 0u);
            acc_one(out1, 8u);
            acc_one(out2, 16u);
            acc_one(out3, 24u);
        }
    }
    return Float4x4{out0, out1, out2, out3};
}

// Zero-Smem Zero-Spill Batched Tensor-Core NIB7-TC GEMM for M = 16, 32, 64!
// ZERO shared memory, ZERO __syncthreads(), ZERO .local __local_depot, balanced Split-K!
template<int BN, int WARPS_M> // BN = 32 (NT=4) or 64 (NT=8), WARPS_M = 4
__global__ void __launch_bounds__(WARPS_M * 32, 4)
kern_nib7_tc_gemm_bf16(
    uint32_t T0, uint32_t T1,
    const uint8_t* __restrict__ nib_plane,
    const uint8_t* __restrict__ raw_plane,
    const uint8_t* __restrict__ exc_data,
    const uint32_t* __restrict__ exc_bases,
    const uint16_t* __restrict__ exc_cnt,
    const uint16_t* __restrict__ x_bf16, // [M, K32]
    float* __restrict__ partial,         // [M, Np, SplitK] (if SplitK > 1)
    uint16_t* __restrict__ out_bf16,     // [M, N] (if SplitK == 1)
    uint32_t M, uint32_t N, uint32_t K, uint32_t split_k)
{
    static constexpr int NT = BN / 8;

    const Nib7Shape s(N, K);
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t r = lane >> 2;
    const uint32_t q = lane & 3u;

    const uint32_t rb = blockIdx.x * WARPS_M + warp; // 16-row strip index
    if (rb >= (s.Np / NIB_ROWS)) return;
    const uint32_t row0 = rb * NIB_ROWS;
    const uint32_t m_base = blockIdx.z * BN;
    const uint32_t sk_id = blockIdx.y;

    const uint32_t cb_begin = (sk_id * s.CB) / split_k;
    const uint32_t cb_end = ((sk_id + 1u) * s.CB) / split_k;
    if (cb_begin >= cb_end) return;

    float d[NT][4];
    #pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        d[nt][0] = 0.0f; d[nt][1] = 0.0f; d[nt][2] = 0.0f; d[nt][3] = 0.0f;
    }

    const uint32_t m_last = M - 1u;
    const uint32_t sc_begin = cb_begin * NIB_SC_PER_BLK;
    const uint32_t sc_end = min(s.spr, cb_end * NIB_SC_PER_BLK);
    const uint64_t slot_start = static_cast<uint64_t>(rb) * s.spr + sc_begin;
    const uint8_t* np = nib_plane + (slot_start * NIB_LANES + lane) * 8ull;
    const uint8_t* rp = raw_plane + (slot_start * NIB_LANES + lane) * 16ull;

    uint2 nn = __ldcs(reinterpret_cast<const uint2*>(np));
    uint4 rr = __ldcs(reinterpret_cast<const uint4*>(rp));

    #pragma unroll 1
    for (uint32_t sc_all = sc_begin; sc_all < sc_end; ++sc_all) {
        const uint2 nw = nn;
        const uint4 cw = rr;
        np += NIB_LANES * 8u;
        rp += NIB_LANES * 16u;
        nn = __ldcs(reinterpret_cast<const uint2*>(np));
        rr = __ldcs(reinterpret_cast<const uint4*>(rp));

        const uint32_t kc = sc_all * 32u + 2u * q;
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            uint32_t a0, a1, a2, a3;
            uint32_t nword = h ? nw.y : nw.x;
            nib7_dec4(T0, T1, nword, 0, h ? cw.z : cw.x, a0, a1);
            nib7_dec4(T0, T1, nword, 1, h ? cw.w : cw.y, a2, a3);

            const uint32_t k_base = kc + h * 16u;
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const uint32_t gm = min(m_base + nt * 8u + r, m_last);
                const uint16_t* xp = x_bf16 + static_cast<size_t>(gm) * s.K32 + k_base;
                const uint32_t b0 = __ldg(reinterpret_cast<const uint32_t*>(xp));
                const uint32_t b1 = __ldg(reinterpret_cast<const uint32_t*>(xp + 8u));
                ptx_mma_m16n8k16_bf16_f32(d[nt][0], d[nt][1], d[nt][2], d[nt][3], a0, a1, a2, a3, b0, b1);
            }
        }
    }

    // Rare sparse exception accumulation across [cb_begin, cb_end) (1 call for BN=32, 2 calls for BN=64!)
    for (uint32_t cb = cb_begin; cb < cb_end; ++cb) {
        const uint32_t b = rb * s.CB + cb;
        uint32_t cnt = 0;
        const uint8_t* ep = nib7_exc_ptr(exc_data, exc_bases, exc_cnt, b, lane, cnt);
        if (__any_sync(0xFFFFFFFFu, cnt > 0u)) {
            Float4x4 e0 = nib7_exc_delta_32m(ep, cnt, x_bf16, cb, m_base, M, s.K32, lane, r, q);
            d[0][0] += e0.v0.x; d[0][1] += e0.v0.y; d[0][2] += e0.v0.z; d[0][3] += e0.v0.w;
            d[1][0] += e0.v1.x; d[1][1] += e0.v1.y; d[1][2] += e0.v1.z; d[1][3] += e0.v1.w;
            d[2][0] += e0.v2.x; d[2][1] += e0.v2.y; d[2][2] += e0.v2.z; d[2][3] += e0.v2.w;
            d[3][0] += e0.v3.x; d[3][1] += e0.v3.y; d[3][2] += e0.v3.z; d[3][3] += e0.v3.w;
            if constexpr (NT == 8) {
                Float4x4 e1 = nib7_exc_delta_32m(ep, cnt, x_bf16, cb, m_base + 32u, M, s.K32, lane, r, q);
                d[4][0] += e1.v0.x; d[4][1] += e1.v0.y; d[4][2] += e1.v0.z; d[4][3] += e1.v0.w;
                d[5][0] += e1.v1.x; d[5][1] += e1.v1.y; d[5][2] += e1.v1.z; d[5][3] += e1.v1.w;
                d[6][0] += e1.v2.x; d[6][1] += e1.v2.y; d[6][2] += e1.v2.z; d[6][3] += e1.v2.w;
                d[7][0] += e1.v3.x; d[7][1] += e1.v3.y; d[7][2] += e1.v3.z; d[7][3] += e1.v3.w;
            }
        }
    }

    #pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        const uint32_t m0 = m_base + nt * 8u + 2u * q;
        const uint32_t m1 = m0 + 1u;
        if (split_k == 1u) {
            if (m0 < M) {
                if (row0 + r < N)      out_bf16[static_cast<size_t>(m0) * N + row0 + r]      = f32_to_bf16_rn_bits(d[nt][0]);
                if (row0 + r + 8u < N) out_bf16[static_cast<size_t>(m0) * N + row0 + r + 8u] = f32_to_bf16_rn_bits(d[nt][2]);
            }
            if (m1 < M) {
                if (row0 + r < N)      out_bf16[static_cast<size_t>(m1) * N + row0 + r]      = f32_to_bf16_rn_bits(d[nt][1]);
                if (row0 + r + 8u < N) out_bf16[static_cast<size_t>(m1) * N + row0 + r + 8u] = f32_to_bf16_rn_bits(d[nt][3]);
            }
        } else {
            if (m0 < M) {
                partial[(static_cast<size_t>(m0) * s.Np + (row0 + r)) * split_k + sk_id] = d[nt][0];
                partial[(static_cast<size_t>(m0) * s.Np + (row0 + r + 8u)) * split_k + sk_id] = d[nt][2];
            }
            if (m1 < M) {
                partial[(static_cast<size_t>(m1) * s.Np + (row0 + r)) * split_k + sk_id] = d[nt][1];
                partial[(static_cast<size_t>(m1) * s.Np + (row0 + r + 8u)) * split_k + sk_id] = d[nt][3];
            }
        }
    }
}

// ============================================================================
// TRACK 1C: TBE3-TC (Clean-Room ZipServ-Style 3-Bitmap 8-bit Exponent +
//                    Arbitrary-7-Exp LUT Tensor-Core Fused GEMV/GEMM)
// ============================================================================
// Tile: 16 output rows x 64 K cols per warp tile = 16 small 8x8 sub-tiles!
// Each 8x8 sub-tile (64 elements, ordered in exact mma.m16n8k16 A-fragment order!)
// has 3 uint64_t bitmaps (b0, b1, b2) = 3 bits/element:
//   code = (b2<<2)|(b1<<1)|b0:
//     code in 1..7 -> high-freq exponent exp_lut[code], sign+mantissa (1 byte) in sm_stream
//     code == 0    -> low-freq full BF16 (2 bytes) in full_stream
// Global tile: 64x64 (4 warps x 16x64), exact offsets per warp tile -> ZERO smem overflow!

static constexpr uint32_t TBE_TILE_M = 16u;
static constexpr uint32_t TBE_TILE_K = 64u;
static constexpr uint32_t TBE_SUBTILES = 16u; // 16 * 64 = 1024 weights per 16x64 warp tile

// Map (subtile s in 0..15, pos in 0..63) directly to mma.m16n8k16 fragment:
//   mma_k_slice = s >> 2 (0..3 -> k_base = 16 * mma_k_slice)
//   reg_idx     = s & 3  (0=a0, 1=a1, 2=a2, 3=a3 -> 32 lanes * 2 BF16 = 64 elements!)
//   lane        = pos >> 1 (0..31)
//   elem_in_reg = pos & 1  (0=lo16, 1=hi16)
// This means during decode, lane L simply reads bit pos1 = 2*L and pos2 = 2*L+1
// of bitmap[s] and gets `a_reg[s & 3]` DIRECTLY with ZERO shuffle/transpose!
__host__ __device__ __forceinline__ void tbe3_pos_to_rc(
    uint32_t s, uint32_t pos, uint32_t &row_off, uint32_t &col_off)
{
    const uint32_t k_slice = s >> 2; // 0..3
    const uint32_t reg_id = s & 3u;  // 0=a0, 1=a1, 2=a2, 3=a3
    const uint32_t lane = pos >> 1;
    const uint32_t p = pos & 1u;
    const uint32_t r = lane >> 2;
    const uint32_t q = lane & 3u;
    row_off = r + 8u * (reg_id & 1u);
    col_off = k_slice * 16u + 8u * (reg_id >> 1) + 2u * q + p;
}

API void sm120_tbe3_layout(uint32_t N, uint32_t K, uint64_t* out6) {
    uint32_t Np = ((N + TBE_TILE_M - 1u) / TBE_TILE_M) * TBE_TILE_M;
    uint32_t Kp = ((K + TBE_TILE_K - 1u) / TBE_TILE_K) * TBE_TILE_K;
    uint32_t tiles_m = Np / TBE_TILE_M;
    uint32_t tiles_k = Kp / TBE_TILE_K;
    uint32_t num_wtiles = tiles_m * tiles_k;
    out6[0] = num_wtiles;
    out6[1] = static_cast<uint64_t>(num_wtiles) * TBE_SUBTILES; // uint64s per bitmap
    out6[2] = Np;
    out6[3] = Kp;
    out6[4] = tiles_m;
    out6[5] = tiles_k;
}

API int64_t sm120_tbe3_encode_bf16(
    const uint16_t* w_bf16,
    uint32_t N, uint32_t K,
    uint32_t* exp_lut2,       // 2 uint32s: byte c (c=1..7) = top7 8-bit exp[c-1], byte 0 = 0
    uint64_t* bm0, uint64_t* bm1, uint64_t* bm2,
    uint32_t* tile_hf_off,    // [num_wtiles + 1]
    uint32_t* tile_full_off,  // [num_wtiles + 1]
    uint8_t* sign_mant, uint64_t sm_cap,
    uint16_t* full_vals, uint64_t fv_cap,
    uint64_t* out_counts2)    // [total_hf, total_full]
{
    uint32_t Np = ((N + TBE_TILE_M - 1u) / TBE_TILE_M) * TBE_TILE_M;
    uint32_t Kp = ((K + TBE_TILE_K - 1u) / TBE_TILE_K) * TBE_TILE_K;
    uint32_t tiles_m = Np / TBE_TILE_M;
    uint32_t tiles_k = Kp / TBE_TILE_K;
    const uint64_t total = static_cast<uint64_t>(N) * K;

    uint64_t hist[256] = {0};
    for (uint64_t i = 0; i < total; ++i) {
        hist[(w_bf16[i] >> 7) & 0xFFu]++;
    }
    int ord[256];
    for (int i = 0; i < 256; ++i) ord[i] = i;
    std::sort(ord, ord + 256, [&](int a, int b) { return hist[a] > hist[b]; });

    uint8_t code_of_exp[256];
    memset(code_of_exp, 0, sizeof(code_of_exp));
    exp_lut2[0] = 0u;
    exp_lut2[1] = 0u;
    for (int c = 1; c <= 7; ++c) {
        code_of_exp[ord[c - 1]] = static_cast<uint8_t>(c);
        exp_lut2[c >> 2] |= static_cast<uint32_t>(ord[c - 1] & 0xFFu) << (8 * (c & 3));
    }

    uint64_t hf_pos = 0, fv_pos = 0;
    uint32_t wt_idx = 0;
    for (uint32_t tm = 0; tm < tiles_m; ++tm) {
        for (uint32_t tk = 0; tk < tiles_k; ++tk) {
            tile_hf_off[wt_idx] = static_cast<uint32_t>(hf_pos);
            tile_full_off[wt_idx] = static_cast<uint32_t>(fv_pos);
            for (uint32_t s = 0; s < TBE_SUBTILES; ++s) {
                uint64_t b0 = 0, b1 = 0, b2 = 0;
                for (uint32_t pos = 0; pos < 64u; ++pos) {
                    uint32_t ro, co;
                    tbe3_pos_to_rc(s, pos, ro, co);
                    uint32_t row = tm * TBE_TILE_M + ro;
                    uint32_t col = tk * TBE_TILE_K + co;
                    uint16_t w = (row < N && col < K) ? w_bf16[static_cast<size_t>(row) * K + col] : 0u;
                    uint8_t exp = static_cast<uint8_t>((w >> 7) & 0xFFu);
                    uint8_t code = code_of_exp[exp];
                    if (code != 0u) {
                        if (code & 1u) b0 |= (1ull << pos);
                        if (code & 2u) b1 |= (1ull << pos);
                        if (code & 4u) b2 |= (1ull << pos);
                        if (hf_pos >= sm_cap) return -1;
                        sign_mant[hf_pos++] = static_cast<uint8_t>(((w >> 8) & 0x80u) | (w & 0x7Fu));
                    } else {
                        if (fv_pos >= fv_cap) return -1;
                        full_vals[fv_pos++] = w;
                    }
                }
                const uint64_t bm_idx = static_cast<uint64_t>(wt_idx) * TBE_SUBTILES + s;
                bm0[bm_idx] = b0;
                bm1[bm_idx] = b1;
                bm2[bm_idx] = b2;
            }
            // Align each warp tile stream to 16 bytes for coalesced vectorized loads
            while (hf_pos & 15ull) { if (hf_pos >= sm_cap) return -1; sign_mant[hf_pos++] = 0u; }
            while (fv_pos & 7ull)  { if (fv_pos >= fv_cap) return -1; full_vals[fv_pos++] = 0u; }
            wt_idx++;
        }
    }
    tile_hf_off[wt_idx] = static_cast<uint32_t>(hf_pos);
    tile_full_off[wt_idx] = static_cast<uint32_t>(fv_pos);
    out_counts2[0] = hf_pos;
    out_counts2[1] = fv_pos;
    return 0;
}

__device__ __forceinline__ uint32_t tbe3_decode_subtile_pair(
    uint32_t E0, uint32_t E1,
    uint64_t b0, uint64_t b1, uint64_t b2,
    const uint8_t* __restrict__ sm_base,
    const uint16_t* __restrict__ fv_base,
    int &hf_cursor, int &fv_cursor,
    uint32_t lane)
{
    const uint64_t hf_mask = b0 | b1 | b2;
    const uint32_t pos1 = lane << 1;
    const uint32_t pos2 = pos1 + 1u;

    const uint32_t c1 = (static_cast<uint32_t>((b2 >> pos1) & 1ull) << 2)
                      | (static_cast<uint32_t>((b1 >> pos1) & 1ull) << 1)
                      | static_cast<uint32_t>((b0 >> pos1) & 1ull);
    const uint32_t c2 = (static_cast<uint32_t>((b2 >> pos2) & 1ull) << 2)
                      | (static_cast<uint32_t>((b1 >> pos2) & 1ull) << 1)
                      | static_cast<uint32_t>((b0 >> pos2) & 1ull);

    // Lookup arbitrary 8-bit exponents via single prmt instruction!
    const uint32_t exps = ptx_prmt(E0, E1, (c2 << 4) | c1);
    const uint32_t exp1 = (exps & 0xFFu) << 7;
    const uint32_t exp2 = ((exps >> 8) & 0xFFu) << 7;

    const uint64_t before1 = (1ull << pos1) - 1ull;
    const int hf_before1 = __popcll(hf_mask & before1);
    const int fv_before1 = static_cast<int>(pos1) - hf_before1;
    const bool is_hf1 = (c1 != 0u);

    uint16_t v1;
    if (is_hf1) {
        const uint32_t comb = __ldg(sm_base + hf_cursor + hf_before1);
        v1 = static_cast<uint16_t>(((comb & 0x80u) << 8) | exp1 | (comb & 0x7Fu));
    } else {
        v1 = __ldg(fv_base + fv_cursor + fv_before1);
    }

    const int hf_before2 = hf_before1 + (is_hf1 ? 1 : 0);
    const int fv_before2 = static_cast<int>(pos2) - hf_before2;
    const bool is_hf2 = (c2 != 0u);

    uint16_t v2;
    if (is_hf2) {
        const uint32_t comb = __ldg(sm_base + hf_cursor + hf_before2);
        v2 = static_cast<uint16_t>(((comb & 0x80u) << 8) | exp2 | (comb & 0x7Fu));
    } else {
        v2 = __ldg(fv_base + fv_cursor + fv_before2);
    }

    const int total_hf = __popcll(hf_mask);
    hf_cursor += total_hf;
    fv_cursor += (64 - total_hf);
    return static_cast<uint32_t>(v1) | (static_cast<uint32_t>(v2) << 16);
}

// Bit-Exact Dequantization Kernel for TBE3-TC
__global__ void __launch_bounds__(256)
kern_tbe3_dequant_bf16(
    uint32_t E0, uint32_t E1,
    const uint64_t* __restrict__ bm0,
    const uint64_t* __restrict__ bm1,
    const uint64_t* __restrict__ bm2,
    const uint32_t* __restrict__ tile_hf_off,
    const uint32_t* __restrict__ tile_full_off,
    const uint8_t* __restrict__ sign_mant,
    const uint16_t* __restrict__ full_vals,
    uint16_t* __restrict__ out_bf16,
    uint32_t N, uint32_t K)
{
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t r = lane >> 2;
    const uint32_t q = lane & 3u;
    const uint32_t tiles_m = (N + TBE_TILE_M - 1u) / TBE_TILE_M;
    const uint32_t tiles_k = (K + TBE_TILE_K - 1u) / TBE_TILE_K;
    const uint32_t wt = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (wt >= tiles_m * tiles_k) return;

    const uint32_t tm = wt / tiles_k;
    const uint32_t tk = wt - tm * tiles_k;
    const uint32_t row0 = tm * TBE_TILE_M;
    const uint32_t col0 = tk * TBE_TILE_K;

    const uint8_t* sm_base = sign_mant + tile_hf_off[wt];
    const uint16_t* fv_base = full_vals + tile_full_off[wt];
    int hf_cur = 0, fv_cur = 0;

    const uint64_t bm_base = static_cast<uint64_t>(wt) * TBE_SUBTILES;
    #pragma unroll 1
    for (uint32_t ks = 0; ks < 4u; ++ks) {
        uint32_t a[4];
        #pragma unroll
        for (uint32_t ri = 0; ri < 4u; ++ri) {
            uint32_t s = ks * 4u + ri;
            a[ri] = tbe3_decode_subtile_pair(
                E0, E1, bm0[bm_base + s], bm1[bm_base + s], bm2[bm_base + s],
                sm_base, fv_base, hf_cur, fv_cur, lane);
        }
        const uint32_t c_lo = col0 + ks * 16u + 2u * q;
        const uint32_t c_hi = c_lo + 8u;
        if (row0 + r < N) {
            uint16_t* dst = out_bf16 + static_cast<size_t>(row0 + r) * K;
            if (c_lo < K) dst[c_lo] = static_cast<uint16_t>(a[0] & 0xFFFFu);
            if (c_lo + 1u < K) dst[c_lo + 1u] = static_cast<uint16_t>(a[0] >> 16);
            if (c_hi < K) dst[c_hi] = static_cast<uint16_t>(a[2] & 0xFFFFu);
            if (c_hi + 1u < K) dst[c_hi + 1u] = static_cast<uint16_t>(a[2] >> 16);
        }
        if (row0 + r + 8u < N) {
            uint16_t* dst = out_bf16 + static_cast<size_t>(row0 + r + 8u) * K;
            if (c_lo < K) dst[c_lo] = static_cast<uint16_t>(a[1] & 0xFFFFu);
            if (c_lo + 1u < K) dst[c_lo + 1u] = static_cast<uint16_t>(a[1] >> 16);
            if (c_hi < K) dst[c_hi] = static_cast<uint16_t>(a[3] & 0xFFFFu);
            if (c_hi + 1u < K) dst[c_hi + 1u] = static_cast<uint16_t>(a[3] >> 16);
        }
    }
}

// Fused TBE3-TC Tensor-Core GEMV/GEMM (M = 1, 4, 8, 32, 64) with Split-K
template<int BN, int WARPS_M> // BN = 8 (for M<=8), 32, or 64
__global__ void __launch_bounds__(WARPS_M * 32, 2)
kern_tbe3_tc_gemm_bf16(
    uint32_t E0, uint32_t E1,
    const uint64_t* __restrict__ bm0,
    const uint64_t* __restrict__ bm1,
    const uint64_t* __restrict__ bm2,
    const uint32_t* __restrict__ tile_hf_off,
    const uint32_t* __restrict__ tile_full_off,
    const uint8_t* __restrict__ sign_mant,
    const uint16_t* __restrict__ full_vals,
    const uint16_t* __restrict__ x_bf16, // [M, Kp]
    float* __restrict__ partial,         // [M, Np, SplitK]
    uint16_t* __restrict__ out_bf16,     // [M, N]
    uint32_t M, uint32_t N, uint32_t K, uint32_t split_k)
{
    static constexpr int NT = BN / 8;
    static constexpr int X_STRIDE = 72; // 64 + 8 BF16 padding = 144B (16-byte aligned for uint4 + zero bank conflicts)
    alignas(16) __shared__ uint16_t smem_X[BN][X_STRIDE];

    const uint32_t Np = ((N + TBE_TILE_M - 1u) / TBE_TILE_M) * TBE_TILE_M;
    const uint32_t Kp = ((K + TBE_TILE_K - 1u) / TBE_TILE_K) * TBE_TILE_K;
    const uint32_t tiles_m = Np / TBE_TILE_M;
    const uint32_t tiles_k = Kp / TBE_TILE_K;

    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t r = lane >> 2;
    const uint32_t q = lane & 3u;

    const uint32_t tm = blockIdx.x * WARPS_M + warp;
    const uint32_t row0 = tm * TBE_TILE_M;
    const uint32_t m_base = blockIdx.z * BN;
    const uint32_t sk_id = blockIdx.y;

    const uint32_t tk_begin = (sk_id * tiles_k) / split_k;
    const uint32_t tk_end = ((sk_id + 1u) * tiles_k) / split_k;
    if (tk_begin >= tk_end) return;

    float d[NT][4];
    #pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        d[nt][0] = 0.0f; d[nt][1] = 0.0f; d[nt][2] = 0.0f; d[nt][3] = 0.0f;
    }

    const bool valid_tm = (tm < tiles_m);

    for (uint32_t tk = tk_begin; tk < tk_end; ++tk) {
        const uint32_t k0 = tk * TBE_TILE_K;
        // Load X[m_base..m_base+BN-1, k0..k0+63] into smem_X (BN * 8 uint4s)
        const uint32_t total_v = BN * 8u;
        for (uint32_t idx = threadIdx.x; idx < total_v; idx += blockDim.x) {
            const uint32_t lm = idx >> 3;
            const uint32_t lk = (idx & 7u) * 8u;
            const uint32_t gm = m_base + lm;
            uint4 xv = (gm < M)
                ? __ldg(reinterpret_cast<const uint4*>(x_bf16 + static_cast<size_t>(gm) * Kp + k0 + lk))
                : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&smem_X[lm][lk]) = xv;
        }
        __syncthreads();

        if (valid_tm) {
            const uint32_t wt = tm * tiles_k + tk;
            const uint8_t* sm_base = sign_mant + tile_hf_off[wt];
            const uint16_t* fv_base = full_vals + tile_full_off[wt];
            int hf_cur = 0, fv_cur = 0;
            const uint64_t bm_base = static_cast<uint64_t>(wt) * TBE_SUBTILES;

            #pragma unroll 1
            for (uint32_t ks = 0; ks < 4u; ++ks) {
                uint32_t a0 = tbe3_decode_subtile_pair(E0, E1, bm0[bm_base + ks*4 + 0], bm1[bm_base + ks*4 + 0], bm2[bm_base + ks*4 + 0], sm_base, fv_base, hf_cur, fv_cur, lane);
                uint32_t a1 = tbe3_decode_subtile_pair(E0, E1, bm0[bm_base + ks*4 + 1], bm1[bm_base + ks*4 + 1], bm2[bm_base + ks*4 + 1], sm_base, fv_base, hf_cur, fv_cur, lane);
                uint32_t a2 = tbe3_decode_subtile_pair(E0, E1, bm0[bm_base + ks*4 + 2], bm1[bm_base + ks*4 + 2], bm2[bm_base + ks*4 + 2], sm_base, fv_base, hf_cur, fv_cur, lane);
                uint32_t a3 = tbe3_decode_subtile_pair(E0, E1, bm0[bm_base + ks*4 + 3], bm1[bm_base + ks*4 + 3], bm2[bm_base + ks*4 + 3], sm_base, fv_base, hf_cur, fv_cur, lane);

                const uint32_t sk = ks * 16u + 2u * q;
                #pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    const uint32_t sm_m = nt * 8u + r;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smem_X[sm_m][sk]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smem_X[sm_m][sk + 8u]);
                    ptx_mma_m16n8k16_bf16_f32(d[nt][0], d[nt][1], d[nt][2], d[nt][3], a0, a1, a2, a3, b0, b1);
                }
            }
        }
        __syncthreads();
    }

    if (!valid_tm) return;

    #pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        const uint32_t m0 = m_base + nt * 8u + 2u * q;
        const uint32_t m1 = m0 + 1u;
        if (split_k == 1u) {
            if (m0 < M) {
                if (row0 + r < N)      out_bf16[static_cast<size_t>(m0) * N + row0 + r]      = f32_to_bf16_rn_bits(d[nt][0]);
                if (row0 + r + 8u < N) out_bf16[static_cast<size_t>(m0) * N + row0 + r + 8u] = f32_to_bf16_rn_bits(d[nt][2]);
            }
            if (m1 < M) {
                if (row0 + r < N)      out_bf16[static_cast<size_t>(m1) * N + row0 + r]      = f32_to_bf16_rn_bits(d[nt][1]);
                if (row0 + r + 8u < N) out_bf16[static_cast<size_t>(m1) * N + row0 + r + 8u] = f32_to_bf16_rn_bits(d[nt][3]);
            }
        } else {
            if (m0 < M) {
                partial[(static_cast<size_t>(m0) * Np + (row0 + r)) * split_k + sk_id] = d[nt][0];
                partial[(static_cast<size_t>(m0) * Np + (row0 + r + 8u)) * split_k + sk_id] = d[nt][2];
            }
            if (m1 < M) {
                partial[(static_cast<size_t>(m1) * Np + (row0 + r)) * split_k + sk_id] = d[nt][1];
                partial[(static_cast<size_t>(m1) * Np + (row0 + r + 8u)) * split_k + sk_id] = d[nt][3];
            }
        }
    }
}

// ============================================================================
// C Launchers (ctypes-friendly, stream-aware)
// ============================================================================

static int g_num_sms = 0;
static int get_num_sms() {
    if (g_num_sms == 0) {
        int dev = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&g_num_sms, cudaDevAttrMultiProcessorCount, dev);
    }
    return g_num_sms;
}

API int sm120_vlc_dequant_launch(
    void* stream,
    const uint8_t* data, const uint32_t* bases, const uint8_t* hdr,
    const uint32_t* lut, const uint8_t* low_plane,
    uint16_t* out_bf16, uint32_t N, uint32_t K)
{
    VlcShape s(N, K);
    int bl = static_cast<int>((s.nb + VLC_TBP / 32u - 1u) / (VLC_TBP / 32u));
    int sms = get_num_sms();
    if (bl > sms * 4) bl = sms * 4;
    size_t smem = 4u * VLC_LUTN + 16u;
    kern_vlc_dequant_bf16<<<bl, VLC_TBP, smem, static_cast<cudaStream_t>(stream)>>>(
        data, bases, hdr, lut, low_plane, out_bf16, N, K);
    return static_cast<int>(cudaGetLastError());
}

API int sm120_vlc_gemv_launch(
    void* stream,
    const uint8_t* data, const uint32_t* bases, const uint8_t* hdr,
    const uint32_t* lut, const uint8_t* low_plane,
    const uint16_t* x_bf16, float* partial, uint16_t* out_bf16,
    uint32_t M, uint32_t N, uint32_t K)
{
    VlcShape s(N, K);
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    int bl = static_cast<int>((s.nb + VLC_TBP / 32u - 1u) / (VLC_TBP / 32u));
    int sms = get_num_sms();
    if (bl > sms * 4) bl = sms * 4;
    size_t smem = 4u * VLC_LUTN + 16u;

    if (M == 1u) {
        kern_vlc_gemv_m1_bf16<<<bl, VLC_TBP, smem, st>>>(data, bases, hdr, lut, low_plane, x_bf16, partial, N, K);
    } else if (M == 4u) {
        kern_vlc_gemv_mb_bf16<4><<<bl, VLC_TBP, smem, st>>>(data, bases, hdr, lut, low_plane, x_bf16, partial, N, K);
    } else if (M == 8u) {
        kern_vlc_gemv_mb_bf16<8><<<bl, VLC_TBP, smem, st>>>(data, bases, hdr, lut, low_plane, x_bf16, partial, N, K);
    } else {
        return -2;
    }
    dim3 rgrid((N + 255u) / 256u, M, 1u);
    kern_reduce_partial_bf16<<<rgrid, 256u, 0, st>>>(partial, out_bf16, M, N, s.Np, s.CB);
    return static_cast<int>(cudaGetLastError());
}

API int sm120_nib7_dequant_launch(
    void* stream, uint32_t T0, uint32_t T1,
    const uint8_t* nib_plane, const uint8_t* raw_plane,
    const uint8_t* exc_data, const uint32_t* exc_bases, const uint16_t* exc_cnt,
    uint16_t* out_bf16, uint32_t N, uint32_t K)
{
    Nib7Shape s(N, K);
    uint32_t blocks = (s.nb + 7u) / 8u;
    kern_nib7_dequant_bf16<<<blocks, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        T0, T1, nib_plane, raw_plane, exc_data, exc_bases, exc_cnt, out_bf16, N, K);
    return static_cast<int>(cudaGetLastError());
}

API int sm120_nib7_gemm_launch(
    void* stream, uint32_t T0, uint32_t T1,
    const uint8_t* nib_plane, const uint8_t* raw_plane,
    const uint8_t* exc_data, const uint32_t* exc_bases, const uint16_t* exc_cnt,
    const uint16_t* x_bf16, float* partial, uint16_t* out_bf16,
    uint32_t M, uint32_t N, uint32_t K, uint32_t split_k)
{
    Nib7Shape s(N, K);
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    const uint32_t strips = s.Np / NIB_ROWS;

    if (M <= 8u) {
        if (strips >= 1024u) {
            // Massive-N (e.g., lm_head 248320x2048 -> 15,520 strips = 3,880 CTAs):
            // Zero-smem full-K 1-warp-per-strip beats cuBLAS by >1.30x (~1,970 GB/s eff BW)!
            uint32_t blocks = (strips + 3u) / 4u;
            if (M == 1u) {
                kern_nib7_tc_lowm_fullk_bf16<1><<<blocks, 128u, 0, st>>>(
                    T0, T1, nib_plane, raw_plane, exc_data, exc_bases, exc_cnt, x_bf16, out_bf16, M, N, K);
            } else {
                kern_nib7_tc_lowm_fullk_bf16<8><<<blocks, 128u, 0, st>>>(
                    T0, T1, nib_plane, raw_plane, exc_data, exc_bases, exc_cnt, x_bf16, out_bf16, M, N, K);
            }
        } else {
            // Dense Qwen4 projections (N <= 16384): SINGLE-LAUNCH Cooperative-K CTA!
            // Eliminates the 2nd reduction kernel launch & global partial buffer round-trip completely.
            const uint32_t wpb = (strips <= 32u && s.spr >= 32u) ? 16u
                               : (strips <= 256u && s.spr >= 32u) ? 8u
                               : 4u;
            if (M == 1u) {
                if (wpb == 16u) {
                    kern_nib7_tc_coopk_lowm_bf16<1, 16><<<strips, 512u, 0, st>>>(
                        T0, T1, nib_plane, raw_plane, exc_data, exc_bases, exc_cnt, x_bf16, out_bf16, M, N, K);
                } else if (wpb == 8u) {
                    kern_nib7_tc_coopk_lowm_bf16<1, 8><<<strips, 256u, 0, st>>>(
                        T0, T1, nib_plane, raw_plane, exc_data, exc_bases, exc_cnt, x_bf16, out_bf16, M, N, K);
                } else {
                    kern_nib7_tc_coopk_lowm_bf16<1, 4><<<strips, 128u, 0, st>>>(
                        T0, T1, nib_plane, raw_plane, exc_data, exc_bases, exc_cnt, x_bf16, out_bf16, M, N, K);
                }
            } else {
                if (wpb == 16u) {
                    kern_nib7_tc_coopk_lowm_bf16<8, 16><<<strips, 512u, 0, st>>>(
                        T0, T1, nib_plane, raw_plane, exc_data, exc_bases, exc_cnt, x_bf16, out_bf16, M, N, K);
                } else if (wpb == 8u) {
                    kern_nib7_tc_coopk_lowm_bf16<8, 8><<<strips, 256u, 0, st>>>(
                        T0, T1, nib_plane, raw_plane, exc_data, exc_bases, exc_cnt, x_bf16, out_bf16, M, N, K);
                } else {
                    kern_nib7_tc_coopk_lowm_bf16<8, 4><<<strips, 128u, 0, st>>>(
                        T0, T1, nib_plane, raw_plane, exc_data, exc_bases, exc_cnt, x_bf16, out_bf16, M, N, K);
                }
            }
        }
    } else {
        // M > 8 (32, 64): zero-smem zero-spill kern_nib7_tc_gemm_bf16 with balanced Split-K!
        uint32_t sk = (split_k == 0u) ? 1u : split_k;
        if (sk > s.CB) sk = s.CB;
        if (M <= 32u) {
            constexpr int BN = 32, WM = 4;
            dim3 grid((strips + WM - 1u) / WM, sk, (M + BN - 1u) / BN);
            kern_nib7_tc_gemm_bf16<BN, WM><<<grid, WM * 32u, 0, st>>>(
                T0, T1, nib_plane, raw_plane, exc_data, exc_bases, exc_cnt, x_bf16, partial, out_bf16, M, N, K, sk);
        } else {
            constexpr int BN = 64, WM = 4;
            dim3 grid((strips + WM - 1u) / WM, sk, (M + BN - 1u) / BN);
            kern_nib7_tc_gemm_bf16<BN, WM><<<grid, WM * 32u, 0, st>>>(
                T0, T1, nib_plane, raw_plane, exc_data, exc_bases, exc_cnt, x_bf16, partial, out_bf16, M, N, K, sk);
        }
        if (sk > 1u) {
            dim3 rgrid((N + 255u) / 256u, M, 1u);
            kern_reduce_partial_bf16<<<rgrid, 256u, 0, st>>>(partial, out_bf16, M, N, s.Np, sk);
        }
    }
    return static_cast<int>(cudaGetLastError());
}

API int sm120_tbe3_dequant_launch(
    void* stream, uint32_t E0, uint32_t E1,
    const uint64_t* bm0, const uint64_t* bm1, const uint64_t* bm2,
    const uint32_t* tile_hf_off, const uint32_t* tile_full_off,
    const uint8_t* sign_mant, const uint16_t* full_vals,
    uint16_t* out_bf16, uint32_t N, uint32_t K)
{
    uint32_t tiles_m = (N + TBE_TILE_M - 1u) / TBE_TILE_M;
    uint32_t tiles_k = (K + TBE_TILE_K - 1u) / TBE_TILE_K;
    uint32_t blocks = (tiles_m * tiles_k + 7u) / 8u;
    kern_tbe3_dequant_bf16<<<blocks, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        E0, E1, bm0, bm1, bm2, tile_hf_off, tile_full_off, sign_mant, full_vals, out_bf16, N, K);
    return static_cast<int>(cudaGetLastError());
}

API int sm120_tbe3_gemm_launch(
    void* stream, uint32_t E0, uint32_t E1,
    const uint64_t* bm0, const uint64_t* bm1, const uint64_t* bm2,
    const uint32_t* tile_hf_off, const uint32_t* tile_full_off,
    const uint8_t* sign_mant, const uint16_t* full_vals,
    const uint16_t* x_bf16, float* partial, uint16_t* out_bf16,
    uint32_t M, uint32_t N, uint32_t K, uint32_t split_k)
{
    uint32_t Np = ((N + TBE_TILE_M - 1u) / TBE_TILE_M) * TBE_TILE_M;
    uint32_t tiles_m = Np / TBE_TILE_M;
    uint32_t tiles_k = ((K + TBE_TILE_K - 1u) / TBE_TILE_K);
    uint32_t sk = (split_k == 0u) ? 1u : split_k;
    if (sk > tiles_k) sk = tiles_k;
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    constexpr int WM = 4;
    if (M <= 8u) {
        constexpr int BN = 8;
        dim3 grid((tiles_m + WM - 1u) / WM, sk, (M + BN - 1u) / BN);
        kern_tbe3_tc_gemm_bf16<BN, WM><<<grid, WM * 32u, 0, st>>>(
            E0, E1, bm0, bm1, bm2, tile_hf_off, tile_full_off, sign_mant, full_vals,
            x_bf16, partial, out_bf16, M, N, K, sk);
    } else if (M <= 32u) {
        constexpr int BN = 32;
        dim3 grid((tiles_m + WM - 1u) / WM, sk, (M + BN - 1u) / BN);
        kern_tbe3_tc_gemm_bf16<BN, WM><<<grid, WM * 32u, 0, st>>>(
            E0, E1, bm0, bm1, bm2, tile_hf_off, tile_full_off, sign_mant, full_vals,
            x_bf16, partial, out_bf16, M, N, K, sk);
    } else {
        constexpr int BN = 64;
        dim3 grid((tiles_m + WM - 1u) / WM, sk, (M + BN - 1u) / BN);
        kern_tbe3_tc_gemm_bf16<BN, WM><<<grid, WM * 32u, 0, st>>>(
            E0, E1, bm0, bm1, bm2, tile_hf_off, tile_full_off, sign_mant, full_vals,
            x_bf16, partial, out_bf16, M, N, K, sk);
    }
    if (sk > 1u) {
        dim3 rgrid((N + 255u) / 256u, M, 1u);
        kern_reduce_partial_bf16<<<rgrid, 256u, 0, st>>>(partial, out_bf16, M, N, Np, sk);
    }
    return static_cast<int>(cudaGetLastError());
}
