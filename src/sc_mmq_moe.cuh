/* sc_mmq_moe.cuh: a prompt chunk's routed experts, several in one launch, tiled DP4A (MINE_PFG's grouped path).
 *
 * Why. MINE_PFG ran each expert's gate, up and down as their own GEMVs (cuda_bd.cuh's bd_gemv_i8_k), which read
 * the matrix again for every 4 rows of x: a 4.35K-token prompt on Qwen3.6-35B-A3B UD-Q2_K_XL (IQ2_XS gate/up,
 * IQ3_XXS down, ~52 rows an expert) spent 21.9 s of device time in them on a GTX 1650 (0.8 ms an expert, ~0.4
 * TOPS). Here a block keeps 64 matrix rows' codes (decoded to int8 once a superblock) and 64 x rows' int8 in
 * shared memory and multiplies every pair with DP4A, as sc_mmq_q4k.cuh does for one Q4_K matrix, and one launch
 * covers up to SC_MOE_G experts (blockIdx.y the expert, blockIdx.z its 64-row tile): one expert's gate+up is only
 * 16 tiles of 64, a fraction of the card.
 *
 * The decoders: each superblock's raw bytes for the block's 64 rows go global -> registers (issued before the
 * multiply of the superblock before, so the loads are in flight while it runs) -> shared memory, where the
 * threads decode them into int8 codes with a float scale for each 16 (and a min for Q2_K, Q4_K, Q5_K). Signed
 * codes where the format has an offset (Q3_K's -4, Q6_K's -32) so no x sums are needed for them. The integers are
 * the GEMV's (bdi_step's); the float sums are in another order, so outputs may differ in the last bits.
 *
 * Types: 10 Q2_K, 11 Q3_K, 12 Q4_K, 13 Q5_K, 14 Q6_K, 16 IQ2_XXS, 17 IQ2_XS, 18 IQ3_XXS, 23 IQ4_XS (sc_moe_has). I % 256 == 0.
 * Include after cuda_bd.cuh (bdi_neg, bdi_kv4, bd_grid_words, the BDT_* table offsets). */
#ifndef SC_MMQ_MOE_CUH
#define SC_MMQ_MOE_CUH
#include <cstdint>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

#define SC_MOE_G 16    /* experts a launch at most */
#define SC_MOE_BM 64   /* matrix rows a block */
#define SC_MOE_BN 64   /* x rows a block */

__host__ __device__ constexpr bool sc_moe_has(int t) {
    return t == 10 || t == 11 || t == 12 || t == 13 || t == 14 || t == 17 || t == 18 || t == 23;   /* 16 (IQ2_XXS) decodes but is not checked against the reference yet: off */
}
/* a superblock's bytes (256 weights) */
__host__ __device__ constexpr int sc_moe_bb(int t) {
    return t == 10 ? 84 : t == 11 ? 110 : t == 12 ? 144 : t == 13 ? 176 : t == 14 ? 210 : t == 16 ? 66 : t == 17 ? 74 : t == 18 ? 98 : t == 23 ? 136 : 0;
}
/* the types whose weights are s * code - m (the x sums per 16 enter) */
__host__ __device__ constexpr bool sc_moe_min(int t) { return t == 10 || t == 12 || t == 13; }
/* words a row's superblock spans in shared memory: its bytes start 2-byte aligned (every block size is even) */
__host__ __device__ constexpr int sc_moe_nwr(int t) { return sc_moe_bb(t) / 4 + 2; }
/* the grid and ksigns words the type decodes with */
__host__ __device__ constexpr int sc_moe_tabw(int t) { return t == 17 ? 1024 + 128 : t == 16 ? 512 + 128 : t == 18 ? 256 + 128 : 0; }

/* the shared memory of a block of type T, in bytes */
__host__ __device__ constexpr size_t sc_moe_smem(int t) {
    return (size_t)4 * (SC_MOE_BM * 65                    /* sw: a row's 256 codes, int8, padded */
                        + SC_MOE_BM * 16                  /* ss: the scale of each 16 */
                        + (sc_moe_min(t) ? SC_MOE_BM * 16 : 0)   /* sm: the min of each 16 */
                        + SC_MOE_BN * 65                  /* sx: an x row's 256 int8, padded */
                        + SC_MOE_BN * 8                   /* sxd: x's scale per 32 */
                        + (sc_moe_min(t) ? SC_MOE_BN * 16 : 0)   /* sxs: xd * (sum of the 16 codes) */
                        + SC_MOE_BM * sc_moe_nwr(t)       /* sraw: the rows' superblock as stored */
                        + sc_moe_tabw(t));
}

/* up to SC_MOE_G experts: expert e's matrix at w[e] (rows of rowBytes, the file's blocks), its x rows r[e] ..
 * r[e + 1] - 1 of the launch's (and its output rows the same) */
struct ScMoeArgs { const uint8_t *w[SC_MOE_G]; int r[SC_MOE_G + 1]; };

__device__ __forceinline__ uint32_t sc_moe_u16(const uint8_t *p) { return *reinterpret_cast<const uint16_t *>(p); }
/* four bytes at a 2-byte aligned address in shared memory */
__device__ __forceinline__ uint32_t sc_moe_u32(const uint8_t *p) { return sc_moe_u16(p) | (sc_moe_u16(p + 2) << 16); }
__device__ __forceinline__ float sc_moe_f16(const uint8_t *p) { return __half2float(__ushort_as_half((unsigned short)sc_moe_u16(p))); }
/* Q4_K / Q5_K: sub-block j's 6-bit scale and min from the 12 scale bytes at s */
__device__ __forceinline__ void sc_moe_k4sm(const uint8_t *s, int j, int &sc, int &mn) {
    if (j < 4) { sc = s[j] & 63; mn = s[j + 4] & 63; }
    else { sc = (s[j + 4] & 0xF) | ((s[j - 4] >> 6) << 4); mn = (s[j + 4] >> 4) | ((s[j] >> 6) << 4); }
}

/* Step j (weights 32j .. 32j + 31) of a superblock at b (shared memory, 2-byte aligned): w[k] = the int8 codes
 * of weights 32j + 4k .. + 3, s[h] the scale of weights 32j + 16h .. + 15, m[h] their min (sc_moe_min types):
 * weight = s * code - m. grid / ks: the type's tables (shared memory). */
template <int T>
__device__ __forceinline__ void sc_moe_dec(const uint8_t *b, int j, const uint32_t *grid, const uint32_t *ks, uint32_t *w, float *s, float *m) {
    if (T == 17) {   /* IQ2_XS: d, 32 uint16 (9-bit grid index, 7-bit ksigns index), a 4-bit scale per 16 */
        const float d = sc_moe_f16(b);
        const uint32_t i0 = sc_moe_u32(b + 2 + 8 * j), i1 = sc_moe_u32(b + 6 + 8 * j), scb = b[66 + j];
#pragma unroll
        for (int l = 0; l < 4; l++) {
            const uint32_t e = ((l < 2 ? i0 : i1) >> (16 * (l & 1))) & 0xFFFFu, idx = e & 511u, s8 = ks[e >> 9];
            w[2 * l] = bdi_neg(grid[2 * idx], s8); w[2 * l + 1] = bdi_neg(grid[2 * idx + 1], s8 >> 4);
        }
        s[0] = d * (0.5f + (float)(scb & 15u)) * 0.25f; s[1] = d * (0.5f + (float)(scb >> 4)) * 0.25f;
    } else if (T == 16) {   /* IQ2_XXS: d, then per 32: 4 grid indices (bytes), 4 x 7-bit ksigns indices + a 4-bit scale */
        const float d = sc_moe_f16(b);
        const uint32_t i0 = sc_moe_u32(b + 2 + 8 * j), i1 = sc_moe_u32(b + 6 + 8 * j);
#pragma unroll
        for (int l = 0; l < 4; l++) {
            const uint32_t idx = (i0 >> (8 * l)) & 255u, s8 = ks[(i1 >> (7 * l)) & 127u];
            w[2 * l] = bdi_neg(grid[2 * idx], s8); w[2 * l + 1] = bdi_neg(grid[2 * idx + 1], s8 >> 4);
        }
        s[0] = s[1] = d * (0.5f + (float)(i1 >> 28)) * 0.25f;
    } else if (T == 18) {   /* IQ3_XXS: d, 64 grid bytes, 8 words of 4 x 7-bit ksigns indices + a 4-bit scale */
        const float d = sc_moe_f16(b);
        const uint32_t g0 = sc_moe_u32(b + 2 + 8 * j), g1 = sc_moe_u32(b + 6 + 8 * j), a = sc_moe_u32(b + 66 + 4 * j);
#pragma unroll
        for (int l = 0; l < 4; l++) {
            const uint32_t gw = l < 2 ? g0 : g1, sh = 16u * (l & 1), s8 = ks[(a >> (7 * l)) & 127u];
            w[2 * l] = bdi_neg(grid[(gw >> sh) & 255u], s8); w[2 * l + 1] = bdi_neg(grid[(gw >> (sh + 8u)) & 255u], s8 >> 4);
        }
        s[0] = s[1] = d * (0.5f + (float)(a >> 28)) * 0.5f;
    } else if (T == 23) {   /* IQ4_XS: d, scales_h (16 bits), scales_l (4 bytes), 128 bytes of nibbles */
        const uint32_t w0 = sc_moe_u32(b), w2 = sc_moe_u32(b + 4);
        const uint32_t ls = ((w2 >> (8 * (j >> 1) + 4 * (j & 1))) & 15u) | (((w0 >> (16 + 2 * j)) & 3u) << 4);
        s[0] = s[1] = sc_moe_f16(b) * (float)((int)ls - 32);
#pragma unroll
        for (int k = 0; k < 4; k++) {
            const uint32_t q = sc_moe_u32(b + 8 + 16 * j + 4 * k);
            w[k] = (uint32_t)bdi_kv4(q, 0); w[k + 4] = (uint32_t)bdi_kv4(q, 4);
        }
    } else if (T == 11) {   /* Q3_K: hmask[32], qs[64], scales[12], d; code = 2 low bits + 4 * hmask bit, less 4 */
        const int sh = 2 * (j & 3), qa = 32 + 32 * (j >> 2);
        const float d = sc_moe_f16(b + 108);
#pragma unroll
        for (int h = 0; h < 2; h++) {
            const int k = 2 * j + h;
            const uint32_t l = k < 8 ? (b[96 + k] & 15u) : (b[88 + k] >> 4);
            const uint32_t hh = (b[104 + (k & 3)] >> (2 * (k >> 2))) & 3u;
            s[h] = d * (float)((int)(l | (hh << 4)) - 32);
        }
#pragma unroll
        for (int k = 0; k < 8; k++)
            w[k] = __vsub4(((sc_moe_u32(b + qa + 4 * k) >> sh) & 0x03030303u) | (((sc_moe_u32(b + 4 * k) >> j) & 0x01010101u) << 2), 0x04040404u);
    } else if (T == 14) {   /* Q6_K: ql[128], qh[64], scales[16] (int8), d; code = 4 + 2 bits, less 32 */
        const int n = j >> 2, mm = j & 3, ql = 64 * n + 32 * (mm & 1), qh = 128 + 32 * n, sh = 4 * (mm >> 1), hs = 2 * mm;
        const float d = sc_moe_f16(b + 208);
        s[0] = d * (float)(int8_t)b[192 + 8 * n + 2 * mm]; s[1] = d * (float)(int8_t)b[192 + 8 * n + 2 * mm + 1];
#pragma unroll
        for (int k = 0; k < 8; k++)
            w[k] = __vsub4(((sc_moe_u32(b + ql + 4 * k) >> sh) & 0x0F0F0F0Fu) | (((sc_moe_u32(b + qh + 4 * k) >> hs) & 0x03030303u) << 4), 0x20202020u);
    } else if (T == 10) {   /* Q2_K: scales[16] (4-bit scale, 4-bit min), qs[64], d, dmin */
        const int sh = 2 * (j & 3), qa = 16 + 32 * (j >> 2);
        const float d = sc_moe_f16(b + 80), dm = sc_moe_f16(b + 82);
#pragma unroll
        for (int h = 0; h < 2; h++) { const uint32_t sc = b[2 * j + h]; s[h] = d * (float)(sc & 15u); m[h] = dm * (float)(sc >> 4); }
#pragma unroll
        for (int k = 0; k < 8; k++) w[k] = (sc_moe_u32(b + qa + 4 * k) >> sh) & 0x03030303u;
    } else if (T == 12 || T == 13) {   /* Q4_K / Q5_K: d, dmin, scales[12], (Q5_K: qh[32]), qs[128]; a scale and min per 32 */
        int sc, mn; sc_moe_k4sm(b + 4, j, sc, mn);
        s[0] = s[1] = sc_moe_f16(b) * (float)sc; m[0] = m[1] = sc_moe_f16(b + 2) * (float)mn;
        const int qa = (T == 12 ? 16 : 48) + 32 * (j >> 1), sh = 4 * (j & 1);
#pragma unroll
        for (int k = 0; k < 8; k++) {
            uint32_t v = (sc_moe_u32(b + qa + 4 * k) >> sh) & 0x0F0F0F0Fu;
            if (T == 13) v |= ((sc_moe_u32(b + 16 + 4 * k) >> j) & 0x01010101u) << 4;
            w[k] = v;
        }
    }
}

/* Y[r, o] = sum_i W_e[o, i] x[r, i] for each expert e of the launch and its rows r; x as int8 per 32 with a scale
 * (sc_xq_rows' layout: xq[r * I + i], xd[r * I / 32 + g]), row r of it xrow[r] when xrow is given; y rows of O floats. */
template <int T>
__global__ static void __launch_bounds__(256) sc_mmq_moe_k(ScMoeArgs a, int rowBytes, const int8_t *__restrict__ xq,
                                                           const float *__restrict__ xd, const int *__restrict__ xrow,
                                                           float *__restrict__ y, int I, int O, const uint32_t *__restrict__ tab) {
    constexpr int BM = SC_MOE_BM, BN = SC_MOE_BN, RM = BM / 16, NWR = sc_moe_nwr(T), BB = sc_moe_bb(T);
    constexpr bool MN = sc_moe_min(T);
    const int e = blockIdx.y, r0 = a.r[e], nr = a.r[e + 1] - r0, s0 = blockIdx.z * BN;
    if (s0 >= nr) return;
    extern __shared__ uint32_t sc_moe_sm[];
    uint32_t (*sw)[65] = reinterpret_cast<uint32_t (*)[65]>(sc_moe_sm);
    float (*ss)[16] = reinterpret_cast<float (*)[16]>(sc_moe_sm + BM * 65);
    float (*smn)[16] = reinterpret_cast<float (*)[16]>(sc_moe_sm + BM * 65 + BM * 16);
    uint32_t (*sx)[65] = reinterpret_cast<uint32_t (*)[65]>(sc_moe_sm + BM * 65 + BM * 16 * (MN ? 2 : 1));
    float (*sxd)[8] = reinterpret_cast<float (*)[8]>(&sx[BN][0]);
    float (*sxs)[16] = reinterpret_cast<float (*)[16]>(&sxd[BN][0]);
    uint32_t (*sraw)[NWR] = reinterpret_cast<uint32_t (*)[NWR]>(&sxs[MN ? BN : 0][0]);
    constexpr int GN = T == 17 ? 1024 : T == 16 ? 512 : 256;
    uint32_t *grid = &sraw[BM][0], *ks = grid + GN;
    if (T == 16 || T == 17 || T == 18) {
        for (int i = threadIdx.x; i < GN; i += 256) grid[i] = __ldg(tab + (T == 17 ? BDT_IQ2XS : T == 16 ? BDT_IQ2XXS : BDT_IQ3XXS) + i);
        for (int i = threadIdx.x; i < 128; i += 256) ks[i] = __ldg(tab + BDT_KSIGNS + i);
    }

    const int t = threadIdx.x, tx = t & 15, ty = t >> 4;
    const int o0 = blockIdx.x * BM, nb = I / 256, G = I / 32;
    const uint8_t *W = a.w[e];
    float acc[RM][4];
#pragma unroll
    for (int i = 0; i < RM; i++)
#pragma unroll
        for (int k = 0; k < 4; k++) acc[i][k] = 0.f;

    /* the next superblock in registers: the BM rows' NWR words each (from the word holding the superblock's
     * first byte), BN x rows' 256 int8 */
    constexpr int CW = BM * NWR, NW = (CW + 255) / 256, NX = BN * 16 / 256;
    uint32_t wr[NW]; uint4 xr[NX];
    auto fetch = [&](int b) {
#pragma unroll
        for (int u = 0; u < NW; u++) {
            const int c = t + 256 * u, r = c / NWR, p = c % NWR, o = o0 + r;
            wr[u] = 0;
            if (c < CW && o < O) {
                const size_t first = ((size_t)o * rowBytes + (size_t)b * BB) >> 2;
                const size_t last = ((size_t)o * rowBytes + (size_t)rowBytes - 1) >> 2;   /* never past the row */
                if (first + p <= last) wr[u] = __ldg(reinterpret_cast<const uint32_t *>(W) + first + p);
            }
        }
#pragma unroll
        for (int u = 0; u < NX; u++) {
            const int c = t + 256 * u, r = c >> 4, p = c & 15, s = s0 + r;
            xr[u] = make_uint4(0, 0, 0, 0);
            if (s < nr) {
                const int xs = xrow ? __ldg(xrow + r0 + s) : r0 + s;
                xr[u] = __ldg(reinterpret_cast<const uint4 *>(xq + (size_t)xs * I + (size_t)b * 256 + 16 * p));
            }
        }
    };
    fetch(0);
    __syncthreads();   /* the tables */
    for (int b = 0; b < nb; b++) {
#pragma unroll
        for (int u = 0; u < NW; u++) {
            const int c = t + 256 * u;
            if (c < CW) sraw[c / NWR][c % NWR] = wr[u];
        }
#pragma unroll
        for (int u = 0; u < NX; u++) {
            const int c = t + 256 * u, r = c >> 4, p = c & 15;
            sx[r][4 * p + 0] = xr[u].x; sx[r][4 * p + 1] = xr[u].y; sx[r][4 * p + 2] = xr[u].z; sx[r][4 * p + 3] = xr[u].w;
        }
        __syncthreads();
        /* decode: a (row, step) a thread at a time; the x scales (and sums) */
        for (int c = t; c < BM * 8; c += 256) {
            const int r = c >> 3, j = c & 7;
            const int sh = (int)((((size_t)(o0 + r) * rowBytes + (size_t)b * BB) & 2));   /* the superblock's offset in its first word */
            uint32_t w[8]; float sv[2], mv[2] = {0.f, 0.f};
            sc_moe_dec<T>(reinterpret_cast<const uint8_t *>(&sraw[r][0]) + sh, j, grid, ks, w, sv, mv);
#pragma unroll
            for (int k = 0; k < 8; k++) sw[r][8 * j + k] = w[k];
            ss[r][2 * j] = sv[0]; ss[r][2 * j + 1] = sv[1];
            if (MN) { smn[r][2 * j] = mv[0]; smn[r][2 * j + 1] = mv[1]; }
        }
        for (int c = t; c < BN * 8; c += 256) {
            const int r = c >> 3, g = c & 7, s = s0 + r;
            const float d = s < nr ? xd[(size_t)(xrow ? __ldg(xrow + r0 + s) : r0 + s) * G + (size_t)b * 8 + g] : 0.f;
            sxd[r][g] = d;
            if (MN) {
                int lo = 0, hi = 0;
#pragma unroll
                for (int k = 0; k < 4; k++) { lo = __dp4a((int)sx[r][8 * g + k], 0x01010101, lo); hi = __dp4a((int)sx[r][8 * g + 4 + k], 0x01010101, hi); }
                sxs[r][2 * g] = d * (float)lo; sxs[r][2 * g + 1] = d * (float)hi;
            }
        }
        if (b + 1 < nb) fetch(b + 1);
        __syncthreads();
#pragma unroll 1
        for (int j = 0; j < 8; j++) {
            int dl[RM][4], dh[RM][4];
#pragma unroll
            for (int i = 0; i < RM; i++)
#pragma unroll
                for (int k = 0; k < 4; k++) { dl[i][k] = 0; dh[i][k] = 0; }
#pragma unroll
            for (int q = 0; q < 8; q++) {
                int xv[4], wv[RM];
#pragma unroll
                for (int k = 0; k < 4; k++) xv[k] = (int)sx[tx + 16 * k][8 * j + q];
#pragma unroll
                for (int i = 0; i < RM; i++) wv[i] = (int)sw[ty + 16 * i][8 * j + q];
#pragma unroll
                for (int i = 0; i < RM; i++)
#pragma unroll
                    for (int k = 0; k < 4; k++) {
                        if (q < 4) dl[i][k] = __dp4a(wv[i], xv[k], dl[i][k]);
                        else dh[i][k] = __dp4a(wv[i], xv[k], dh[i][k]);
                    }
            }
#pragma unroll
            for (int i = 0; i < RM; i++) {
                const int r = ty + 16 * i;
                const float a0 = ss[r][2 * j], a1 = ss[r][2 * j + 1];
                const float m0 = MN ? smn[r][2 * j] : 0.f, m1 = MN ? smn[r][2 * j + 1] : 0.f;
#pragma unroll
                for (int k = 0; k < 4; k++) {
                    const int x = tx + 16 * k;
                    float v = sxd[x][j] * (a0 * (float)dl[i][k] + a1 * (float)dh[i][k]);
                    if (MN) v -= m0 * sxs[x][2 * j] + m1 * sxs[x][2 * j + 1];
                    acc[i][k] += v;
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < RM; i++) {
        const int o = o0 + ty + 16 * i;
        if (o >= O) continue;
#pragma unroll
        for (int k = 0; k < 4; k++) {
            const int s = s0 + tx + 16 * k;
            if (s < nr) y[(size_t)(r0 + s) * O + o] = acc[i][k];
        }
    }
}

/* h = silu(g) * u for rows of [g | u] (2I floats a row), quantized as sc_xq_rows does (int8 per 32, a scale) */
__global__ static void sc_moe_glu_q_k(const float *__restrict__ gu, int I, int rows, int8_t *__restrict__ hq, float *__restrict__ hd) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x, G = I / 32;
    if (c >= rows * G) return;
    const int r = c / G, g = c % G;
    const float4 *gp = reinterpret_cast<const float4 *>(gu + (size_t)r * 2 * I + 32 * g), *up = reinterpret_cast<const float4 *>(gu + (size_t)r * 2 * I + I + 32 * g);
    float v[32], mx = 0.f;
#pragma unroll
    for (int k = 0; k < 8; k++) {
        const float4 a = gp[k], u = up[k];
        v[4 * k + 0] = a.x / (1.f + expf(-a.x)) * u.x; v[4 * k + 1] = a.y / (1.f + expf(-a.y)) * u.y;
        v[4 * k + 2] = a.z / (1.f + expf(-a.z)) * u.z; v[4 * k + 3] = a.w / (1.f + expf(-a.w)) * u.w;
    }
#pragma unroll
    for (int k = 0; k < 32; k++) mx = fmaxf(mx, fabsf(v[k]));
    const float d = mx / 127.f, id = d > 0.f ? 1.f / d : 0.f;
    hd[c] = d;
    int *q = reinterpret_cast<int *>(hq + (size_t)c * 32);
#pragma unroll
    for (int k = 0; k < 8; k++) {
        const int p = __float2int_rn(v[4 * k] * id), b = __float2int_rn(v[4 * k + 1] * id), cc = __float2int_rn(v[4 * k + 2] * id), e = __float2int_rn(v[4 * k + 3] * id);
        q[k] = (p & 0xFF) | ((b & 0xFF) << 8) | ((cc & 0xFF) << 16) | ((e & 0xFF) << 24);
    }
}

/* rows of x picked by index (src[i]: a row of x), quantized as sc_xq_rows does, into row i */
__global__ static void sc_moe_xq_pick_k(const float *__restrict__ x, const int *__restrict__ src, int I, int rows, int8_t *__restrict__ xq, float *__restrict__ xd) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x, G = I / 32;
    if (c >= rows * G) return;
    const int r = c / G, g = c % G;
    sc_xq_quant_k_body(x + (size_t)src[r] * I + 32 * g, xq + (size_t)c * 32, xd + c);
}

/* out[s, :] (+)= sum_k wt[s K + k] * y[pos[s K + k], :] over the uses of row s whose pos is in [p0, p1)
 * (y's row pos - p0); the uses in k order, so the sums are the same bits on every run */
__global__ static void sc_moe_combine_k(const float *__restrict__ y, const int *__restrict__ pos, const float *__restrict__ wt,
                                        int K, int D, int S, int p0, int p1, float *__restrict__ out, int first) {
    const int s = blockIdx.y, d = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= S || d >= D) return;
    float v = first ? 0.f : out[(size_t)s * D + d];
    for (int k = 0; k < K; k++) {
        const int p = pos[s * K + k];
        if (p >= p0 && p < p1) v += wt[s * K + k] * y[(size_t)(p - p0) * D + d];
    }
    out[(size_t)s * D + d] = v;
}

template <int T>
static inline int sc_moe_go(const ScMoeArgs &a, int n, int maxrows, int rowBytes, const int8_t *xq, const float *xd, const int *xrow,
                            float *y, int I, int O, const uint32_t *tab, cudaStream_t st) {
    constexpr size_t sm = sc_moe_smem(T);
    static int raised[16];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return 0;
    if (!raised[dev]) {
        if (cudaFuncSetAttribute(sc_mmq_moe_k<T>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm) != cudaSuccess) { (void)cudaGetLastError(); return 0; }
        raised[dev] = 1;
    }
    const dim3 g((unsigned)((O + SC_MOE_BM - 1) / SC_MOE_BM), (unsigned)n, (unsigned)((maxrows + SC_MOE_BN - 1) / SC_MOE_BN));
    sc_mmq_moe_k<T><<<g, 256, sm, st>>>(a, rowBytes, xq, xd, xrow, y, I, O, tab);
    return cudaPeekAtLastError() == cudaSuccess;
}
/* type t's multiply for the launch's experts, rows of rowBytes (4-byte aligned matrices; 0: a type or shape it
 * does not take) */
static inline int sc_moe_launch(int t, const ScMoeArgs &a, int n, int rowBytes, const int8_t *xq, const float *xd, const int *xrow,
                                float *y, int I, int O, const uint32_t *tab, cudaStream_t st) {
    if (n < 1 || n > SC_MOE_G || I % 256 || !sc_moe_has(t) || rowBytes < I / 256 * sc_moe_bb(t) || (rowBytes & 3)) return 0;
    int maxrows = 0;
    for (int e = 0; e < n; e++) if (a.r[e + 1] - a.r[e] > maxrows) maxrows = a.r[e + 1] - a.r[e];
    if (!maxrows) return 1;
    switch (t) {
        case 10: return sc_moe_go<10>(a, n, maxrows, rowBytes, xq, xd, xrow, y, I, O, tab, st);
        case 11: return sc_moe_go<11>(a, n, maxrows, rowBytes, xq, xd, xrow, y, I, O, tab, st);
        case 12: return sc_moe_go<12>(a, n, maxrows, rowBytes, xq, xd, xrow, y, I, O, tab, st);
        case 13: return sc_moe_go<13>(a, n, maxrows, rowBytes, xq, xd, xrow, y, I, O, tab, st);
        case 14: return sc_moe_go<14>(a, n, maxrows, rowBytes, xq, xd, xrow, y, I, O, tab, st);
        case 16: return sc_moe_go<16>(a, n, maxrows, rowBytes, xq, xd, xrow, y, I, O, tab, st);
        case 17: return sc_moe_go<17>(a, n, maxrows, rowBytes, xq, xd, xrow, y, I, O, tab, st);
        case 18: return sc_moe_go<18>(a, n, maxrows, rowBytes, xq, xd, xrow, y, I, O, tab, st);
        case 23: return sc_moe_go<23>(a, n, maxrows, rowBytes, xq, xd, xrow, y, I, O, tab, st);
        default: return 0;
    }
}
#endif
