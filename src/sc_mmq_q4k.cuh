/* sc_mmq_q4k.cuh: a prompt chunk's Q4_K matrix multiply, tiled (64 matrix rows x 64 prompt rows a block).
 *
 * Y[s, o] = sum_i W[o, i] x[s, i] for S rows of x; GLU: Y = silu(x Wg^T) * (x Wu^T), gate and up in one pass.
 * The GEMV kernels (sc_gemv_q4k.cuh) read the whole matrix once for every 1-4 rows of x and the generic one
 * (cuda_bd.cuh) every 4: a 256-row chunk read each matrix 64 times (GTX 1650, Qwen3-4B Q4_K_M: 83 prompt tokens a
 * second on the harness's 4K-token prompt). Here a block keeps 64 matrix rows' codes and 64 x rows' int8 values in
 * shared memory and multiplies every pair with DP4A: the matrix is read S/64 times.
 *
 * Arithmetic, as the GEMV's: x in int8 per 32 values with a float scale xd (sc_xq_rows); a Q4_K sub-block of 32
 * codes q (4-bit) with scale d*sc and min dmin*m: sum w x = xd * (d*sc * sum q*xq - dmin*m * sum xq).
 * Needs I % 256 == 0 and the rows 16-byte aligned (rowBytes = I/256 * 144). */
#ifndef SC_MMQ_Q4K_CUH
#define SC_MMQ_Q4K_CUH
#include <cstdint>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include "sc_xq.cuh"

#define SC_MMQ_BM 64   /* matrix rows a block with GLU (gate and up); 128 without (RM = 8 a thread) */
#define SC_MMQ_BN 64   /* x rows a block */

/* a Q4_K block's 8 (scale, min) pairs, 6 bits each, as ggml packs them */
__device__ __forceinline__ void sc_mmq_q4k_scales(const uint8_t *s, int j, int &sc, int &mn) {
    if (j < 4) { sc = s[j] & 63; mn = s[j + 4] & 63; }
    else { sc = (s[j + 4] & 0xF) | ((s[j - 4] >> 6) << 4); mn = (s[j + 4] >> 4) | ((s[j] >> 6) << 4); }
}

template <bool GLU, int RM>
__global__ static void __launch_bounds__(256) sc_mmq_q4k_k(const uint8_t *__restrict__ W, const uint8_t *__restrict__ Wu,
                                                    size_t rowBytes, const int8_t *__restrict__ xq,
                                                    const float *__restrict__ xd, float *__restrict__ y,
                                                    int I, int O, int S) {
    constexpr int BM = 16 * RM;
    __shared__ uint32_t sq[BM][33];                        /* a row's 128 bytes of codes, padded */
    __shared__ uint32_t squ[GLU ? SC_MMQ_BM : 1][33];
    __shared__ float sds[BM][8], sdm[BM][8]; /* d*sc, dmin*m per sub-block */
    __shared__ float sdsu[GLU ? SC_MMQ_BM : 1][8], sdmu[GLU ? SC_MMQ_BM : 1][8];
    __shared__ uint32_t sx[SC_MMQ_BN][65];                 /* an x row's 256 int8, padded */
    __shared__ float sxd[SC_MMQ_BN][8], sxs[SC_MMQ_BN][8]; /* xd, xd * sum xq per 32 */

    const int t = threadIdx.x, tx = t & 15, ty = t >> 4;
    const int o0 = blockIdx.x * BM, s0 = blockIdx.y * SC_MMQ_BN, nb = I / 256, G = I / 32;
    float acc[RM][4], accu[GLU ? RM : 1][4];
#pragma unroll
    for (int i = 0; i < RM; i++)
#pragma unroll
        for (int k = 0; k < 4; k++) { acc[i][k] = 0.f; if (GLU) accu[GLU ? i : 0][k] = 0.f; }

    /* the next superblock's pieces in registers while this one is multiplied (one block an SM: its 45 KB of
     * shared memory; without this the SM waited for each load with nothing else to run) */
    constexpr int CW = BM * 9 * (GLU ? 2 : 1), NW = (CW + 255) / 256, NX = SC_MMQ_BN * 16 / 256;
    uint4 wr[NW], xr[NX];
    auto fetch = [&](int b) {
#pragma unroll
        for (int u = 0; u < NW; u++) {
            const int c = t + 256 * u;
            wr[u] = make_uint4(0, 0, 0, 0);
            if (c < CW) {
                const bool up = GLU && c >= BM * 9;
                const int cc = up ? c - BM * 9 : c, r = cc / 9, p = cc % 9, o = o0 + r;
                if (o < O) wr[u] = __ldg(reinterpret_cast<const uint4 *>((up ? Wu : W) + (size_t)o * rowBytes + (size_t)b * 144 + 16 * p));
            }
        }
#pragma unroll
        for (int u = 0; u < NX; u++) {
            const int c = t + 256 * u, r = c >> 4, p = c & 15, s = s0 + r;
            xr[u] = make_uint4(0, 0, 0, 0);
            if (s < S) xr[u] = __ldg(reinterpret_cast<const uint4 *>(xq + (size_t)s * I + (size_t)b * 256 + 16 * p));
        }
    };
    fetch(0);
    for (int b = 0; b < nb; b++) {
        /* the matrix rows' blocks (9 16-byte pieces each, the first d, dmin and the scales) and the x rows' int8 */
#pragma unroll
        for (int u = 0; u < NW; u++) {
            const int c = t + 256 * u;
            if (c >= CW) continue;
            const bool up = GLU && c >= BM * 9;
            const int cc = up ? c - BM * 9 : c, r = cc / 9, p = cc % 9;
            const uint4 v = wr[u];
            if (p == 0) {
                const uint8_t *hb = reinterpret_cast<const uint8_t *>(&v);
                const float d = __half2float(*reinterpret_cast<const __half *>(hb)),
                            dm = __half2float(*reinterpret_cast<const __half *>(hb + 2));
#pragma unroll
                for (int j = 0; j < 8; j++) {
                    int sc, mn; sc_mmq_q4k_scales(hb + 4, j, sc, mn);
                    if (up) { sdsu[GLU ? r : 0][j] = d * sc; sdmu[GLU ? r : 0][j] = dm * mn; }
                    else { sds[r][j] = d * sc; sdm[r][j] = dm * mn; }
                }
            } else {
                uint32_t *dst = up ? squ[GLU ? r : 0] : sq[r];
                dst[4 * (p - 1) + 0] = v.x; dst[4 * (p - 1) + 1] = v.y; dst[4 * (p - 1) + 2] = v.z; dst[4 * (p - 1) + 3] = v.w;
            }
        }
#pragma unroll
        for (int u = 0; u < NX; u++) {
            const int c = t + 256 * u, r = c >> 4, p = c & 15;
            sx[r][4 * p + 0] = xr[u].x; sx[r][4 * p + 1] = xr[u].y; sx[r][4 * p + 2] = xr[u].z; sx[r][4 * p + 3] = xr[u].w;
        }
        __syncthreads();
        for (int c = t; c < SC_MMQ_BN * 8; c += 256) {
            const int r = c >> 3, g = c & 7, s = s0 + r;
            int sum = 0;
#pragma unroll
            for (int w = 0; w < 8; w++) sum = __dp4a((int)sx[r][8 * g + w], 0x01010101, sum);
            const float d = s < S ? xd[(size_t)s * G + (size_t)b * 8 + g] : 0.f;
            sxd[r][g] = d; sxs[r][g] = d * (float)sum;
        }
        if (b + 1 < nb) fetch(b + 1);
        __syncthreads();
#pragma unroll 1
        for (int j = 0; j < 8; j++) {
            const int qb = (j >> 1) * 8, sh = 4 * (j & 1), xb = j * 8;
            int dot[RM][4], dotu[GLU ? RM : 1][4];
#pragma unroll
            for (int i = 0; i < RM; i++)
#pragma unroll
                for (int k = 0; k < 4; k++) { dot[i][k] = 0; if (GLU) dotu[GLU ? i : 0][k] = 0; }
#pragma unroll
            for (int w = 0; w < 8; w++) {
                int xv[4], qv[RM], qu[GLU ? RM : 1];
#pragma unroll
                for (int k = 0; k < 4; k++) xv[k] = (int)sx[tx + 16 * k][xb + w];
#pragma unroll
                for (int i = 0; i < RM; i++) {
                    qv[i] = (int)((sq[ty + 16 * i][qb + w] >> sh) & 0x0F0F0F0Fu);
                    if (GLU) qu[GLU ? i : 0] = (int)((squ[GLU ? ty + 16 * i : 0][qb + w] >> sh) & 0x0F0F0F0Fu);
                }
#pragma unroll
                for (int i = 0; i < RM; i++)
#pragma unroll
                    for (int k = 0; k < 4; k++) {
                        dot[i][k] = __dp4a(qv[i], xv[k], dot[i][k]);
                        if (GLU) dotu[GLU ? i : 0][k] = __dp4a(qu[GLU ? i : 0], xv[k], dotu[GLU ? i : 0][k]);
                    }
            }
#pragma unroll
            for (int i = 0; i < RM; i++) {
                const int r = ty + 16 * i;
                const float ds = sds[r][j], dm = sdm[r][j];
                const float dsu = GLU ? sdsu[GLU ? r : 0][j] : 0.f, dmu = GLU ? sdmu[GLU ? r : 0][j] : 0.f;
#pragma unroll
                for (int k = 0; k < 4; k++) {
                    const int x = tx + 16 * k;
                    acc[i][k] += ds * sxd[x][j] * (float)dot[i][k] - dm * sxs[x][j];
                    if (GLU) accu[GLU ? i : 0][k] += dsu * sxd[x][j] * (float)dotu[GLU ? i : 0][k] - dmu * sxs[x][j];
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
            if (s >= S) continue;
            const float g = acc[i][k];
            y[(size_t)s * O + o] = GLU ? (g / (1.f + expf(-g))) * accu[GLU ? i : 0][k] : g;
        }
    }
}

/* SC_MMQ=0: off (the GEMV kernels as before); SC_MMQ_MIN rows and more take it (48: at 16 rows the 4-row GEMV passes
 * are faster, 0.5-0.7x, at 64 the tiles 1.8-2.4x; GTX 1650) */
static inline int sc_mmq_min_rows(void) {
    static int v = -1;
    if (v < 0) {
        const char *e = getenv("SC_MMQ");
        if (e && *e == '0') v = 1 << 30;
        else { const char *m = getenv("SC_MMQ_MIN"); v = m && *m ? atoi(m) : 48; if (v < 2) v = 2; }
    }
    return v;
}

static inline int sc_mmq_q4k_launch(float *y, const float *x, const void *W, const void *Wu, size_t rowBytes,
                                    int I, int O, int S, cudaStream_t st) {
    if (S < sc_mmq_min_rows() || I % 256 || rowBytes != (size_t)(I / 256) * 144 ||
        ((uintptr_t)W & 15) || (Wu && ((uintptr_t)Wu & 15))) return 0;
    const int8_t *xq; const float *xd;
    if (!sc_xq_rows(x, I, S, st, &xq, &xd)) return 0;
    const unsigned gy = (unsigned)((S + SC_MMQ_BN - 1) / SC_MMQ_BN);
    if (Wu) sc_mmq_q4k_k<true, 4><<<dim3((unsigned)((O + 63) / 64), gy), 256, 0, st>>>((const uint8_t *)W, (const uint8_t *)Wu, rowBytes, xq, xd, y, I, O, S);
    else sc_mmq_q4k_k<false, 8><<<dim3((unsigned)((O + 127) / 128), gy), 256, 0, st>>>((const uint8_t *)W, nullptr, rowBytes, xq, xd, y, I, O, S);
    return cudaPeekAtLastError() == cudaSuccess;
}
#endif
