/* sc_mmq_q6p.cuh: a prompt chunk's multiply on a planar Q6_K matrix (sc_gemv_q6k.cuh's planes), tiled as
 * sc_mmq_q4k.cuh: 64 matrix rows x 64 x rows a block, the rows' 256 codes of a superblock decoded to int8 in shared
 * memory once and multiplied against every x row with DP4A, so the matrix is read S/64 times (sc_gemm_q6p4_k read
 * it every 4 rows). Q6_K: q in [-32, 31] (the stored 6 bits less 32), a scale d*sc for every 16; x int8 per 32
 * with xd (sc_xq_rows): sum w x = xd * d*sc * sum q*xq per 16. The planes, a group of 4 rows, nb blocks a row:
 * ql[4][128 nb] qh[4][64 nb] sc[4][16 nb] d[4][nb]. */
#ifndef SC_MMQ_Q6P_CUH
#define SC_MMQ_Q6P_CUH
#include <cstdint>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include "sc_xq.cuh"
#include "sc_mmq_q4k.cuh"

__global__ static void __launch_bounds__(256) sc_mmq_q6p_k(const uint8_t *__restrict__ W, const int8_t *__restrict__ xq,
                                                   const float *__restrict__ xd, float *__restrict__ y, int I, int O, int S) {
    constexpr int RM = 4, BM = 64, BN = 64;
    __shared__ uint32_t sw[BM][65];                 /* a row's 256 codes as int8, padded */
    __shared__ float sds[BM][16];                   /* d*sc per 16 */
    __shared__ uint32_t sx[BN][65];
    __shared__ float sxd[BN][8];
    const int t = threadIdx.x, tx = t & 15, ty = t >> 4;
    const int o0 = blockIdx.x * BM, s0 = blockIdx.y * BN, nb = I / 256, G = I / 32;
    const size_t gb = (size_t)840 * nb;
    float acc[RM][4];
#pragma unroll
    for (int i = 0; i < RM; i++)
#pragma unroll
        for (int k = 0; k < 4; k++) acc[i][k] = 0.f;
    /* a thread's 4 units a superblock: unit u = (row r, half h, quad l0): ql's 4 bytes at h*64+l0 and +32, qh's at h*32+l0 */
    uint32_t ra[4], rc[4], rh[4]; uint4 xr[4]; uint32_t rs = 0; float rd = 0.f;
    auto fetch = [&](int b) {
#pragma unroll
        for (int u = 0; u < 4; u++) {
            const int c = t + 256 * u, r = c >> 4, h = (c >> 3) & 1, l0 = (c & 7) * 4, o = o0 + r;
            ra[u] = rc[u] = rh[u] = 0;
            if (o < O) {
                const uint8_t *Gp = W + (size_t)(o >> 2) * gb; const int rr = o & 3;
                const uint8_t *QL = Gp + (size_t)rr * 128 * nb + (size_t)b * 128 + h * 64, *QH = Gp + (size_t)512 * nb + (size_t)rr * 64 * nb + (size_t)b * 64 + h * 32;
                ra[u] = __ldg((const uint32_t *)(QL + l0)); rc[u] = __ldg((const uint32_t *)(QL + 32 + l0)); rh[u] = __ldg((const uint32_t *)(QH + l0));
            }
        }
        /* scales: thread t < 256 takes row t/4, scales 4*(t%4) .. +3, and the row's d */
        {
            const int r = t >> 2, q = t & 3, o = o0 + r;
            rs = 0; rd = 0.f;
            if (o < O) {
                const uint8_t *Gp = W + (size_t)(o >> 2) * gb; const int rr = o & 3;
                rs = __ldg((const uint32_t *)(Gp + (size_t)768 * nb + (size_t)rr * 16 * nb + (size_t)b * 16 + 4 * q));
                rd = __half2float(*(const __half *)(Gp + (size_t)832 * nb + (size_t)rr * 2 * nb + (size_t)b * 2));
            }
        }
#pragma unroll
        for (int u = 0; u < 4; u++) {
            const int c = t + 256 * u, r = c >> 4, p = c & 15, s = s0 + r;
            xr[u] = make_uint4(0, 0, 0, 0);
            if (s < S) xr[u] = __ldg(reinterpret_cast<const uint4 *>(xq + (size_t)s * I + (size_t)b * 256 + 16 * p));
        }
    };
    fetch(0);
    for (int b = 0; b < nb; b++) {
#pragma unroll
        for (int u = 0; u < 4; u++) {
            const int c = t + 256 * u, r = c >> 4, h = (c >> 3) & 1, l0 = (c & 7) * 4;
            const int a = (int)ra[u], cc = (int)rc[u], hh = (int)rh[u];
            const int w = h * 32 + l0 / 4;
            sw[r][w]      = (uint32_t)__vsubss4((a & 0x0F0F0F0F) | ((hh << 4) & 0x30303030), 0x20202020);
            sw[r][w + 8]  = (uint32_t)__vsubss4((cc & 0x0F0F0F0F) | ((hh << 2) & 0x30303030), 0x20202020);
            sw[r][w + 16] = (uint32_t)__vsubss4(((a >> 4) & 0x0F0F0F0F) | (hh & 0x30303030), 0x20202020);
            sw[r][w + 24] = (uint32_t)__vsubss4(((cc >> 4) & 0x0F0F0F0F) | ((hh >> 2) & 0x30303030), 0x20202020);
        }
        {
            const int r = t >> 2, q = t & 3;
            const int8_t *sb = reinterpret_cast<const int8_t *>(&rs);
#pragma unroll
            for (int k = 0; k < 4; k++) sds[r][4 * q + k] = rd * (float)sb[k];
        }
#pragma unroll
        for (int u = 0; u < 4; u++) {
            const int c = t + 256 * u, r = c >> 4, p = c & 15;
            sx[r][4 * p + 0] = xr[u].x; sx[r][4 * p + 1] = xr[u].y; sx[r][4 * p + 2] = xr[u].z; sx[r][4 * p + 3] = xr[u].w;
        }
        for (int c = t; c < BN * 8; c += 256) {
            const int r = c >> 3, g = c & 7, s = s0 + r;
            sxd[r][g] = s < S ? xd[(size_t)s * G + (size_t)b * 8 + g] : 0.f;
        }
        __syncthreads();
        if (b + 1 < nb) fetch(b + 1);
        /* a 16-code run j: words 4j .. 4j+3 (codes 16j .. 16j+15), scale sds[.][j]; x's group j/2. Codes of a
         * superblock in element order: element e = h*128 + k*32 + l sits at word e/4 (the stores above) */
#pragma unroll 2
        for (int j = 0; j < 16; j++) {
            int dot[RM][4];
#pragma unroll
            for (int i = 0; i < RM; i++)
#pragma unroll
                for (int k = 0; k < 4; k++) dot[i][k] = 0;
#pragma unroll
            for (int w = 0; w < 4; w++) {
                int xv[4], qv[RM];
#pragma unroll
                for (int k = 0; k < 4; k++) xv[k] = (int)sx[tx + 16 * k][4 * j + w];
#pragma unroll
                for (int i = 0; i < RM; i++) qv[i] = (int)sw[ty + 16 * i][4 * j + w];
#pragma unroll
                for (int i = 0; i < RM; i++)
#pragma unroll
                    for (int k = 0; k < 4; k++) dot[i][k] = __dp4a(qv[i], xv[k], dot[i][k]);
            }
#pragma unroll
            for (int i = 0; i < RM; i++) {
                const float ds = sds[ty + 16 * i][j];
#pragma unroll
                for (int k = 0; k < 4; k++) acc[i][k] += ds * sxd[tx + 16 * k][j >> 1] * (float)dot[i][k];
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
            if (s < S) y[(size_t)s * O + o] = acc[i][k];
        }
    }
}

static inline int sc_mmq_q6p_launch(float *y, const float *x, const void *W, int I, int O, int S, cudaStream_t st) {
    if (S < sc_mmq_min_rows() || I % 256 || O % 4 || ((uintptr_t)W & 15)) return 0;
    const int8_t *xq; const float *xd;
    if (!sc_xq_rows(x, I, S, st, &xq, &xd)) return 0;
    sc_mmq_q6p_k<<<dim3((unsigned)((O + 63) / 64), (unsigned)((S + 63) / 64)), 256, 0, st>>>((const uint8_t *)W, xq, xd, y, I, O, S);
    return cudaPeekAtLastError() == cudaSuccess;
}
#endif
