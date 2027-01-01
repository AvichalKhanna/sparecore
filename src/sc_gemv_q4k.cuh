/* sc_gemv_q4k.cuh: a decode step's Q4_K GEMV, one row of x, the file's own 144-byte blocks (16-byte aligned).
 * y[o] = sum_i W[o, i] x[i]; GLU: y = silu(x Wg^T) * (x Wu^T), gate and up of one shape read in one pass.
 * x is quantized once (int8, a scale for each 32) into a buffer of the device. One warp a row; a lane takes a
 * unit of 32 weights: block b, quarter j (64 weights: low nibbles 64j + l, high 64j + 32 + l), half l0 (16 of
 * the 32 l): one 16-byte load of the codes, two of x, eight DP4A; the block's 16-byte head (d, dmin and the
 * twelve bytes of 6-bit scales and mins) read once a unit through the cache.
 * SC_Q4K_DEC=0: the generic kernel instead. */
#ifndef SC_GEMV_Q4K_CUH
#define SC_GEMV_Q4K_CUH
#include <cuda_fp16.h>
#include <stdint.h>
#include "sc_xq.cuh"

#define SC_Q4K_NW 4
#define SC_Q4K_IMAX 16384

/* scale and min of sub-block s (0..7) from the 12 bytes (ggml's get_scale_min_k4), the bytes as three words */
__device__ __forceinline__ void sc_q4k_sm(const uint32_t w0, const uint32_t w1, const uint32_t w2, int s, int &sc, int &mn) {
    const uint32_t q[3] = {w0, w1, w2};
    #define SCB(i) ((int)((q[(i) >> 2] >> (8 * ((i) & 3))) & 0xFF))
    if (s < 4) { sc = SCB(s) & 63; mn = SCB(s + 4) & 63; }
    else { sc = (SCB(s + 4) & 0xF) | ((SCB(s - 4) >> 6) << 4); mn = (SCB(s + 4) >> 4) | ((SCB(s) >> 6) << 4); }
    #undef SCB
}
/* one unit's dot against one row's codes: returns d*sc*xd*sum(q x) - dmin*m*xd*sum(x) over its 32 weights */
__device__ __forceinline__ float sc_q4k_unit(const uint8_t *__restrict__ blk, int j, int l0, const int4 xl, const int4 xh, float dl, float dh) {
    const uint4 hd = __ldg((const uint4 *)blk);                          /* d, dmin, scales[12] */
    const uint4 qs = __ldg((const uint4 *)(blk + 16 + 32 * j + l0));    /* 16 bytes: 32 codes */
    const float2 dm = __half22float2(*(const __half2 *)&hd.x);
    int scl, mnl, sch, mnh;
    sc_q4k_sm(hd.y, hd.z, hd.w, 2 * j, scl, mnl);
    sc_q4k_sm(hd.y, hd.z, hd.w, 2 * j + 1, sch, mnh);
    const int lo = __dp4a((int)(qs.x & 0x0F0F0F0Fu), xl.x, __dp4a((int)(qs.y & 0x0F0F0F0Fu), xl.y,
                   __dp4a((int)(qs.z & 0x0F0F0F0Fu), xl.z, __dp4a((int)(qs.w & 0x0F0F0F0Fu), xl.w, 0))));
    const int hi = __dp4a((int)((qs.x >> 4) & 0x0F0F0F0Fu), xh.x, __dp4a((int)((qs.y >> 4) & 0x0F0F0F0Fu), xh.y,
                   __dp4a((int)((qs.z >> 4) & 0x0F0F0F0Fu), xh.z, __dp4a((int)((qs.w >> 4) & 0x0F0F0F0Fu), xh.w, 0))));
    const int sl = __dp4a(0x01010101, xl.x, __dp4a(0x01010101, xl.y, __dp4a(0x01010101, xl.z, __dp4a(0x01010101, xl.w, 0))));
    const int sh = __dp4a(0x01010101, xh.x, __dp4a(0x01010101, xh.y, __dp4a(0x01010101, xh.z, __dp4a(0x01010101, xh.w, 0))));
    return dl * (dm.x * scl * lo - dm.y * mnl * sl) + dh * (dm.x * sch * hi - dm.y * mnh * sh);
}
template <bool GLU>
__global__ static void __launch_bounds__(32 * SC_Q4K_NW) sc_gemv_q4k_k(const uint8_t *__restrict__ W, const uint8_t *__restrict__ Wu, size_t rowBytes,
                                                                       const int8_t *__restrict__ xq, const float *__restrict__ xd,
                                                                       float *__restrict__ y, int I, int O) {
    const int o = blockIdx.x * SC_Q4K_NW + threadIdx.y;
    if (o >= O) return;
    const int nb = I / 256, units = nb * 8, lane = threadIdx.x;
    const uint8_t *row = W + (size_t)o * rowBytes, *rowu = GLU ? Wu + (size_t)o * rowBytes : nullptr;
    float acc = 0.f, accu = 0.f;
    for (int u = lane; u < units; u += 32) {
        const int b = u >> 3, j = (u >> 1) & 3, l0 = (u & 1) * 16;
        const int xi = b * 256 + 64 * j + l0, g = xi >> 5;   /* low: x[xi .. +15] (group g), high: x[xi + 32 ..] (g + 1) */
        const int4 xl = __ldg((const int4 *)(xq + xi)), xh = __ldg((const int4 *)(xq + xi + 32));
        const float dl = __ldg(xd + g), dh = __ldg(xd + g + 1);
        acc += sc_q4k_unit(row + (size_t)b * 144, j, l0, xl, xh, dl, dh);
        if (GLU) accu += sc_q4k_unit(rowu + (size_t)b * 144, j, l0, xl, xh, dl, dh);
    }
    #pragma unroll
    for (int off = 16; off; off >>= 1) { acc += __shfl_xor_sync(0xffffffffu, acc, off); if (GLU) accu += __shfl_xor_sync(0xffffffffu, accu, off); }
    if (lane == 0) y[o] = GLU ? (acc / (1.f + expf(-acc))) * accu : acc;
}
static inline int sc_q4k_on(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("SC_Q4K_DEC"); on = !(e && *e == '0'); }
    return on;
}
/* gate and up (GLU) for NS rows of x: a unit's codes decoded once, then each row's x (gate and up share its loads:
 * 252 us at 4 rows against 274-297 for sc_gemm_q4k_k's several matrix rows a warp, GTX 1650) */
template <bool GLU, int NS>
__global__ static void __launch_bounds__(32 * SC_Q4K_NW) sc_gemm_q4k_old_k(const uint8_t *__restrict__ W, const uint8_t *__restrict__ Wu, size_t rowBytes,
                                                                       const int8_t *__restrict__ xq, const float *__restrict__ xd,
                                                                       float *__restrict__ y, int I, int O, int S) {
    const int o = blockIdx.x * SC_Q4K_NW + threadIdx.y, s0 = blockIdx.y * NS;
    if (o >= O) return;
    const int nb = I / 256, units = nb * 8, lane = threadIdx.x, G = I / 32;
    const uint8_t *row = W + (size_t)o * rowBytes, *rowu = GLU ? Wu + (size_t)o * rowBytes : nullptr;
    float acc[NS], accu[NS];
    #pragma unroll
    for (int n = 0; n < NS; n++) { acc[n] = 0.f; accu[n] = 0.f; }
    for (int u = lane; u < units; u += 32) {
        const int b = u >> 3, j = (u >> 1) & 3, l0 = (u & 1) * 16;
        const int xi = b * 256 + 64 * j + l0, g = xi >> 5;
        float A0, A1, B0, B1, U0 = 0.f, U1 = 0.f, V0 = 0.f, V1 = 0.f;   /* d sc, dmin mn: low and high, gate (A, B) and up (U, V) */
        int ql[4], qh[4], ul[4], uh[4];
        {
            const uint8_t *blk = row + (size_t)b * 144;
            const uint4 hd = __ldg((const uint4 *)blk), qs = __ldg((const uint4 *)(blk + 16 + 32 * j + l0));
            const float2 dm = __half22float2(*(const __half2 *)&hd.x);
            int scl, mnl, sch, mnh;
            sc_q4k_sm(hd.y, hd.z, hd.w, 2 * j, scl, mnl); sc_q4k_sm(hd.y, hd.z, hd.w, 2 * j + 1, sch, mnh);
            A0 = dm.x * scl; B0 = dm.y * mnl; A1 = dm.x * sch; B1 = dm.y * mnh;
            const uint32_t w4[4] = {qs.x, qs.y, qs.z, qs.w};
            #pragma unroll
            for (int k = 0; k < 4; k++) { ql[k] = (int)(w4[k] & 0x0F0F0F0Fu); qh[k] = (int)((w4[k] >> 4) & 0x0F0F0F0Fu); }
        }
        if (GLU) {
            const uint8_t *blk = rowu + (size_t)b * 144;
            const uint4 hd = __ldg((const uint4 *)blk), qs = __ldg((const uint4 *)(blk + 16 + 32 * j + l0));
            const float2 dm = __half22float2(*(const __half2 *)&hd.x);
            int scl, mnl, sch, mnh;
            sc_q4k_sm(hd.y, hd.z, hd.w, 2 * j, scl, mnl); sc_q4k_sm(hd.y, hd.z, hd.w, 2 * j + 1, sch, mnh);
            U0 = dm.x * scl; V0 = dm.y * mnl; U1 = dm.x * sch; V1 = dm.y * mnh;
            const uint32_t w4[4] = {qs.x, qs.y, qs.z, qs.w};
            #pragma unroll
            for (int k = 0; k < 4; k++) { ul[k] = (int)(w4[k] & 0x0F0F0F0Fu); uh[k] = (int)((w4[k] >> 4) & 0x0F0F0F0Fu); }
        }
        #pragma unroll
        for (int n = 0; n < NS; n++) {
            if (s0 + n >= S) break;
            const int8_t *xr = xq + (size_t)(s0 + n) * I;
            const int4 xl = __ldg((const int4 *)(xr + xi)), xh = __ldg((const int4 *)(xr + xi + 32));
            const float dl = __ldg(xd + (size_t)(s0 + n) * G + g), dh = __ldg(xd + (size_t)(s0 + n) * G + g + 1);
            const int sl = __dp4a(0x01010101, xl.x, __dp4a(0x01010101, xl.y, __dp4a(0x01010101, xl.z, __dp4a(0x01010101, xl.w, 0))));
            const int sh = __dp4a(0x01010101, xh.x, __dp4a(0x01010101, xh.y, __dp4a(0x01010101, xh.z, __dp4a(0x01010101, xh.w, 0))));
            const int lo = __dp4a(ql[0], xl.x, __dp4a(ql[1], xl.y, __dp4a(ql[2], xl.z, __dp4a(ql[3], xl.w, 0))));
            const int hi = __dp4a(qh[0], xh.x, __dp4a(qh[1], xh.y, __dp4a(qh[2], xh.z, __dp4a(qh[3], xh.w, 0))));
            acc[n] += dl * (A0 * lo - B0 * sl) + dh * (A1 * hi - B1 * sh);
            if (GLU) {
                const int lu = __dp4a(ul[0], xl.x, __dp4a(ul[1], xl.y, __dp4a(ul[2], xl.z, __dp4a(ul[3], xl.w, 0))));
                const int hu = __dp4a(uh[0], xh.x, __dp4a(uh[1], xh.y, __dp4a(uh[2], xh.z, __dp4a(uh[3], xh.w, 0))));
                accu[n] += dl * (U0 * lu - V0 * sl) + dh * (U1 * hu - V1 * sh);
            }
        }
    }
    #pragma unroll
    for (int n = 0; n < NS; n++) {
        #pragma unroll
        for (int off = 16; off; off >>= 1) { acc[n] += __shfl_xor_sync(0xffffffffu, acc[n], off); if (GLU) accu[n] += __shfl_xor_sync(0xffffffffu, accu[n], off); }
    }
    if (lane == 0) {
        #pragma unroll
        for (int n = 0; n < NS; n++) if (s0 + n < S) y[(size_t)(s0 + n) * O + o] = GLU ? (acc[n] / (1.f + expf(-acc[n]))) * accu[n] : acc[n];
    }
}
/* NS rows of x a pass (several conversations' decode rows), R matrix rows a warp: each lane's x loads serve R rows
 * (and gate and up). One matrix row a warp read the cache's bandwidth dry: 4 rows of x took 1.5-2x one's time */
template <bool GLU, int NS, int R>
__global__ static void __launch_bounds__(32 * SC_Q4K_NW) sc_gemm_q4k_k(const uint8_t *__restrict__ W, const uint8_t *__restrict__ Wu, size_t rowBytes,
                                                                       const int8_t *__restrict__ xq, const float *__restrict__ xd,
                                                                       float *__restrict__ y, int I, int O, int S) {
    const int o0 = (blockIdx.x * SC_Q4K_NW + threadIdx.y) * R, s0 = blockIdx.y * NS;
    if (o0 >= O) return;
    const int nb = I / 256, units = nb * 8, lane = threadIdx.x, G = I / 32;
    float acc[R][NS], accu[R][NS];
    #pragma unroll
    for (int r = 0; r < R; r++)
        #pragma unroll
        for (int n = 0; n < NS; n++) { acc[r][n] = 0.f; accu[r][n] = 0.f; }
    for (int u = lane; u < units; u += 32) {
        const int b = u >> 3, j = (u >> 1) & 3, l0 = (u & 1) * 16;
        const int xi = b * 256 + 64 * j + l0, g = xi >> 5;
        int4 XL[NS], XH[NS];
        float DL[NS], DH[NS];
        int SL[NS], SH[NS];
        #pragma unroll
        for (int n = 0; n < NS; n++) {
            const int sr = s0 + n < S ? s0 + n : S - 1;
            const int8_t *xr = xq + (size_t)sr * I;
            XL[n] = __ldg((const int4 *)(xr + xi)); XH[n] = __ldg((const int4 *)(xr + xi + 32));
            DL[n] = __ldg(xd + (size_t)sr * G + g); DH[n] = __ldg(xd + (size_t)sr * G + g + 1);
            const int4 xl = XL[n], xh = XH[n];
            SL[n] = __dp4a(0x01010101, xl.x, __dp4a(0x01010101, xl.y, __dp4a(0x01010101, xl.z, __dp4a(0x01010101, xl.w, 0))));
            SH[n] = __dp4a(0x01010101, xh.x, __dp4a(0x01010101, xh.y, __dp4a(0x01010101, xh.z, __dp4a(0x01010101, xh.w, 0))));
        }
        #pragma unroll
        for (int r = 0; r < R; r++) {
            if (o0 + r >= O) break;
            #pragma unroll
            for (int m = 0; m < (GLU ? 2 : 1); m++) {
                const uint8_t *blk = (m ? Wu : W) + (size_t)(o0 + r) * rowBytes + (size_t)b * 144;
                const uint4 hd = __ldg((const uint4 *)blk), qs = __ldg((const uint4 *)(blk + 16 + 32 * j + l0));
                const float2 dm = __half22float2(*(const __half2 *)&hd.x);
                int scl, mnl, sch, mnh;
                sc_q4k_sm(hd.y, hd.z, hd.w, 2 * j, scl, mnl); sc_q4k_sm(hd.y, hd.z, hd.w, 2 * j + 1, sch, mnh);
                const float A0 = dm.x * scl, B0 = dm.y * mnl, A1 = dm.x * sch, B1 = dm.y * mnh;
                const int l_0 = (int)(qs.x & 0x0F0F0F0Fu), l_1 = (int)(qs.y & 0x0F0F0F0Fu), l_2 = (int)(qs.z & 0x0F0F0F0Fu), l_3 = (int)(qs.w & 0x0F0F0F0Fu);
                const int h_0 = (int)((qs.x >> 4) & 0x0F0F0F0Fu), h_1 = (int)((qs.y >> 4) & 0x0F0F0F0Fu), h_2 = (int)((qs.z >> 4) & 0x0F0F0F0Fu), h_3 = (int)((qs.w >> 4) & 0x0F0F0F0Fu);
                #pragma unroll
                for (int n = 0; n < NS; n++) {
                    const int4 xl = XL[n], xh = XH[n];
                    const int lo = __dp4a(l_0, xl.x, __dp4a(l_1, xl.y, __dp4a(l_2, xl.z, __dp4a(l_3, xl.w, 0))));
                    const int hi = __dp4a(h_0, xh.x, __dp4a(h_1, xh.y, __dp4a(h_2, xh.z, __dp4a(h_3, xh.w, 0))));
                    const float v = DL[n] * (A0 * lo - B0 * SL[n]) + DH[n] * (A1 * hi - B1 * SH[n]);
                    if (m) accu[r][n] += v; else acc[r][n] += v;
                }
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < R; r++)
        #pragma unroll
        for (int n = 0; n < NS; n++)
            #pragma unroll
            for (int off = 16; off; off >>= 1) { acc[r][n] += __shfl_xor_sync(0xffffffffu, acc[r][n], off); if (GLU) accu[r][n] += __shfl_xor_sync(0xffffffffu, accu[r][n], off); }
    if (lane == 0) {
        #pragma unroll
        for (int r = 0; r < R; r++)
            #pragma unroll
            for (int n = 0; n < NS; n++)
                if (o0 + r < O && s0 + n < S) y[(size_t)(s0 + n) * O + o0 + r] = GLU ? (acc[r][n] / (1.f + expf(-acc[r][n]))) * accu[r][n] : acc[r][n];
    }
}
/* 0: not taken. Wu: NULL, or the up matrix of a SwiGLU (y = silu(x W^T) * (x Wu^T)) */
static inline int sc_gemv_q4k_launch(float *y, const float *x, const void *W, const void *Wu, size_t rowBytes, int I, int O, cudaStream_t st, int S = 1) {
    if (!sc_q4k_on() || I % 256 || I > SC_Q4K_IMAX || ((uintptr_t)x & 15) || ((uintptr_t)W & 15) || ((uintptr_t)Wu & 15) || (rowBytes & 15))
        return 0;
    const int8_t *xq; const float *xd;
    if (S > 1) {   /* several rows: NS a pass, the passes on grid y */
        if (S > 8 || !sc_xq_rows(x, I, S, st, &xq, &xd)) return 0;
        const dim3 blk(32, SC_Q4K_NW);
#define SC_Q4K_M(NS) do { \
            if (Wu) sc_gemm_q4k_old_k<true, NS><<<dim3((O + SC_Q4K_NW - 1) / SC_Q4K_NW, (S + NS - 1) / NS), blk, 0, st>>>((const uint8_t *)W, (const uint8_t *)Wu, rowBytes, xq, xd, y, I, O, S); \
            else sc_gemm_q4k_k<false, NS, 4><<<dim3((O + 4 * SC_Q4K_NW - 1) / (4 * SC_Q4K_NW), (S + NS - 1) / NS), blk, 0, st>>>((const uint8_t *)W, nullptr, rowBytes, xq, xd, y, I, O, S); } while (0)
        if (S == 2) SC_Q4K_M(2); else if (S == 3) SC_Q4K_M(3); else SC_Q4K_M(4);
#undef SC_Q4K_M
        return 1;
    }
    if (!sc_xq_get(x, I, st, &xq, &xd)) return 0;
    const dim3 grid((O + SC_Q4K_NW - 1) / SC_Q4K_NW), blk(32, SC_Q4K_NW);
    if (Wu) sc_gemv_q4k_k<true><<<grid, blk, 0, st>>>((const uint8_t *)W, (const uint8_t *)Wu, rowBytes, xq, xd, y, I, O);
    else sc_gemv_q4k_k<false><<<grid, blk, 0, st>>>((const uint8_t *)W, nullptr, rowBytes, xq, xd, y, I, O);
    return 1;
}
#endif
