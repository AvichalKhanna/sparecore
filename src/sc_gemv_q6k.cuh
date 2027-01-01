/* sc_gemv_q6k.cuh: a decode step's Q6_K GEMV, one row of x, the file's own 210-byte blocks.
 * y[o] = sum_i W[o, i] x[i]. x is quantized once (int8, a scale for each 32: the integer form bd_gemv_i8_k
 * uses) into a small buffer of the device, then one warp a row; a lane takes
 * a unit of 16 weights at a time (block b, half h, l0 .. l0 + 3 of the four runs of 32) with DP4A.
 * The blocks are 2-byte aligned (210 bytes), so the 4-byte words are read as two halves.
 * Measured on a GTX 1650 (Qwen3-4B Q4_K_M, warm clocks): ffn_down 9728 -> 2560 168 us (65% of the
 * card's 187 GB/s), the output layer 2560 -> 151936 2.58 ms (66%).
 * SC_Q6K_DEC=0: the generic kernel instead. */
#ifndef SC_GEMV_Q6K_CUH
#define SC_GEMV_Q6K_CUH
#include <cuda_fp16.h>
#include <stdint.h>
#include "sc_xq.cuh"
#include "sc_mmq_q6p.cuh"

#define SC_Q6K_NW 4          /* warps a block (4 and 8 measured the same) */
#define SC_Q6K_IMAX 16384    /* the widest x it takes: 16 KiB of int8 and 2 KiB of scales in shared memory */

__device__ __forceinline__ int sc_q6k_ld2(const uint8_t *p) {   /* 4 bytes from a 2-aligned address */
    const uint16_t *h = (const uint16_t *)p;
    return (int)h[0] | ((int)h[1] << 16);
}
/* x to int8 once: a thread a group of 32, its scale beside (the GEMV's blocks all read the same) */
__global__ static void __launch_bounds__(32 * SC_Q6K_NW) sc_gemv_q6k_k(const uint8_t *__restrict__ W, size_t rowBytes,
                                                                       const int8_t *__restrict__ xq, const float *__restrict__ xd,
                                                                       float *__restrict__ y, int I, int O) {
    const int nb = I / 256, units = nb * 16, lane = threadIdx.x;
    const int o = blockIdx.x * SC_Q6K_NW + threadIdx.y;
    if (o >= O) return;
    const uint8_t *row = W + (size_t)o * rowBytes;
    float acc = 0.f;
    for (int u = lane; u < units; u += 32) {
        const int b = u >> 4, h = (u >> 3) & 1, l0 = (u & 7) * 4;
        const uint8_t *blk = row + (size_t)b * 210;
        const uint8_t *ql = blk + h * 64, *qh = blk + 128 + h * 32;
        const int8_t *sc = (const int8_t *)(blk + 192) + h * 8 + (l0 >> 4);
        const int a = sc_q6k_ld2(ql + l0), c = sc_q6k_ld2(ql + 32 + l0), hh = sc_q6k_ld2(qh + l0);
        const int q1 = (int)__vsubss4((a & 0x0F0F0F0F) | ((hh << 4) & 0x30303030), 0x20202020);
        const int q2 = (int)__vsubss4((c & 0x0F0F0F0F) | ((hh << 2) & 0x30303030), 0x20202020);
        const int q3 = (int)__vsubss4(((a >> 4) & 0x0F0F0F0F) | (hh & 0x30303030), 0x20202020);
        const int q4 = (int)__vsubss4(((c >> 4) & 0x0F0F0F0F) | ((hh >> 2) & 0x30303030), 0x20202020);
        const int base = b * 256 + h * 128, g = base >> 5;
        const int *xi = (const int *)(xq + base + l0);
        const int s1 = __dp4a(q1, __ldg(xi), 0), s2 = __dp4a(q2, __ldg(xi + 8), 0), s3 = __dp4a(q3, __ldg(xi + 16), 0), s4 = __dp4a(q4, __ldg(xi + 24), 0);
        const float4 xs = __ldg((const float4 *)(xd + g));   /* g a multiple of 4 */
        const float d = __half2float(*(const __half *)(blk + 208));
        acc += d * (sc[0] * xs.x * s1 + sc[2] * xs.y * s2 + sc[4] * xs.z * s3 + sc[6] * xs.w * s4);
    }
    #pragma unroll
    for (int off = 16; off; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
    if (lane == 0) y[o] = acc;
}
static inline int sc_q6k_on(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("SC_Q6K_DEC"); on = !(e && *e == '0'); }
    return on;
}
/* 0: not taken (the caller runs its own kernel). The quantized x: a buffer a device, made once at the widest
 * x (before any graph records a step) */
static inline int sc_gemv_q6k_launch(float *y, const float *x, const void *W, size_t rowBytes, int I, int O, cudaStream_t st) {
    if (!sc_q6k_on() || I % 256 || I > SC_Q6K_IMAX || ((uintptr_t)x & 15) || ((uintptr_t)W & 1) || (rowBytes & 1)) return 0;
    const int8_t *xq; const float *xd;
    if (!sc_xq_get(x, I, st, &xq, &xd)) return 0;
    sc_gemv_q6k_k<<<(O + SC_Q6K_NW - 1) / SC_Q6K_NW, dim3(32, SC_Q6K_NW), 0, st>>>((const uint8_t *)W, rowBytes, xq, xd, y, I, O);
    return 1;
}
/* ---- Q6_K in planes: a matrix only ever multiplied (the lm_head: coli_cuda_tensor_head_only) is regrouped in
 * place, four rows at a time: their ql, then qh, scales and d, so every plane starts on 16 bytes and a lane reads
 * 16 bytes a load (the file's 210-byte blocks sit on 2). Same bytes. GTX 1650, Qwen3-4B's 151936 x 2560:
 * 2557 -> 1780 us (67% -> 96% of the measured read bandwidth). A group of 4 rows, nb blocks a row:
 * ql[4][128 nb] qh[4][64 nb] sc[4][16 nb] d[4][nb] */
static inline int sc_q6p_fits(int I, int O, size_t rowBytes, const void *W) {
    const int nb = I / 256;
    return I % 256 == 0 && nb % 2 == 0 && O % 4 == 0 && rowBytes == (size_t)nb * 210 && ((uintptr_t)W & 15) == 0;
}
/* a block a group, in place: the group into shared memory, then out in planes (dynamic shared: 840 nb bytes) */
__global__ static void sc_q6p_pack_k(uint8_t *W, int nb) {
    extern __shared__ __align__(16) uint8_t g[];
    const size_t gb = (size_t)840 * nb;
    uint8_t *G = W + (size_t)blockIdx.x * gb;
    for (size_t i = threadIdx.x; i < gb / 16; i += blockDim.x) ((uint4 *)g)[i] = ((const uint4 *)G)[i];
    __syncthreads();
    for (int i = threadIdx.x; i < 4 * nb; i += blockDim.x) {
        const int r = i / nb, b = i % nb;
        const uint8_t *s = g + (size_t)(r * nb + b) * 210;
        uint8_t *ql = G + (size_t)r * 128 * nb + b * 128, *qh = G + (size_t)512 * nb + r * 64 * nb + b * 64;
        uint8_t *sc = G + (size_t)768 * nb + r * 16 * nb + b * 16, *d = G + (size_t)832 * nb + r * 2 * nb + b * 2;
        for (int k = 0; k < 128; k++) ql[k] = s[k];
        for (int k = 0; k < 64; k++) qh[k] = s[128 + k];
        for (int k = 0; k < 16; k++) sc[k] = s[192 + k];
        d[0] = s[208]; d[1] = s[209];
    }
}
static inline int sc_q6p_pack(void *W, int I, int O) {
    const int nb = I / 256;
    if (840 * nb > 48 * 1024) return 0;
    sc_q6p_pack_k<<<O / 4, 256, 840 * nb>>>((uint8_t *)W, nb);
    return cudaDeviceSynchronize() == cudaSuccess && cudaGetLastError() == cudaSuccess;
}
/* LPR lanes a row, a unit (block b, half h, 16 of its 32 columns at l0): 48 bytes in three 16-byte loads, 16 DP4A */
template <int LPR>
__global__ static void __launch_bounds__(128) sc_gemv_q6p_k(const uint8_t *__restrict__ W, const int8_t *__restrict__ xq,
                                                           const float *__restrict__ xd, float *__restrict__ y, int I, int O) {
    constexpr int RPW = 32 / LPR;
    const int nb = I / 256, units = nb * 4, lane = threadIdx.x % LPR;
    const int o = (blockIdx.x * 4 + threadIdx.y) * RPW + threadIdx.x / LPR;
    float acc = 0.f;
    if (o < O) {
        const int r = o & 3;
        const uint8_t *G = W + (size_t)(o >> 2) * 840 * nb;
        const uint8_t *QL = G + (size_t)r * 128 * nb, *QH = G + (size_t)512 * nb + r * 64 * nb;
        const int8_t *SC = (const int8_t *)(G + (size_t)768 * nb + r * 16 * nb);
        const __half *DD = (const __half *)(G + (size_t)832 * nb + r * 2 * nb);
        for (int u = lane; u < units; u += LPR) {
            const int b = u >> 2, h = (u >> 1) & 1, l0 = (u & 1) * 16;
            const uint4 A = __ldg((const uint4 *)(QL + b * 128 + h * 64 + l0)), C = __ldg((const uint4 *)(QL + b * 128 + h * 64 + 32 + l0));
            const uint4 H = __ldg((const uint4 *)(QH + b * 64 + h * 32 + l0));
            const float d = __half2float(DD[b]);
            const int8_t *sc = SC + b * 16 + h * 8 + (l0 >> 4);
            const int4 *xi = (const int4 *)(xq + b * 256 + h * 128 + l0);
            const int4 x1 = __ldg(xi), x2 = __ldg(xi + 2), x3 = __ldg(xi + 4), x4 = __ldg(xi + 6);
            const float4 xs = __ldg((const float4 *)(xd + ((b * 256 + h * 128) >> 5)));
            const int a4[4] = {(int)A.x, (int)A.y, (int)A.z, (int)A.w}, c4[4] = {(int)C.x, (int)C.y, (int)C.z, (int)C.w};
            const int h4[4] = {(int)H.x, (int)H.y, (int)H.z, (int)H.w};
            const int X1[4] = {x1.x, x1.y, x1.z, x1.w}, X2[4] = {x2.x, x2.y, x2.z, x2.w}, X3[4] = {x3.x, x3.y, x3.z, x3.w}, X4[4] = {x4.x, x4.y, x4.z, x4.w};
            int s1 = 0, s2 = 0, s3 = 0, s4 = 0;
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                const int a = a4[k], c = c4[k], hh = h4[k];
                s1 = __dp4a((int)__vsubss4((a & 0x0F0F0F0F) | ((hh << 4) & 0x30303030), 0x20202020), X1[k], s1);
                s2 = __dp4a((int)__vsubss4((c & 0x0F0F0F0F) | ((hh << 2) & 0x30303030), 0x20202020), X2[k], s2);
                s3 = __dp4a((int)__vsubss4(((a >> 4) & 0x0F0F0F0F) | (hh & 0x30303030), 0x20202020), X3[k], s3);
                s4 = __dp4a((int)__vsubss4(((c >> 4) & 0x0F0F0F0F) | ((hh >> 2) & 0x30303030), 0x20202020), X4[k], s4);
            }
            acc += d * (sc[0] * xs.x * s1 + sc[2] * xs.y * s2 + sc[4] * xs.z * s3 + sc[6] * xs.w * s4);
        }
    }
    #pragma unroll
    for (int off = LPR / 2; off; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
    if (lane == 0 && o < O) y[o] = acc;
}
/* NS rows of x a pass (a prompt's, a verify's): each unit's weights decoded once for all of them */
template <int LPR, int NS>
__global__ static void __launch_bounds__(128) sc_gemm_q6p_k(const uint8_t *__restrict__ W, const int8_t *__restrict__ xq,
                                                           const float *__restrict__ xd, float *__restrict__ y, int I, int O, int S) {
    constexpr int RPW = 32 / LPR;
    const int nb = I / 256, units = nb * 4, lane = threadIdx.x % LPR, s0 = blockIdx.y * NS;
    const int o = (blockIdx.x * 4 + threadIdx.y) * RPW + threadIdx.x / LPR;
    float acc[NS];
    #pragma unroll
    for (int n = 0; n < NS; n++) acc[n] = 0.f;
    if (o < O) {
        const int r = o & 3;
        const uint8_t *G = W + (size_t)(o >> 2) * 840 * nb;
        const uint8_t *QL = G + (size_t)r * 128 * nb, *QH = G + (size_t)512 * nb + r * 64 * nb;
        const int8_t *SC = (const int8_t *)(G + (size_t)768 * nb + r * 16 * nb);
        const __half *DD = (const __half *)(G + (size_t)832 * nb + r * 2 * nb);
        for (int u = lane; u < units; u += LPR) {
            const int b = u >> 2, h = (u >> 1) & 1, l0 = (u & 1) * 16;
            const uint4 A = __ldg((const uint4 *)(QL + b * 128 + h * 64 + l0)), C = __ldg((const uint4 *)(QL + b * 128 + h * 64 + 32 + l0));
            const uint4 H = __ldg((const uint4 *)(QH + b * 64 + h * 32 + l0));
            const float d = __half2float(DD[b]);
            const int8_t *sc = SC + b * 16 + h * 8 + (l0 >> 4);
            const float f1 = d * sc[0], f2 = d * sc[2], f3 = d * sc[4], f4 = d * sc[6];
            const int a4[4] = {(int)A.x, (int)A.y, (int)A.z, (int)A.w}, c4[4] = {(int)C.x, (int)C.y, (int)C.z, (int)C.w};
            const int h4[4] = {(int)H.x, (int)H.y, (int)H.z, (int)H.w};
            int q[4][4];
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                const int a = a4[k], c = c4[k], hh = h4[k];
                q[0][k] = (int)__vsubss4((a & 0x0F0F0F0F) | ((hh << 4) & 0x30303030), 0x20202020);
                q[1][k] = (int)__vsubss4((c & 0x0F0F0F0F) | ((hh << 2) & 0x30303030), 0x20202020);
                q[2][k] = (int)__vsubss4(((a >> 4) & 0x0F0F0F0F) | (hh & 0x30303030), 0x20202020);
                q[3][k] = (int)__vsubss4(((c >> 4) & 0x0F0F0F0F) | ((hh >> 2) & 0x30303030), 0x20202020);
            }
            const int col = b * 256 + h * 128 + l0, g0 = (b * 256 + h * 128) >> 5;
            /* every row's x first, then the arithmetic: the loads of all rows in flight at once */
            int4 X1[NS], X2[NS], X3[NS], X4[NS];
            float4 XS[NS];
            #pragma unroll
            for (int n = 0; n < NS; n++) {
                const int sr = s0 + n < S ? s0 + n : S - 1;
                const int4 *xi = (const int4 *)(xq + (size_t)sr * I + col);
                X1[n] = __ldg(xi); X2[n] = __ldg(xi + 2); X3[n] = __ldg(xi + 4); X4[n] = __ldg(xi + 6);
                XS[n] = __ldg((const float4 *)(xd + (size_t)sr * (I / 32) + g0));
            }
            #pragma unroll
            for (int n = 0; n < NS; n++) {
                if (s0 + n >= S) break;
                const int4 x1 = X1[n], x2 = X2[n], x3 = X3[n], x4 = X4[n];
                const float4 xs = XS[n];
                int t1 = __dp4a(q[0][0], x1.x, 0), t2 = __dp4a(q[1][0], x2.x, 0), t3 = __dp4a(q[2][0], x3.x, 0), t4 = __dp4a(q[3][0], x4.x, 0);
                t1 = __dp4a(q[0][1], x1.y, t1); t2 = __dp4a(q[1][1], x2.y, t2); t3 = __dp4a(q[2][1], x3.y, t3); t4 = __dp4a(q[3][1], x4.y, t4);
                t1 = __dp4a(q[0][2], x1.z, t1); t2 = __dp4a(q[1][2], x2.z, t2); t3 = __dp4a(q[2][2], x3.z, t3); t4 = __dp4a(q[3][2], x4.z, t4);
                t1 = __dp4a(q[0][3], x1.w, t1); t2 = __dp4a(q[1][3], x2.w, t2); t3 = __dp4a(q[2][3], x3.w, t3); t4 = __dp4a(q[3][3], x4.w, t4);
                acc[n] += f1 * xs.x * t1 + f2 * xs.y * t2 + f3 * xs.z * t3 + f4 * xs.w * t4;
            }
        }
    }
    #pragma unroll
    for (int n = 0; n < NS; n++) {
        #pragma unroll
        for (int off = LPR / 2; off; off >>= 1) acc[n] += __shfl_xor_sync(0xffffffffu, acc[n], off);
    }
    if (lane == 0 && o < O) {
        #pragma unroll
        for (int n = 0; n < NS; n++) if (s0 + n < S) y[(size_t)(s0 + n) * O + o] = acc[n];
    }
}
/* NS rows of x, a group's four matrix rows a lane: each x load serves four rows (one x row a matrix row read the
 * cache's bandwidth dry: 4 rows of x took 2.5x one row's time, GTX 1650). LPR lanes a group */
template <int LPR, int NS>
__global__ static void __launch_bounds__(128) sc_gemm_q6p4_k(const uint8_t *__restrict__ W, const int8_t *__restrict__ xq,
                                                            const float *__restrict__ xd, float *__restrict__ y, int I, int O, int S) {
    constexpr int GPW = 32 / LPR;   /* groups a warp */
    const int nb = I / 256, units = nb * 4, lane = threadIdx.x % LPR, s0 = blockIdx.y * NS;
    const int grp = (blockIdx.x * 4 + threadIdx.y) * GPW + threadIdx.x / LPR, G4 = O / 4;
    float acc[4][NS];
    #pragma unroll
    for (int r = 0; r < 4; r++)
        #pragma unroll
        for (int n = 0; n < NS; n++) acc[r][n] = 0.f;
    if (grp < G4) {
        const uint8_t *G = W + (size_t)grp * 840 * nb;
        for (int u = lane; u < units; u += LPR) {
            const int b = u >> 2, h = (u >> 1) & 1, l0 = (u & 1) * 16;
            const int col = b * 256 + h * 128 + l0, g0 = (b * 256 + h * 128) >> 5;
            int4 X1[NS], X2[NS], X3[NS], X4[NS];
            float4 XS[NS];
            #pragma unroll
            for (int n = 0; n < NS; n++) {
                const int sr = s0 + n < S ? s0 + n : S - 1;
                const int4 *xi = (const int4 *)(xq + (size_t)sr * I + col);
                X1[n] = __ldg(xi); X2[n] = __ldg(xi + 2); X3[n] = __ldg(xi + 4); X4[n] = __ldg(xi + 6);
                XS[n] = __ldg((const float4 *)(xd + (size_t)sr * (I / 32) + g0));
            }
            #pragma unroll
            for (int r = 0; r < 4; r++) {
                const uint8_t *QL = G + (size_t)r * 128 * nb, *QH = G + (size_t)512 * nb + r * 64 * nb;
                const int8_t *SC = (const int8_t *)(G + (size_t)768 * nb + r * 16 * nb);
                const __half *DD = (const __half *)(G + (size_t)832 * nb + r * 2 * nb);
                const uint4 A = __ldg((const uint4 *)(QL + b * 128 + h * 64 + l0)), C = __ldg((const uint4 *)(QL + b * 128 + h * 64 + 32 + l0));
                const uint4 H = __ldg((const uint4 *)(QH + b * 64 + h * 32 + l0));
                const float d = __half2float(DD[b]);
                const int8_t *sc = SC + b * 16 + h * 8 + (l0 >> 4);
                const float f1 = d * sc[0], f2 = d * sc[2], f3 = d * sc[4], f4 = d * sc[6];
                const int a4[4] = {(int)A.x, (int)A.y, (int)A.z, (int)A.w}, c4[4] = {(int)C.x, (int)C.y, (int)C.z, (int)C.w};
                const int h4[4] = {(int)H.x, (int)H.y, (int)H.z, (int)H.w};
                int q[4][4];
                #pragma unroll
                for (int k = 0; k < 4; k++) {
                    const int a = a4[k], c = c4[k], hh = h4[k];
                    q[0][k] = (int)__vsubss4((a & 0x0F0F0F0F) | ((hh << 4) & 0x30303030), 0x20202020);
                    q[1][k] = (int)__vsubss4((c & 0x0F0F0F0F) | ((hh << 2) & 0x30303030), 0x20202020);
                    q[2][k] = (int)__vsubss4(((a >> 4) & 0x0F0F0F0F) | (hh & 0x30303030), 0x20202020);
                    q[3][k] = (int)__vsubss4(((c >> 4) & 0x0F0F0F0F) | ((hh >> 2) & 0x30303030), 0x20202020);
                }
                #pragma unroll
                for (int n = 0; n < NS; n++) {
                    const int4 x1 = X1[n], x2 = X2[n], x3 = X3[n], x4 = X4[n];
                    int t1 = __dp4a(q[0][0], x1.x, 0), t2 = __dp4a(q[1][0], x2.x, 0), t3 = __dp4a(q[2][0], x3.x, 0), t4 = __dp4a(q[3][0], x4.x, 0);
                    t1 = __dp4a(q[0][1], x1.y, t1); t2 = __dp4a(q[1][1], x2.y, t2); t3 = __dp4a(q[2][1], x3.y, t3); t4 = __dp4a(q[3][1], x4.y, t4);
                    t1 = __dp4a(q[0][2], x1.z, t1); t2 = __dp4a(q[1][2], x2.z, t2); t3 = __dp4a(q[2][2], x3.z, t3); t4 = __dp4a(q[3][2], x4.z, t4);
                    t1 = __dp4a(q[0][3], x1.w, t1); t2 = __dp4a(q[1][3], x2.w, t2); t3 = __dp4a(q[2][3], x3.w, t3); t4 = __dp4a(q[3][3], x4.w, t4);
                    acc[r][n] += f1 * XS[n].x * t1 + f2 * XS[n].y * t2 + f3 * XS[n].z * t3 + f4 * XS[n].w * t4;
                }
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < 4; r++)
        #pragma unroll
        for (int n = 0; n < NS; n++)
            #pragma unroll
            for (int off = LPR / 2; off; off >>= 1) acc[r][n] += __shfl_xor_sync(0xffffffffu, acc[r][n], off);
    if (lane == 0 && grp < G4) {
        #pragma unroll
        for (int r = 0; r < 4; r++)
            #pragma unroll
            for (int n = 0; n < NS; n++) if (s0 + n < S) y[(size_t)(s0 + n) * O + grp * 4 + r] = acc[r][n];
    }
}
/* every row of x (S of them, I apart) on a planar matrix: one row on the GEMV, more NS a pass */
static inline int sc_gemv_q6p_launch(float *y, const float *x, const void *W, int I, int O, int S, cudaStream_t st) {
    const int units = I / 256 * 4;
    if (S == 1) {
        const int8_t *xq; const float *xd;
        if (!sc_xq_get(x, I, st, &xq, &xd)) return 0;
        if (units >= 96) sc_gemv_q6p_k<32><<<(O + 3) / 4, dim3(32, 4), 0, st>>>((const uint8_t *)W, xq, xd, y, I, O);
        else sc_gemv_q6p_k<16><<<(O + 7) / 8, dim3(32, 4), 0, st>>>((const uint8_t *)W, xq, xd, y, I, O);
        return 1;
    }
    if (sc_mmq_q6p_launch(y, x, W, I, O, S, st)) return 1;   /* a prompt chunk: the tiled multiply (sc_mmq_q6p.cuh) */
    const int8_t *xq; const float *xd;
    if (!sc_xq_rows(x, I, S, st, &xq, &xd)) return 0;
    /* the passes' rows: a decode step's few conversations take a kernel of their count (8 for all: 2.5x one row's
     * time at 4 rows, GTX 1650), a prompt 8 a pass */
#define SC_Q6P_M(NS) do { const unsigned gy = (unsigned)((S + NS - 1) / NS); \
        if (units >= 96) sc_gemm_q6p4_k<32, NS><<<dim3((O / 4 + 3) / 4, gy), dim3(32, 4), 0, st>>>((const uint8_t *)W, xq, xd, y, I, O, S); \
        else sc_gemm_q6p4_k<16, NS><<<dim3((O / 4 + 7) / 8, gy), dim3(32, 4), 0, st>>>((const uint8_t *)W, xq, xd, y, I, O, S); } while (0)
    if (S == 2) SC_Q6P_M(2); else if (S == 3) SC_Q6P_M(3); else SC_Q6P_M(4);
#undef SC_Q6P_M
    return 1;
}
#endif
