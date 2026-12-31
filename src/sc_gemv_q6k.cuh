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

#define SC_Q6K_NW 4          /* warps a block (4 and 8 measured the same) */
#define SC_Q6K_IMAX 16384    /* the widest x it takes: 16 KiB of int8 and 2 KiB of scales in shared memory */

__device__ __forceinline__ int sc_q6k_ld2(const uint8_t *p) {   /* 4 bytes from a 2-aligned address */
    const uint16_t *h = (const uint16_t *)p;
    return (int)h[0] | ((int)h[1] << 16);
}
/* x to int8 once: a thread a group of 32, its scale beside (the GEMV's blocks all read the same) */
__global__ static void sc_q6k_quant_k(const float *__restrict__ x, int I, int8_t *__restrict__ xq, float *__restrict__ xd) {
    const int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= I / 32) return;
    const float4 *xg = (const float4 *)(x + (size_t)g * 32);
    float4 v[8];
    float m = 0.f;
    #pragma unroll
    for (int k = 0; k < 8; k++) { v[k] = xg[k]; m = fmaxf(m, fmaxf(fmaxf(fabsf(v[k].x), fabsf(v[k].y)), fmaxf(fabsf(v[k].z), fabsf(v[k].w)))); }
    const float d = m / 127.f, id = d > 0.f ? 1.f / d : 0.f;
    xd[g] = d;
    int *q = (int *)(xq + (size_t)g * 32);
    #pragma unroll
    for (int k = 0; k < 8; k++) {
        int a = __float2int_rn(v[k].x * id), b = __float2int_rn(v[k].y * id), c = __float2int_rn(v[k].z * id), e = __float2int_rn(v[k].w * id);
        q[k] = (a & 0xFF) | ((b & 0xFF) << 8) | ((c & 0xFF) << 16) | ((e & 0xFF) << 24);
    }
}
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
    static int8_t *bufs[16];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) { (void)cudaGetLastError(); return 0; }
    if (!bufs[dev]) {
        void *p = NULL;
        if (cudaMalloc(&p, SC_Q6K_IMAX + (SC_Q6K_IMAX / 32) * sizeof(float)) != cudaSuccess) { (void)cudaGetLastError(); return 0; }
        bufs[dev] = (int8_t *)p;
    }
    int8_t *xq = bufs[dev];
    float *xd = (float *)(xq + SC_Q6K_IMAX);   /* 16-byte aligned: SC_Q6K_IMAX is */
    sc_q6k_quant_k<<<(I / 32 + 127) / 128, 128, 0, st>>>(x, I, xq, xd);
    sc_gemv_q6k_k<<<(O + SC_Q6K_NW - 1) / SC_Q6K_NW, dim3(32, SC_Q6K_NW), 0, st>>>((const uint8_t *)W, rowBytes, xq, xd, y, I, O);
    return 1;
}
#endif
