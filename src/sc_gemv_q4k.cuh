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

#define SC_Q4K_NW 4
#define SC_Q4K_IMAX 16384

__global__ static void sc_q4k_quant_k(const float *__restrict__ x, int I, int8_t *__restrict__ xq, float *__restrict__ xd) {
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
/* 0: not taken. Wu: NULL, or the up matrix of a SwiGLU (y = silu(x W^T) * (x Wu^T)) */
static inline int sc_gemv_q4k_launch(float *y, const float *x, const void *W, const void *Wu, size_t rowBytes, int I, int O, cudaStream_t st) {
    if (!sc_q4k_on() || I % 256 || I > SC_Q4K_IMAX || ((uintptr_t)x & 15) || ((uintptr_t)W & 15) || ((uintptr_t)Wu & 15) || (rowBytes & 15))
        return 0;
    static int8_t *bufs[16];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) { (void)cudaGetLastError(); return 0; }
    if (!bufs[dev]) {
        void *p = NULL;
        if (cudaMalloc(&p, SC_Q4K_IMAX + (SC_Q4K_IMAX / 32) * sizeof(float)) != cudaSuccess) { (void)cudaGetLastError(); return 0; }
        bufs[dev] = (int8_t *)p;
    }
    int8_t *xq = bufs[dev];
    float *xd = (float *)(xq + SC_Q4K_IMAX);
    sc_q4k_quant_k<<<(I / 32 + 127) / 128, 128, 0, st>>>(x, I, xq, xd);
    const dim3 grid((O + SC_Q4K_NW - 1) / SC_Q4K_NW), blk(32, SC_Q4K_NW);
    if (Wu) sc_gemv_q4k_k<true><<<grid, blk, 0, st>>>((const uint8_t *)W, (const uint8_t *)Wu, rowBytes, xq, xd, y, I, O);
    else sc_gemv_q4k_k<false><<<grid, blk, 0, st>>>((const uint8_t *)W, nullptr, rowBytes, xq, xd, y, I, O);
    return 1;
}
#endif
