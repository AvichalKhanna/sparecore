/* sc_xq.cuh: a decode step's x quantized once for the decode GEMVs (sc_gemv_q4k.cuh, sc_gemv_q6k.cuh): int8, a
 * scale for each 32, in one buffer a device. While the chain vouches x is unchanged since the last matmul
 * (g_bd_x_same: q, k and v; gate and up), the quantization stays: the attention's q, k and v took three
 * quantizations of one x before (GTX 1650, Qwen3-4B: 72 launches a token). */
#ifndef SC_XQ_CUH
#define SC_XQ_CUH
#include <stdint.h>

#define SC_XQ_IMAX 16384
__device__ __forceinline__ void sc_xq_quant_k_body(const float *__restrict__ x32, int8_t *__restrict__ q32, float *__restrict__ d1) {
    const float4 *xg = (const float4 *)x32;
    float4 v[8];
    float m = 0.f;
    #pragma unroll
    for (int k = 0; k < 8; k++) { v[k] = xg[k]; m = fmaxf(m, fmaxf(fmaxf(fabsf(v[k].x), fabsf(v[k].y)), fmaxf(fabsf(v[k].z), fabsf(v[k].w)))); }
    const float d = m / 127.f, id = d > 0.f ? 1.f / d : 0.f;
    *d1 = d;
    int *q = (int *)q32;
    #pragma unroll
    for (int k = 0; k < 8; k++) {
        int a = __float2int_rn(v[k].x * id), b = __float2int_rn(v[k].y * id), c = __float2int_rn(v[k].z * id), e = __float2int_rn(v[k].w * id);
        q[k] = (a & 0xFF) | ((b & 0xFF) << 8) | ((c & 0xFF) << 16) | ((e & 0xFF) << 24);
    }
}
__global__ static void sc_xq_quant_k(const float *__restrict__ x, int I, int8_t *__restrict__ xq, float *__restrict__ xd) {
    const int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= I / 32) return;
    sc_xq_quant_k_body(x + (size_t)g * 32, xq + (size_t)g * 32, xd + g);
}
/* x's quantization on stream st into *xq, *xd (16-byte aligned); 0: no buffer (the caller's own kernel then) */
static inline int sc_xq_get(const float *x, int I, cudaStream_t st, const int8_t **xq, const float **xd) {
    struct Held { int8_t *buf; const float *x; int I; cudaStream_t st; };
    static Held held[16];
    int dev = 0;
    if (I > SC_XQ_IMAX || I % 32 || cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) { (void)cudaGetLastError(); return 0; }
    Held &h = held[dev];
    if (!h.buf) {
        void *p = NULL;
        if (cudaMalloc(&p, SC_XQ_IMAX + (SC_XQ_IMAX / 32) * sizeof(float)) != cudaSuccess) { (void)cudaGetLastError(); return 0; }
        h.buf = (int8_t *)p;
    }
    *xq = h.buf;
    *xd = (const float *)(h.buf + SC_XQ_IMAX);
    if (!(g_bd_x_same && h.x == x && h.I == I && h.st == st)) {
        sc_xq_quant_k<<<(I / 32 + 127) / 128, 128, 0, st>>>(x, I, h.buf, (float *)(h.buf + SC_XQ_IMAX));
        h.x = x; h.I = I; h.st = st;
    }
    return 1;
}
/* x's S rows quantized as sc_xq_get's one, in a buffer a device that grows to the widest call */
__global__ static void sc_xq_rows_k(const float *__restrict__ x, int I, int S, int8_t *__restrict__ xq, float *__restrict__ xd) {
    const int g = blockIdx.x * blockDim.x + threadIdx.x, gr = I / 32;
    if (g >= gr * S) return;
    sc_xq_quant_k_body(x + (size_t)g * 32, xq + (size_t)g * 32, xd + g);
}
static inline int sc_xq_rows(const float *x, int I, int S, cudaStream_t st, const int8_t **xq, const float **xd) {
    static int8_t *buf[16];
    static size_t cap[16];
    int dev = 0;
    if (I % 32 || cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) { (void)cudaGetLastError(); return 0; }
    const size_t need = (size_t)S * I + (size_t)S * (I / 32) * sizeof(float) + 16;
    if (need > cap[dev]) {
        if (buf[dev]) { (void)cudaStreamSynchronize(st); cudaFree(buf[dev]); buf[dev] = NULL; cap[dev] = 0; }
        void *p = NULL;
        if (cudaMalloc(&p, need) != cudaSuccess) { (void)cudaGetLastError(); return 0; }
        buf[dev] = (int8_t *)p; cap[dev] = need;
    }
    *xq = buf[dev];
    *xd = (const float *)(buf[dev] + ((size_t)S * I + 15) / 16 * 16);
    sc_xq_rows_k<<<(S * (I / 32) + 127) / 128, 128, 0, st>>>(x, I, S, buf[dev], (float *)*xd);
    return 1;
}
#endif
