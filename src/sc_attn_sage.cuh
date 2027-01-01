/* sc_attn_sage.cuh: a prompt chunk's attention without mma (SageAttention's split: int8 Q K^T, float16 P V).
 *
 * Why. A GTX 1650 (TU117, sm_75 without tensor cores) runs mma.sync at 0.45 TFLOPS (measured, f32 accumulate; 0.53
 * with f16), packed float16 FMA (HFMA2) at 4.47 TFLOPS and DP4A at 8.6-9.6 TOPS. cc_attn_f2 is built on mma and ran
 * at ~0.5 TFLOPS: in the harness's 4K-token prompt its kernel was ~70% of a late 256-row chunk's GPU time.
 *
 * How. A block takes 64 query rows (64 / G tokens x the G query heads of one KV head) and walks the keys in tiles of
 * BC. Q is quantized once a row (int8, absmax / 127, the softmax scale inside); a tile's K rows the same, a scale a
 * key (the paged KV stores K that way already, so its codes come back unchanged). S = Q K^T with DP4A (4 rows x BC/16
 * keys a thread), the online softmax in float32, P (float16) times V (float16) with HFMA2 over the tile, added to
 * float32 accumulators with the running max's correction. Threads: tx = t & 15, ty = t >> 4; rows ty + 16 i, keys
 * tx + 16 k (conflict-free shared loads), output dims tx * HD/16 ..
 * Keys: t <= pos_base + token, t < pos_base + S; no window, sink, ring or selection list (cc_attn_f2 takes those).
 * The cache at kc[k_off + (kvh * cap + t) * hd + d] (float or float16), as cc_attn_f2 reads it. */
#ifndef SC_ATTN_SAGE_CUH
#define SC_ATTN_SAGE_CUH
#include <cstdint>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

template <typename KT> __device__ __forceinline__ float sc_sage_ld(const KT *p);
template <> __device__ __forceinline__ float sc_sage_ld<float>(const float *p) { return __ldg(p); }
template <> __device__ __forceinline__ float sc_sage_ld<__half>(const __half *p) { return __half2float(__ldg(p)); }

__device__ __forceinline__ int sc_sage_q8(float v, float inv) { return max(-127, min(127, __float2int_rn(v * inv))); }

template <int HD, int BC, typename KT>
__global__ static void __launch_bounds__(256) sc_attn_sage_k(const float *__restrict__ q, const KT *__restrict__ kc,
        const KT *__restrict__ vc, float *__restrict__ o, const float *__restrict__ gt,
        int S, int pb, int G, int cap, int q_off, int q_row, int q_seg, int k_off, int v_off, int o_off, int o_row,
        int has_gate, int g_off, int g_row, int g_seg, float scale) {
    constexpr int BR = 64, KPT = BC / 16, DPT = HD / 16, LQ = HD + 16, LV = HD + 8, TPR = 256 / BC;
    __shared__ __align__(16) int8_t sQ[BR][LQ];
    __shared__ __align__(16) int8_t sK[BC][LQ];
    __shared__ __align__(16) __half sV[BC][LV];
    __shared__ __align__(16) __half sP[BC][16][4];
    __shared__ float qsc[BR], ksc[BC];
    const int t = threadIdx.x, tx = t & 15, ty = t >> 4, kvh = blockIdx.y;
    const int TPB = BR / G, t0 = blockIdx.x * TPB, nt = pb + S;
    const int tlast = min(t0 + TPB, S) - 1;
    const int kmax = min(nt, pb + tlast + 1);   /* the last key any row of the block sees, plus one */
    /* Q: 4 threads a row (consecutive lanes), HD/4 values each */
    {
        const int r = t >> 2, part = t & 3, tk = t0 + r / G, h = kvh * G + r % G;
        const float *qr = q + q_off + (size_t)min(tk, S - 1) * q_row + (size_t)h * q_seg + part * (HD / 4);
        float v[HD / 4], amax = 0.f;
#pragma unroll
        for (int d = 0; d < HD / 4; d++) { v[d] = tk < S ? __ldg(qr + d) * scale : 0.f; amax = fmaxf(amax, fabsf(v[d])); }
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1)); amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        const float inv = amax > 0.f ? 127.f / amax : 0.f;
#pragma unroll
        for (int d = 0; d < HD / 4; d += 4) {
            const int c = (sc_sage_q8(v[d], inv) & 255) | ((sc_sage_q8(v[d + 1], inv) & 255) << 8) |
                          ((sc_sage_q8(v[d + 2], inv) & 255) << 16) | ((sc_sage_q8(v[d + 3], inv) & 255) << 24);
            *reinterpret_cast<int *>(&sQ[r][part * (HD / 4) + d]) = c;
        }
        if (part == 0) qsc[r] = amax / 127.f;
    }
    float m[4], lp[4], acc[4][DPT];
#pragma unroll
    for (int i = 0; i < 4; i++) {
        m[i] = -1e30f; lp[i] = 0.f;
#pragma unroll
        for (int d = 0; d < DPT; d++) acc[i][d] = 0.f;
    }
    int tkr[4];
#pragma unroll
    for (int i = 0; i < 4; i++) tkr[i] = t0 + (ty + 16 * i) / G;   /* row i's token */
    for (int k0 = 0; k0 < kmax; k0 += BC) {
        __syncthreads();   /* the tile before is used up (and Q is in place for the first) */
        /* K: TPR threads a key row, quantized; V as float16 */
        {
            const int j = t / TPR, part = t % TPR, key = k0 + j;
            constexpr int PER = HD / TPR;
            float v[PER], amax = 0.f;
            const KT *kr = kc + k_off + ((size_t)kvh * cap + key) * HD + part * PER;
#pragma unroll
            for (int d = 0; d < PER; d++) { v[d] = key < kmax ? sc_sage_ld(kr + d) : 0.f; amax = fmaxf(amax, fabsf(v[d])); }
#pragma unroll
            for (int off = 1; off < TPR; off <<= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
            const float inv = amax > 0.f ? 127.f / amax : 0.f;
#pragma unroll
            for (int d = 0; d < PER; d += 4) {
                const int c = (sc_sage_q8(v[d], inv) & 255) | ((sc_sage_q8(v[d + 1], inv) & 255) << 8) |
                              ((sc_sage_q8(v[d + 2], inv) & 255) << 16) | ((sc_sage_q8(v[d + 3], inv) & 255) << 24);
                *reinterpret_cast<int *>(&sK[j][part * PER + d]) = c;
            }
            if (part == 0) ksc[j] = amax / 127.f;
            const KT *vr = vc + v_off + ((size_t)kvh * cap + key) * HD + part * PER;
#pragma unroll
            for (int d = 0; d < PER; d += 2)
                *reinterpret_cast<__half2 *>(&sV[j][part * PER + d]) =
                    key < kmax ? __floats2half2_rn(sc_sage_ld(vr + d), sc_sage_ld(vr + d + 1)) : __floats2half2_rn(0.f, 0.f);
        }
        __syncthreads();
        /* S = Q K^T: rows ty + 16 i, keys tx + 16 k */
        int s[4][KPT];
#pragma unroll
        for (int i = 0; i < 4; i++)
#pragma unroll
            for (int k = 0; k < KPT; k++) s[i][k] = 0;
#pragma unroll 4
        for (int w = 0; w < HD; w += 16) {
            int4 qv[4], kv[KPT];
#pragma unroll
            for (int i = 0; i < 4; i++) qv[i] = *reinterpret_cast<const int4 *>(&sQ[ty + 16 * i][w]);
#pragma unroll
            for (int k = 0; k < KPT; k++) kv[k] = *reinterpret_cast<const int4 *>(&sK[tx + 16 * k][w]);
#pragma unroll
            for (int i = 0; i < 4; i++)
#pragma unroll
                for (int k = 0; k < KPT; k++) {
                    s[i][k] = __dp4a(qv[i].x, kv[k].x, s[i][k]); s[i][k] = __dp4a(qv[i].y, kv[k].y, s[i][k]);
                    s[i][k] = __dp4a(qv[i].z, kv[k].z, s[i][k]); s[i][k] = __dp4a(qv[i].w, kv[k].w, s[i][k]);
                }
        }
        /* the online softmax a row: the tile's max over the row's 16 threads, P to shared memory */
        float corr[4];
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const float qs = qsc[ty + 16 * i];
            float f[KPT], mx = -1e30f;
#pragma unroll
            for (int k = 0; k < KPT; k++) {
                const int key = k0 + tx + 16 * k;
                const bool ok = key < kmax && key <= pb + tkr[i] && tkr[i] < S;
                f[k] = ok ? (float)s[i][k] * qs * ksc[tx + 16 * k] : -1e30f;
                mx = fmaxf(mx, f[k]);
            }
#pragma unroll
            for (int off = 1; off < 16; off <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
            const float mn = fmaxf(m[i], mx);
            corr[i] = __expf(m[i] - mn);
            float sum = 0.f;
#pragma unroll
            for (int k = 0; k < KPT; k++) {
                const float pk = f[k] > -1e29f ? __expf(f[k] - mn) : 0.f;
                sum += pk;
                sP[tx + 16 * k][ty][i] = __float2half_rn(pk);
            }
            lp[i] = lp[i] * corr[i] + sum;
            m[i] = mn;
        }
        __syncthreads();
        /* O += P V over the tile: float16 sums (HFMA2), then into float32 with the correction */
        __half2 ah[4][DPT / 2];
#pragma unroll
        for (int i = 0; i < 4; i++)
#pragma unroll
            for (int d = 0; d < DPT / 2; d++) ah[i][d] = __floats2half2_rn(0.f, 0.f);
        const int jn = min(BC, kmax - k0);
#pragma unroll 4
        for (int j = 0; j < jn; j++) {
            const uint2 pr = *reinterpret_cast<const uint2 *>(&sP[j][ty][0]);
            const __half2 p01 = *reinterpret_cast<const __half2 *>(&pr.x), p23 = *reinterpret_cast<const __half2 *>(&pr.y);
            const __half2 pv[4] = {__low2half2(p01), __high2half2(p01), __low2half2(p23), __high2half2(p23)};
            __half2 vv[DPT / 2];
#pragma unroll
            for (int d = 0; d < DPT / 2; d++) vv[d] = *reinterpret_cast<const __half2 *>(&sV[j][tx * DPT + 2 * d]);
#pragma unroll
            for (int i = 0; i < 4; i++)
#pragma unroll
                for (int d = 0; d < DPT / 2; d++) ah[i][d] = __hfma2(pv[i], vv[d], ah[i][d]);
        }
#pragma unroll
        for (int i = 0; i < 4; i++)
#pragma unroll
            for (int d = 0; d < DPT / 2; d++) {
                const float2 a = __half22float2(ah[i][d]);
                acc[i][2 * d] = acc[i][2 * d] * corr[i] + a.x;
                acc[i][2 * d + 1] = acc[i][2 * d + 1] * corr[i] + a.y;
            }
    }
    /* the rows' sums over their 16 threads; out, gated */
#pragma unroll
    for (int i = 0; i < 4; i++) {
        float l = lp[i];
#pragma unroll
        for (int off = 1; off < 16; off <<= 1) l += __shfl_xor_sync(0xffffffffu, l, off);
        const int r = ty + 16 * i, tk = t0 + r / G, h = kvh * G + r % G;
        if (tk >= S || r >= BR) continue;
        const float inv = l > 0.f ? 1.f / l : 0.f;
        float *orow = o + o_off + (size_t)tk * o_row + (size_t)h * HD + tx * DPT;
        const float *grow = gt + g_off + (size_t)tk * g_row + (size_t)h * g_seg + tx * DPT;
#pragma unroll
        for (int d = 0; d < DPT; d++) {
            float v = acc[i][d] * inv;
            if (has_gate) v *= 1.f / (1.f + __expf(-grow[d]));
            orow[d] = v;
        }
    }
}

/* On by default on a GPU without tensor cores: compute capability 7.5 under a GTX 16xx, MX or Quadro T name (TU116,
 * TU117; their mma is emulated). Checked on the GTX 1650 with Qwen3-4B Q4_K_M: perplexity 6.6877 (mma) -> 6.6755 over
 * 746 positions read as a prompt; the harness's 4K-token prompt 18.4 -> ~14 s. SC_SAGE=0 / 1 forces it. */
#include <cstring>
static inline int sc_sage_on(void) {
    static int v = -1;
    if (v < 0) {
        const char *e = getenv("SC_SAGE");
        if (e && *e) v = *e == '1';
        else {
            int dev = 0; cudaDeviceProp pr;
            v = cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&pr, dev) == cudaSuccess && pr.major == 7 && pr.minor == 5 &&
                (strstr(pr.name, "GTX 16") || strstr(pr.name, " MX") || strstr(pr.name, "Quadro T") || strstr(pr.name, " T400") ||
                 strstr(pr.name, " T600") || strstr(pr.name, " T1000") || strstr(pr.name, " T1200"));
        }
    }
    return v;
}
template <typename KT>
static inline int sc_attn_sage_launch(const float *q, const KT *kc, const KT *vc, float *o, const float *gt,
        int S, int H, int KVH, int hd, int pb, int cap, int q_off, int q_row, int q_seg, int k_off, int v_off,
        int o_off, int o_row, int has_gate, int g_off, int g_row, int g_seg, float scale, cudaStream_t st) {
    if (!sc_sage_on() || KVH < 1 || H % KVH) return 0;
    const int G = H / KVH;
    if (64 % G || (hd != 64 && hd != 128 && hd != 256)) return 0;
    const dim3 grid((unsigned)((S + 64 / G - 1) / (64 / G)), (unsigned)KVH);
#define SC_SAGE_GO(HD, BC) sc_attn_sage_k<HD, BC, KT><<<grid, 256, 0, st>>>(q, kc, vc, o, gt, S, pb, G, cap, q_off, q_row, q_seg, \
        k_off, v_off, o_off, o_row, has_gate, g_off, g_row, g_seg, scale)
    if (hd == 64) SC_SAGE_GO(64, 64);
    else if (hd == 128) SC_SAGE_GO(128, 64);
    else SC_SAGE_GO(256, 32);
#undef SC_SAGE_GO
    return cudaPeekAtLastError() == cudaSuccess;
}
#endif
