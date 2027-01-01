/* mine_kvq.cuh -- mine: a compressed KV cache on the CUDA chain's device (MINE_KVQ), and Quest's page selection for
 * a decode step's attention over it (MINE_QUEST). Included once by cuda_chain.cu; the chain's side is in
 * qwen36_cuda_chain.h (q36cc_kvq_*).
 *
 * A layer's K (or V) mirror, packed: the codes, [KVH][cap][cb] bytes, then one float scale per row, [KVH][cap].
 *   mode 8:  int8 per element, scale = the row's absmax / 127 (cb = hd). ~2x smaller than float16.
 *   mode 35: the row rotated first (random signs, then a normalised Walsh-Hadamard transform: an orthogonal map, so
 *            q.k and sum(p v) keep their values when q goes through it too and the output back), which spreads a
 *            row's outlier channels over all of them, so the rotated coordinates are near Gaussian; then each one to
 *            the nearest of the Lloyd-Max levels of N(0,1) times the row's RMS (the scale): keys 4 bits (cb = hd/2),
 *            values 3 bits (cb = 3*hd/8). ~3.6 bits an element with the scale; ~4.3x smaller than float16.
 *            (TurboQuant's idea; its 1-bit QJL residual is not here.)
 * Quest (Tang et al. 2024): a page of `page` positions keeps the elementwise min and max of its stored keys (in the
 * stored, i.e. rotated, domain; float16 rounded outward), [KVH][cap/page][2][hd]. A decode step bounds each page's
 * score for every query head of a kv head (sum_d max(q_d min_d, q_d max_d), the largest over the group), keeps the
 * `budget` best pages (always the first and the last) and attends over their positions only.
 *
 * The decode attention (S = 1) splits the positions over blocks (flash-decoding) and merges the parts in a second
 * kernel, which also rotates the output back and applies the output gate. A prompt chunk's attention (S > 1) reads a
 * float16 copy of the layer the chain dequantizes into its scratch first (MINE_KVQ_DEQ) and runs the stock kernels. */

#define MKQ_MAXG 16

/* mode 35: keys 4 bits, values 3; mode 44: both 4 bits; both rotated */
__device__ __forceinline__ int mkq_rot(int mode) { return mode == 35 || mode == 44 || mode == 34; }
__device__ __forceinline__ int mkq_v3(int mode, int isv) { return isv ? mode == 35 : mode == 34; }   /* this side 3 bits */
/* scales a row: one per 32 elements in the rotated modes (an outlier spoils its group only), one in mode 8 */
__device__ __forceinline__ int mkq_sg(int mode, int hd) { return mkq_rot(mode) ? hd / 32 : 1; }
__device__ __forceinline__ int mkq_cb(int mode, int isv, int hd) { return mode == 8 ? hd : mkq_v3(mode, isv) ? 3 * hd / 8 : hd / 2; }
/* the fixed random sign of a dimension */
__device__ __forceinline__ float mkq_sign(int d) { return (__popc((unsigned)d * 0x2545F491u + 0x9E3779B9u) & 1) ? -1.f : 1.f; }
/* Lloyd-Max levels of N(0,1), the positive half */
__constant__ float mkq_l3[4] = {0.2451f, 0.7560f, 1.3440f, 2.1520f};
__constant__ float mkq_l4[8] = {0.1284f, 0.3881f, 0.6568f, 0.9424f, 1.2562f, 1.6181f, 2.0690f, 2.7326f};
__device__ __forceinline__ float mkq_lev(int bits, int c) {
    const int h = 1 << (bits - 1);
    return c >= h ? (bits == 3 ? mkq_l3[c - h] : mkq_l4[c - h]) : -(bits == 3 ? mkq_l3[h - 1 - c] : mkq_l4[h - 1 - c]);
}
__device__ __forceinline__ int mkq_code(int bits, float z) {
    const int h = 1 << (bits - 1);
    float a = fabsf(z);
    int k = 0;   /* the nearest positive level: past each midpoint, one more */
    if (bits == 3) { while (k < 3 && a > 0.5f * (mkq_l3[k] + mkq_l3[k + 1])) k++; }
    else           { while (k < 7 && a > 0.5f * (mkq_l4[k] + mkq_l4[k + 1])) k++; }
    return z >= 0.f ? h + k : h - 1 - k;
}
/* one element's stored value (the rotated domain for mode 35), from a packed row */
__device__ __forceinline__ float mkq_get(const unsigned char *codes, int mode, int isv, int d) {
    if (mode == 8) return (float)(signed char)codes[d];
    if (!mkq_v3(mode, isv)) { unsigned b = codes[d >> 1]; return mkq_lev(4, (d & 1) ? (b >> 4) : (b & 15)); }
    const unsigned char *g = codes + 3 * (d >> 3);
    unsigned w = (unsigned)g[0] | ((unsigned)g[1] << 8) | ((unsigned)g[2] << 16);
    return mkq_lev(3, (w >> (3 * (d & 7))) & 7);
}
/* in-place normalised Walsh-Hadamard transform of x[0, n) (n a power of two) by the block's threads */
__device__ __forceinline__ void mkq_fwht(float *x, int n) {
    for (int len = 1; len < n; len <<= 1) {
        __syncthreads();
        for (int i = threadIdx.x; i < n / 2; i += blockDim.x) {
            int j = (i / len) * 2 * len + (i % len);
            float a = x[j], b = x[j + len];
            x[j] = a + b; x[j + len] = a - b;
        }
    }
    __syncthreads();
    const float s = rsqrtf((float)n);
    for (int i = threadIdx.x; i < n; i += blockDim.x) x[i] *= s;
    __syncthreads();
}

/* PUT: rows [t0, t0+n) of every kv head from a float32 or float16 source into the packed mirror. Grid (n, KVH),
 * block 128 (hd <= 256, a power of two for mode 35). */
template <typename ST>
__global__ static void mkq_put_k(unsigned char *__restrict__ dst, const ST *__restrict__ src, CcKvq p) {
    __shared__ float x[256];
    __shared__ int cd[256];
    __shared__ float red[128];
    const int s = blockIdx.x, h = blockIdx.y, tid = threadIdx.x, hd = p.hd, t = p.t0 + s;
    const long long sb = p.src_off + (long long)s * p.src_row + (long long)h * p.src_head;
    for (int d = tid; d < hd; d += blockDim.x) {
        float v = (float)src[sb + d];
        x[d] = mkq_rot(p.mode) ? v * mkq_sign(d) : v;
    }
    if (mkq_rot(p.mode)) mkq_fwht(x, hd); else __syncthreads();
    const int SG = mkq_sg(p.mode, hd);
    __shared__ float gsc[8];
    if (SG > 1) {   /* the rotated modes: each group of 32 its own RMS */
        for (int gi = tid; gi < SG; gi += blockDim.x) {
            float e = 0.f;
            for (int k = 0; k < 32; k++) e += x[gi * 32 + k] * x[gi * 32 + k];
            gsc[gi] = sqrtf(e / 32.f);
        }
    }
    float a = 0.f;
    for (int d = tid; d < hd; d += blockDim.x) a = p.mode == 8 ? fmaxf(a, fabsf(x[d])) : a + x[d] * x[d];
    red[tid] = a;
    __syncthreads();
    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
        if (tid < off) red[tid] = p.mode == 8 ? fmaxf(red[tid], red[tid + off]) : red[tid] + red[tid + off];
        __syncthreads();
    }
    const float scale = p.mode == 8 ? red[0] / 127.f : sqrtf(red[0] / (float)hd);
    const float inv = scale > 0.f ? 1.f / scale : 0.f;
    const int cb = mkq_cb(p.mode, p.isv, hd);
    unsigned char *row = dst + ((size_t)h * p.cap + t) * cb;
    if (p.mode == 8) {
        for (int d = tid; d < hd; d += blockDim.x) {
            int q = __float2int_rn(x[d] * inv);
            row[d] = (unsigned char)(signed char)(q > 127 ? 127 : q < -127 ? -127 : q);
        }
    } else {
        const int bits = mkq_v3(p.mode, p.isv) ? 3 : 4;
        for (int d = tid; d < hd; d += blockDim.x) { const float gs = gsc[d >> 5]; cd[d] = mkq_code(bits, gs > 0.f ? x[d] / gs : 0.f); }
        __syncthreads();
        if (bits == 4) {
            for (int j = tid; j < hd / 2; j += blockDim.x) row[j] = (unsigned char)(cd[2 * j] | (cd[2 * j + 1] << 4));
        } else {
            for (int g = tid; g < hd / 8; g += blockDim.x) {
                unsigned w = 0;
                for (int k = 0; k < 8; k++) w |= (unsigned)cd[8 * g + k] << (3 * k);
                row[3 * g] = (unsigned char)(w & 255); row[3 * g + 1] = (unsigned char)((w >> 8) & 255);
                row[3 * g + 2] = (unsigned char)((w >> 16) & 255);
            }
        }
    }
    float *scs = reinterpret_cast<float *>(dst + (size_t)p.KVH * p.cap * cb) + ((size_t)h * p.cap + t) * SG;
    if (SG > 1) { for (int gi = tid; gi < SG; gi += blockDim.x) scs[gi] = gsc[gi]; }
    else if (tid == 0) scs[0] = scale;
}
/* DEQ: rows [t0, t0+n) into a float16 cache (h, t, d) at (h*dcap + t)*hd + d, in the original domain */
__global__ static void mkq_deq_k(__half *__restrict__ dst, const unsigned char *__restrict__ src, CcKvq p) {
    __shared__ float x[256];
    const int s = blockIdx.x, h = blockIdx.y, tid = threadIdx.x, hd = p.hd, t = p.t0 + s;
    const int cb = mkq_cb(p.mode, p.isv, hd);
    const unsigned char *row = src + ((size_t)h * p.cap + t) * cb;
    const int SG = mkq_sg(p.mode, hd);
    const float *scs = reinterpret_cast<const float *>(src + (size_t)p.KVH * p.cap * cb) + ((size_t)h * p.cap + t) * SG;
    for (int d = tid; d < hd; d += blockDim.x) x[d] = mkq_get(row, p.mode, p.isv, d) * scs[SG > 1 ? d >> 5 : 0];
    if (mkq_rot(p.mode)) {
        mkq_fwht(x, hd);   /* the transform is its own inverse; the signs after */
        for (int d = tid; d < hd; d += blockDim.x) x[d] *= mkq_sign(d);
    }
    __syncthreads();
    for (int d = tid; d < hd; d += blockDim.x) dst[((size_t)h * p.dcap + t) * hd + d] = __float2half_rn(x[d]);
}
/* SUMM: the pages that rows [t0, t0+n) touch, their min and max again from the stored keys. Grid (pages, KVH). */
__global__ static void mkq_summ_k(__half *__restrict__ sm, const unsigned char *__restrict__ kc, CcKvq p) {
    const int pg = p.t0 / p.page + blockIdx.x, h = blockIdx.y, hd = p.hd, end = p.t0 + p.n;
    const int cb = mkq_cb(p.mode, 0, hd), npc = p.cap / p.page;
    const float *sc = reinterpret_cast<const float *>(kc + (size_t)p.KVH * p.cap * cb);
    const int SG = mkq_sg(p.mode, hd);
    for (int d = threadIdx.x; d < hd; d += blockDim.x) {
        float mn = 3.0e38f, mx = -3.0e38f;
        for (int t = pg * p.page; t < (pg + 1) * p.page && t < end; t++) {
            float v = mkq_get(kc + ((size_t)h * p.cap + t) * cb, p.mode, 0, d) * sc[((size_t)h * p.cap + t) * SG + (SG > 1 ? d >> 5 : 0)];
            mn = fminf(mn, v); mx = fmaxf(mx, v);
        }
        __half *o = sm + (((size_t)h * npc + pg) * 2) * hd;
        o[d] = __float2half_rd(mn); o[hd + d] = __float2half_ru(mx);
    }
}
/* the G query heads of kv head h into shared memory, rotated for mode 35 */
__device__ __forceinline__ void mkq_load_q(float (*qs)[256], const float *q, const CcAttn &a, int h, int G, int mode) {
    for (int g = 0; g < G; g++) {
        const int qb = a.q_off + (h * G + g) * a.q_seg;
        for (int d = threadIdx.x; d < a.hd; d += blockDim.x) qs[g][d] = mkq_rot(mode) ? q[qb + d] * mkq_sign(d) : q[qb + d];
        if (mkq_rot(mode)) mkq_fwht(qs[g], a.hd);
    }
    __syncthreads();
}
/* SEL: one block per kv head: each page's bound, the best `budget` pages (+ the first and the last) into
 * list[h][0..), their count into cnt[h]. np <= MKQ_SEL_MAX. */
#define MKQ_SEL_MAX 4096
__global__ static void __launch_bounds__(256) mkq_sel_k(const float *__restrict__ q, const __half *__restrict__ sm,
        int *__restrict__ list, int *__restrict__ cnt, CcKvq p) {
    extern __shared__ float shm[];
    float (*qs)[256] = reinterpret_cast<float (*)[256]>(shm);
    const int G = p.a.H / p.a.KVH, h = blockIdx.x, hd = p.a.hd, npc = p.cap / p.page;
    const int n = p.a.pos_base + 1, np = (n + p.page - 1) / p.page;
    float *key = shm + (size_t)G * 256;
    int *idx = reinterpret_cast<int *>(key + MKQ_SEL_MAX);
    mkq_load_q(qs, q, p.a, h, G, p.mode);
    int P2 = 1; while (P2 < np) P2 <<= 1;
    for (int pg = threadIdx.x; pg < P2; pg += blockDim.x) {
        float b = -3.0e38f;
        if (pg < np) {
            if (pg == 0 || pg == np - 1) b = 3.0e38f;
            else {
                const __half *mn = sm + (((size_t)h * npc + pg) * 2) * hd, *mx = mn + hd;
                for (int g = 0; g < G; g++) {
                    float s = 0.f;
                    for (int d = 0; d < hd; d++) { float qd = qs[g][d]; s += fmaxf(qd * __half2float(mn[d]), qd * __half2float(mx[d])); }
                    b = fmaxf(b, s);
                }
            }
        }
        key[pg] = b; idx[pg] = pg;
    }
    __syncthreads();
    /* bitonic sort, descending by bound */
    for (int k = 2; k <= P2; k <<= 1)
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = threadIdx.x; i < P2; i += blockDim.x) {
                int l = i ^ j;
                if (l > i) {
                    bool desc = (i & k) == 0;
                    float ki = key[i], kl = key[l];
                    if (desc ? ki < kl : ki > kl) { key[i] = kl; key[l] = ki; int t = idx[i]; idx[i] = idx[l]; idx[l] = t; }
                }
            }
            __syncthreads();
        }
    const int keep = np < p.budget_pages ? np : p.budget_pages;
    for (int i = threadIdx.x; i < keep; i += blockDim.x) list[h * MKQ_SEL_MAX + i] = idx[i];
    if (threadIdx.x == 0) cnt[h] = keep;
}
/* ATTN, part 1: grid (KVH, NB), block 128 (4 warps). Block b takes its share of the positions (all of them, or the
 * listed pages'); a warp a position at a time, each lane hd/32 dims of the G heads; each block's (m, l, acc) per
 * head into part. */
template <int G, int DPL>
__global__ static void __launch_bounds__(128) mkq_attn_k(const float *__restrict__ q, const unsigned char *__restrict__ kc,
        const unsigned char *__restrict__ vc, const int *__restrict__ list, const int *__restrict__ cnt,
        float *__restrict__ part, CcKvq p) {
    extern __shared__ float shm[];
    const int h = blockIdx.x, b = blockIdx.y, NB = gridDim.y, hd = DPL * 32;
    float (*qs)[256] = reinterpret_cast<float (*)[256]>(shm);
    mkq_load_q(qs, q, p.a, h, G, p.mode);
    const int n = p.a.pos_base + 1, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int cbk = mkq_cb(p.mode, 0, hd), cbv = mkq_cb(p.mode, 1, hd);   /* DPL: dims a lane */
    const float *ks = reinterpret_cast<const float *>(kc + (size_t)p.KVH * p.cap * cbk);
    const float *vs = reinterpret_cast<const float *>(vc + (size_t)p.KVH * p.cap * cbv);
    const int use_list = list != nullptr;
    const int T = use_list ? cnt[h] * p.page : n;   /* work positions */
    const int per = (T + NB - 1) / NB, w0 = b * per, w1 = min(T, w0 + per);
    float m[G], l[G], acc[G][DPL], qr[G][DPL];
    #pragma unroll
    for (int g = 0; g < G; g++) {
        m[g] = -3.0e38f; l[g] = 0.f;
        for (int k = 0; k < DPL; k++) { acc[g][k] = 0.f; qr[g][k] = qs[g][lane * DPL + k]; }
    }
    for (int w = w0 + warp; w < w1; w += 4) {
        int t = w;
        if (use_list) { t = list[h * MKQ_SEL_MAX + w / p.page] * p.page + w % p.page; if (t >= n) continue; }
        const unsigned char *kr = kc + ((size_t)h * p.cap + t) * cbk, *vr = vc + ((size_t)h * p.cap + t) * cbv;
        const int SG = mkq_sg(p.mode, hd), gi = SG > 1 ? (lane * DPL) >> 5 : 0;   /* a lane's DPL dims share a group */
        const float ksc = ks[((size_t)h * p.cap + t) * SG + gi], vsc = vs[((size_t)h * p.cap + t) * SG + gi];
        float kv[DPL], vv[DPL];
        #pragma unroll
        for (int k = 0; k < DPL; k++) {
            kv[k] = mkq_get(kr, p.mode, 0, lane * DPL + k) * ksc;
            vv[k] = mkq_get(vr, p.mode, 1, lane * DPL + k) * vsc;
        }
        #pragma unroll
        for (int g = 0; g < G; g++) {
            float s = 0.f;
            #pragma unroll
            for (int k = 0; k < DPL; k++) s += qr[g][k] * kv[k];
            for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
            s *= p.a.scale;
            float mn = fmaxf(m[g], s), corr = __expf(m[g] - mn), e = __expf(s - mn);
            l[g] = l[g] * corr + e;
            #pragma unroll
            for (int k = 0; k < DPL; k++) acc[g][k] = acc[g][k] * corr + e * vv[k];
            m[g] = mn;
        }
    }
    /* the 4 warps merged: each warp's m, l and acc through shared memory (reusing qs) */
    __syncthreads();
    float *wm = shm, *wl = shm + 4 * MKQ_MAXG, *wa = shm + 8 * MKQ_MAXG;   /* wa: [4][G][hd] */
    if (lane == 0) {
        #pragma unroll
        for (int g = 0; g < G; g++) { wm[warp * MKQ_MAXG + g] = m[g]; wl[warp * MKQ_MAXG + g] = l[g]; }
    }
    #pragma unroll
    for (int g = 0; g < G; g++)
        #pragma unroll
        for (int k = 0; k < DPL; k++) wa[((size_t)warp * G + g) * hd + lane * DPL + k] = acc[g][k];
    __syncthreads();
    float *pb = part + ((size_t)h * NB + b) * G * (2 + hd);
    for (int i = threadIdx.x; i < G * hd; i += blockDim.x) {
        const int g = i / hd, d = i % hd;
        float M = -3.0e38f;
        for (int k = 0; k < 4; k++) M = fmaxf(M, wm[k * MKQ_MAXG + g]);
        float L = 0.f, A = 0.f;
        for (int k = 0; k < 4; k++) {
            float f = wm[k * MKQ_MAXG + g] > -1.0e38f ? __expf(wm[k * MKQ_MAXG + g] - M) : 0.f;
            L += wl[k * MKQ_MAXG + g] * f; A += wa[((size_t)k * G + g) * hd + d] * f;
        }
        pb[(size_t)g * (2 + hd) + 2 + d] = A;
        if (d == 0) { pb[(size_t)g * (2 + hd)] = M; pb[(size_t)g * (2 + hd) + 1] = L; }
    }
}
/* ATTN, part 1 for int8 rows (mode 8), the fast path (MKQ_FAST=0: mkq_attn_k): a warp takes U = 4 positions a step,
 * each lane's DPL codes of a row in one load (2, 4 or 8 bytes), the U x G dot products' shuffles independent of one
 * another (mkq_attn_k waited on each position's in turn) and one rescale of the running sums a step. Same parts
 * as mkq_attn_k, merged by mkq_merge_k. GTX 1650, Qwen3-4B (8 kv heads, G 4, hd 128) at 3K positions: the decode
 * step's attention was ~5.5 ms of a 25 ms token. */
template <int DPL> struct MkqVec;
template <> struct MkqVec<2> { typedef unsigned short T; };
template <> struct MkqVec<4> { typedef unsigned int T; };
template <> struct MkqVec<8> { typedef uint2 T; };
template <int DPL> __device__ __forceinline__ void mkq_unpack8(const unsigned char *r, int lane, float *x) {
    typedef typename MkqVec<DPL>::T VT;
    VT v = *reinterpret_cast<const VT *>(r + lane * DPL);
    const signed char *b = reinterpret_cast<const signed char *>(&v);
#pragma unroll
    for (int k = 0; k < DPL; k++) x[k] = (float)b[k];
}
template <int G, int DPL>
__global__ static void __launch_bounds__(128) mkq_attn8_k(const float *__restrict__ q, const unsigned char *__restrict__ kc,
        const unsigned char *__restrict__ vc, const int *__restrict__ list, const int *__restrict__ cnt,
        float *__restrict__ part, CcKvq p) {
    constexpr int U = 4;
    extern __shared__ float shm[];
    const int h = blockIdx.x, b = blockIdx.y, NB = gridDim.y, hd = DPL * 32;
    float (*qs)[256] = reinterpret_cast<float (*)[256]>(shm);
    mkq_load_q(qs, q, p.a, h, G, p.mode);
    const int n = p.a.pos_base + 1, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const float *ks = reinterpret_cast<const float *>(kc + (size_t)p.KVH * p.cap * hd);
    const float *vs = reinterpret_cast<const float *>(vc + (size_t)p.KVH * p.cap * hd);
    const int use_list = list != nullptr;
    const int T = use_list ? cnt[h] * p.page : n;
    const int per = (T + NB - 1) / NB, w0 = b * per, w1 = min(T, w0 + per);
    float m[G], l[G], acc[G][DPL], qr[G][DPL];
#pragma unroll
    for (int g = 0; g < G; g++) {
        m[g] = -3.0e38f; l[g] = 0.f;
#pragma unroll
        for (int k = 0; k < DPL; k++) { acc[g][k] = 0.f; qr[g][k] = qs[g][lane * DPL + k] * p.a.scale; }
    }
    for (int w = w0 + warp * U; w < w1; w += 4 * U) {
        int t[U]; bool ok[U];
#pragma unroll
        for (int u = 0; u < U; u++) {
            int x = w + u; ok[u] = x < w1; t[u] = x;
            if (ok[u] && use_list) { t[u] = list[h * MKQ_SEL_MAX + x / p.page] * p.page + x % p.page; ok[u] = t[u] < n; }
            if (!ok[u]) t[u] = 0;
        }
        float kv[U][DPL], vv[U][DPL], ksc[U], vsc[U];
#pragma unroll
        for (int u = 0; u < U; u++) {
            const size_t row = (size_t)h * p.cap + t[u];
            mkq_unpack8<DPL>(kc + row * hd, lane, kv[u]);
            mkq_unpack8<DPL>(vc + row * hd, lane, vv[u]);
            ksc[u] = ks[row]; vsc[u] = vs[row];
        }
        float s[U][G];
#pragma unroll
        for (int u = 0; u < U; u++)
#pragma unroll
            for (int g = 0; g < G; g++) {
                float a = 0.f;
#pragma unroll
                for (int k = 0; k < DPL; k++) a += qr[g][k] * kv[u][k];
                s[u][g] = a;
            }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1)
#pragma unroll
            for (int u = 0; u < U; u++)
#pragma unroll
                for (int g = 0; g < G; g++) s[u][g] += __shfl_xor_sync(0xffffffffu, s[u][g], off);
#pragma unroll
        for (int g = 0; g < G; g++) {
            float mx = m[g];
#pragma unroll
            for (int u = 0; u < U; u++) { s[u][g] = ok[u] ? s[u][g] * ksc[u] : -3.0e38f; mx = fmaxf(mx, s[u][g]); }
            const float corr = __expf(m[g] - mx);
            float e[U], el = 0.f;
#pragma unroll
            for (int u = 0; u < U; u++) { e[u] = ok[u] ? __expf(s[u][g] - mx) * vsc[u] : 0.f; el += ok[u] ? __expf(s[u][g] - mx) : 0.f; }
            l[g] = l[g] * corr + el;
#pragma unroll
            for (int k = 0; k < DPL; k++) {
                float a = acc[g][k] * corr;
#pragma unroll
                for (int u = 0; u < U; u++) a += e[u] * vv[u][k];
                acc[g][k] = a;
            }
            m[g] = mx;
        }
    }
    __syncthreads();
    float *wm = shm, *wl = shm + 4 * MKQ_MAXG, *wa = shm + 8 * MKQ_MAXG;
    if (lane == 0) {
#pragma unroll
        for (int g = 0; g < G; g++) { wm[warp * MKQ_MAXG + g] = m[g]; wl[warp * MKQ_MAXG + g] = l[g]; }
    }
#pragma unroll
    for (int g = 0; g < G; g++)
#pragma unroll
        for (int k = 0; k < DPL; k++) wa[((size_t)warp * G + g) * hd + lane * DPL + k] = acc[g][k];
    __syncthreads();
    float *pb = part + ((size_t)h * NB + b) * G * (2 + hd);
    for (int i = threadIdx.x; i < G * hd; i += blockDim.x) {
        const int g = i / hd, d = i % hd;
        float M = -3.0e38f;
        for (int k = 0; k < 4; k++) M = fmaxf(M, wm[k * MKQ_MAXG + g]);
        float L = 0.f, A = 0.f;
        for (int k = 0; k < 4; k++) {
            float f = wm[k * MKQ_MAXG + g] > -1.0e38f ? __expf(wm[k * MKQ_MAXG + g] - M) : 0.f;
            L += wl[k * MKQ_MAXG + g] * f; A += wa[((size_t)k * G + g) * hd + d] * f;
        }
        pb[(size_t)g * (2 + hd) + 2 + d] = A;
        if (d == 0) { pb[(size_t)g * (2 + hd)] = M; pb[(size_t)g * (2 + hd) + 1] = L; }
    }
}
/* the same, 8 lanes a position (DPS = hd / 8 dims a lane, one 8- or 16-byte load of K and of V): a warp's four
 * groups take four positions at once, so a score's sum takes 3 shuffles shared by four positions (mkq_attn8_k: 5
 * shuffles a position, the 32 lanes of one) and the exponentials are a quarter of the warp's instructions. Each
 * group keeps its own running (m, l, acc), joined across the groups at the end. For G * DPS <= 64 (accumulators a
 * lane): Qwen3 4B/8B (G 4, hd 128), hd 64 models. */
template <int DPS> struct MkqVecS;
template <> struct MkqVecS<8> { typedef uint2 T; };
template <> struct MkqVecS<16> { typedef uint4 T; };
template <int G, int DPS>
__global__ static void __launch_bounds__(128) mkq_attn8g_k(const float *__restrict__ q, const unsigned char *__restrict__ kc,
        const unsigned char *__restrict__ vc, const int *__restrict__ list, const int *__restrict__ cnt,
        float *__restrict__ part, CcKvq p) {
    typedef typename MkqVecS<DPS>::T VT;
    extern __shared__ float shm[];
    const int h = blockIdx.x, b = blockIdx.y, hd = DPS * 8;
    float (*qs)[256] = reinterpret_cast<float (*)[256]>(shm);
    mkq_load_q(qs, q, p.a, h, G, p.mode);
    const int n = p.a.pos_base + 1, lane = threadIdx.x & 31, warp = threadIdx.x >> 5, grp = lane >> 3, sub = lane & 7;
    const float *ks = reinterpret_cast<const float *>(kc + (size_t)p.KVH * p.cap * hd);
    const float *vs = reinterpret_cast<const float *>(vc + (size_t)p.KVH * p.cap * hd);
    const int use_list = list != nullptr;
    const int T = use_list ? cnt[h] * p.page : n;
    const int per = (T + gridDim.y - 1) / gridDim.y, w0 = b * per, w1 = min(T, w0 + per);
    float m[G], l[G], acc[G][DPS], qr[G][DPS];
#pragma unroll
    for (int g = 0; g < G; g++) {
        m[g] = -3.0e38f; l[g] = 0.f;
#pragma unroll
        for (int k = 0; k < DPS; k++) { acc[g][k] = 0.f; qr[g][k] = qs[g][sub * DPS + k] * p.a.scale; }
    }
    for (int w = w0 + warp * 4 + grp; w - grp < w1; w += 16) {
        bool ok = w < w1; int t = ok ? w : w0;
        if (ok && use_list) { t = list[h * MKQ_SEL_MAX + w / p.page] * p.page + w % p.page; if (t >= n) { ok = false; t = 0; } }
        const size_t row = (size_t)h * p.cap + t;
        VT kraw = *reinterpret_cast<const VT *>(kc + row * hd + sub * DPS);
        VT vraw = *reinterpret_cast<const VT *>(vc + row * hd + sub * DPS);
        const float ksc = ks[row], vsc = vs[row];
        const signed char *kb = reinterpret_cast<const signed char *>(&kraw), *vb = reinterpret_cast<const signed char *>(&vraw);
        float kv[DPS], vv[DPS];
#pragma unroll
        for (int k = 0; k < DPS; k++) { kv[k] = (float)kb[k]; vv[k] = (float)vb[k]; }
        float s[G];
#pragma unroll
        for (int g = 0; g < G; g++) {
            float a = 0.f;
#pragma unroll
            for (int k = 0; k < DPS; k++) a += qr[g][k] * kv[k];
            s[g] = a;
        }
#pragma unroll
        for (int off = 1; off < 8; off <<= 1)
#pragma unroll
            for (int g = 0; g < G; g++) s[g] += __shfl_xor_sync(0xffffffffu, s[g], off);
        if (ok) {
#pragma unroll
            for (int g = 0; g < G; g++) {
                const float x = s[g] * ksc, mn = fmaxf(m[g], x), corr = __expf(m[g] - mn), e = __expf(x - mn);
                l[g] = l[g] * corr + e;
                const float ev = e * vsc;
#pragma unroll
                for (int k = 0; k < DPS; k++) acc[g][k] = acc[g][k] * corr + ev * vv[k];
                m[g] = mn;
            }
        }
    }
    /* the four groups joined (lanes sub, sub + 8, + 16, + 24 hold the same dims) */
#pragma unroll
    for (int off = 8; off < 32; off <<= 1)
#pragma unroll
        for (int g = 0; g < G; g++) {
            const float m2 = __shfl_xor_sync(0xffffffffu, m[g], off), l2 = __shfl_xor_sync(0xffffffffu, l[g], off);
            const float mn = fmaxf(m[g], m2);
            const float f1 = m[g] > -1.0e38f ? __expf(m[g] - mn) : 0.f, f2 = m2 > -1.0e38f ? __expf(m2 - mn) : 0.f;
#pragma unroll
            for (int k = 0; k < DPS; k++) { const float a2 = __shfl_xor_sync(0xffffffffu, acc[g][k], off); acc[g][k] = acc[g][k] * f1 + a2 * f2; }
            l[g] = l[g] * f1 + l2 * f2; m[g] = mn;
        }
    __syncthreads();
    float *wm = shm, *wl = shm + 4 * MKQ_MAXG, *wa = shm + 8 * MKQ_MAXG;
    if (lane == 0) {
#pragma unroll
        for (int g = 0; g < G; g++) { wm[warp * MKQ_MAXG + g] = m[g]; wl[warp * MKQ_MAXG + g] = l[g]; }
    }
    if (grp == 0)
#pragma unroll
        for (int g = 0; g < G; g++)
#pragma unroll
            for (int k = 0; k < DPS; k++) wa[((size_t)warp * G + g) * hd + sub * DPS + k] = acc[g][k];
    __syncthreads();
    float *pb = part + ((size_t)h * gridDim.y + b) * G * (2 + hd);
    for (int i = threadIdx.x; i < G * hd; i += blockDim.x) {
        const int g = i / hd, d = i % hd;
        float M = -3.0e38f;
        for (int k = 0; k < 4; k++) M = fmaxf(M, wm[k * MKQ_MAXG + g]);
        float L = 0.f, A = 0.f;
        for (int k = 0; k < 4; k++) {
            float f = wm[k * MKQ_MAXG + g] > -1.0e38f ? __expf(wm[k * MKQ_MAXG + g] - M) : 0.f;
            L += wl[k * MKQ_MAXG + g] * f; A += wa[((size_t)k * G + g) * hd + d] * f;
        }
        pb[(size_t)g * (2 + hd) + 2 + d] = A;
        if (d == 0) { pb[(size_t)g * (2 + hd)] = M; pb[(size_t)g * (2 + hd) + 1] = L; }
    }
}
typedef void (*MkqAttnFn)(const float *, const unsigned char *, const unsigned char *, const int *, const int *, float *, CcKvq);
/* MKQ_GROUPS=0: the 32-lanes-a-position kernel for every shape */
static int mkq_groups_on(void) { static int v = -1; if (v < 0) { const char *e = getenv("MKQ_GROUPS"); v = !(e && *e == '0'); } return v; }
template <int G, int DPL> static MkqAttnFn mkq_fast_kernel(void) {
    if constexpr (G * DPL * 4 <= 64 && (DPL == 2 || DPL == 4)) { if (mkq_groups_on()) return mkq_attn8g_k<G, DPL * 4>; }
    return mkq_attn8_k<G, DPL>;
}
static int mkq_fast_on(void) { static int v = -1; if (v < 0) { const char *e = getenv("MKQ_FAST"); v = !(e && *e == '0'); } return v; }
/* ATTN, part 2: grid (H), block 128: the NB parts of head hq merged, rotated back (mode 35), gated, written */
__global__ static void mkq_merge_k(const float *__restrict__ part, float *__restrict__ o, const float *__restrict__ gt, CcKvq p, int NB) {
    __shared__ float x[256];
    const int hq = blockIdx.x, G = p.a.H / p.a.KVH, h = hq / G, g = hq % G, hd = p.a.hd;
    float M = -3.0e38f;
    for (int b = 0; b < NB; b++) M = fmaxf(M, part[(((size_t)h * NB + b) * G + g) * (2 + hd)]);
    float L = 0.f;
    for (int b = 0; b < NB; b++) {
        const float *pb = part + (((size_t)h * NB + b) * G + g) * (2 + hd);
        if (pb[0] > -1.0e38f) L += pb[1] * __expf(pb[0] - M);
    }
    const float inv = L > 0.f ? 1.f / L : 0.f;
    for (int d = threadIdx.x; d < hd; d += blockDim.x) {
        float A = 0.f;
        for (int b = 0; b < NB; b++) {
            const float *pb = part + (((size_t)h * NB + b) * G + g) * (2 + hd);
            if (pb[0] > -1.0e38f) A += pb[2 + d] * __expf(pb[0] - M);
        }
        x[d] = A * inv;
    }
    if (mkq_rot(p.mode)) {
        mkq_fwht(x, hd);
        for (int d = threadIdx.x; d < hd; d += blockDim.x) x[d] *= mkq_sign(d);
    }
    __syncthreads();
    const int ob = p.a.o_off + hq * hd, gb = p.a.g_off + hq * p.a.g_seg;
    for (int d = threadIdx.x; d < hd; d += blockDim.x) {
        float v = x[d];
        if (p.a.has_gate) v *= 1.f / (1.f + __expf(-gt[gb + d]));
        o[ob + d] = v;
    }
}

static float *g_mkq_part; static size_t g_mkq_part_n;
static int *g_mkq_list; static size_t g_mkq_list_n;
static int mkq_scratch(CcCtx *c, size_t parts, size_t lists) {
    if (parts > g_mkq_part_n) {
        if (g_mkq_part) cudaFree(g_mkq_part);
        g_mkq_part = nullptr; g_mkq_part_n = 0;
        if (!cc_ok(c, cudaMalloc((void **)&g_mkq_part, parts * sizeof(float)), "kvq parts")) return 0;
        g_mkq_part_n = parts;
    }
    if (lists > g_mkq_list_n) {
        if (g_mkq_list) cudaFree(g_mkq_list);
        g_mkq_list = nullptr; g_mkq_list_n = 0;
        if (!cc_ok(c, cudaMalloc((void **)&g_mkq_list, lists * sizeof(int)), "kvq lists")) return 0;
        g_mkq_list_n = lists;
    }
    return 1;
}
/* ---- mode 4 (sc_kv4.cuh): keys 4-bit per channel, values 4-bit rotated, the newest positions float16 ---- */
#include "sc_kv4.cuh"
struct Kv4Bufs { unsigned char *kc, *vc; __half *kp, *vs, *kr, *vr; };
/* the parts of a layer's K and V buffers (cuda_chain.h CcKvq: mode 4) */
static Kv4Bufs kv4_bufs(void *kb, void *vb, int KVH, int cap, int hd, int R) {
    Kv4Bufs b;
    unsigned char *k = reinterpret_cast<unsigned char *>(kb), *v = reinterpret_cast<unsigned char *>(vb);
    const size_t codes = (size_t)KVH * cap * hd / 2;
    b.kc = k; b.kp = reinterpret_cast<__half *>(k + codes);
    b.kr = reinterpret_cast<__half *>(k + codes + (size_t)KVH * (cap / KV4_GRP) * 2 * hd * 2);
    b.vc = v; b.vs = reinterpret_cast<__half *>(v + codes);
    b.vr = reinterpret_cast<__half *>(v + codes + (size_t)KVH * cap * (hd / 32) * 2);
    (void)R;
    return b;
}
static inline int kv4_front(int n, int win) { const int f = (n - win) / KV4_GRP * KV4_GRP; return f > 0 ? f : 0; }
static Kv4P kv4_p(const CcKvq *q) {
    Kv4P p; memset(&p, 0, sizeof p);
    p.KVH = q->KVH; p.hd = q->hd; p.cap = q->cap; p.win = q->win; p.R = q->win + KV4_GRP; p.vlut = q->vlut;
    p.src_off = q->src_off; p.src_row = q->src_row; p.src_head = q->src_head; p.dcap = q->dcap;
    return p;
}
static int cc_kv4(CcCtx *c, CcBuf *b0, CcBuf *b1, CcBuf *b2, CcBuf *b3, CcBuf *b4, const CcKvq *q) {
    if (q->op == MINE_KVQ_CAPS) return 1;
    if (q->cap % KV4_GRP || q->win < 0 || q->win % KV4_GRP || q->vlut < 0 || q->vlut > 1 || q->KVH < 1) return 0;
    Kv4P p = kv4_p(q);
    if (q->op == MINE_KVQ_PUT) {
        if (!b0 || !b1 || !b2 || !b3 || q->n < 1 || q->t0 < 0 || q->t0 + q->n > q->cap) return 0;
        Kv4Bufs B = kv4_bufs(fpw(b0), fpw(b2), q->KVH, q->cap, q->hd, p.R);
        const int t0 = q->t0, end = t0 + q->n, f0 = kv4_front(t0, q->win), f1 = kv4_front(end, q->win);
        int nq = q->nq < 0 ? 0 : q->nq > q->cap ? q->cap : q->nq;
        if (nq > f0) {   /* a rewind below the packed frontier: its recent rows back into the ring */
            const int r1 = nq < t0 ? nq : t0;
            if (r1 > f0) {
                p.t0 = f0;
                coli_launch(kv4_unring_k, dim3((unsigned)(r1 - f0), (unsigned)q->KVH), 128, 0, c->stream, B.kr, B.vr, B.kc, B.kp, B.vc, B.vs, p);
                if (!launched(c, "kv4 unring")) return 0;
            }
            nq = f0;
        }
        p.pos_base = t0;
        if (f1 > nq) {
            p.g0 = nq / KV4_GRP;
            const dim3 g((unsigned)((f1 - nq) / KV4_GRP), (unsigned)q->KVH);
            if (q->src_f16) coli_launch(kv4_put_k<__half>, g, 128, 0, c->stream, B.kc, B.kp, B.vc, B.vs, B.kr, B.vr,
                                        reinterpret_cast<const __half *>(fp(b1)), reinterpret_cast<const __half *>(fp(b3)), p);
            else coli_launch(kv4_put_k<float>, g, 128, 0, c->stream, B.kc, B.kp, B.vc, B.vs, B.kr, B.vr, fp(b1), fp(b3), p);
            if (!launched(c, "kv4 put")) return 0;
        }
        const int r0 = f1 > t0 ? f1 : t0;
        if (end > r0) {
            p.t0 = r0;
            const dim3 g((unsigned)(end - r0), (unsigned)q->KVH);
            if (q->src_f16) coli_launch(kv4_ring_k<__half>, g, 128, 0, c->stream, B.kr, B.vr,
                                        reinterpret_cast<const __half *>(fp(b1)), reinterpret_cast<const __half *>(fp(b3)), p);
            else coli_launch(kv4_ring_k<float>, g, 128, 0, c->stream, B.kr, B.vr, fp(b1), fp(b3), p);
            if (!launched(c, "kv4 ring")) return 0;
        }
        return 1;
    }
    if (q->op == MINE_KVQ_DEQ) {
        if (!b0 || !b1 || !b2 || !b3 || q->n < 1 || q->t0 < 0 || q->t0 + q->n > q->cap || q->t0 + q->n > q->dcap) return 0;
        Kv4Bufs B = kv4_bufs(const_cast<float *>(fp(b0)), const_cast<float *>(fp(b2)), q->KVH, q->cap, q->hd, p.R);
        p.t0 = q->t0; p.nq = q->nq;
        __half *ok16 = reinterpret_cast<__half *>(fpw(b1)), *ov16 = reinterpret_cast<__half *>(fpw(b3));
        const dim3 g((unsigned)((q->n + 7) / 8), (unsigned)q->KVH);
        if (q->hd == 64) coli_launch(kv4_deqw_k<64>, g, 256, 0, c->stream, ok16, ov16, B.kc, B.kp, B.vc, B.vs, B.kr, B.vr, p, q->n);
        else if (q->hd == 128) coli_launch(kv4_deqw_k<128>, g, 256, 0, c->stream, ok16, ov16, B.kc, B.kp, B.vc, B.vs, B.kr, B.vr, p, q->n);
        else coli_launch(kv4_deqw_k<256>, g, 256, 0, c->stream, ok16, ov16, B.kc, B.kp, B.vc, B.vs, B.kr, B.vr, p, q->n);
        return launched(c, "kv4 deq");
    }
    if (q->op != MINE_KVQ_ATTN || !b0 || !b1 || !b2 || !b3 || q->a.S != 1 || q->a.H % q->a.KVH || q->a.hd != q->hd) return 0;
    const int G = q->a.H / q->a.KVH, hd = q->hd, n = q->a.pos_base + 1;
    if (q->a.has_gate && !b4) return 0;
    Kv4Bufs B = kv4_bufs(const_cast<float *>(fp(b1)), const_cast<float *>(fp(b2)), q->KVH, q->cap, hd, p.R);
    p.H = q->a.H; p.n = n; p.nq = q->nq < n ? q->nq : kv4_front(n, q->win);
    p.scale = q->a.scale; p.q_off = q->a.q_off; p.q_seg = q->a.q_seg; p.o_off = q->a.o_off;
    p.has_gate = q->a.has_gate; p.g_off = q->a.g_off; p.g_seg = q->a.g_seg;
    /* parts: about 16 groups (512 positions) each, as the int8 path's measured best; at most 64 */
    static int per_env = -1;
    if (per_env < 0) { const char *e = getenv("KV4_PER"); per_env = e && atoi(e) >= 1 ? atoi(e) : 16; }
    int NB = (p.nq / KV4_GRP) / per_env; if (NB < 1) NB = 1; if (NB > 64) NB = 64;
    if (!mkq_scratch(c, (size_t)q->KVH * NB * G * (2 + hd), 0)) return 0;
    const float *qp = fp(b0);
    const dim3 grid((unsigned)q->KVH, (unsigned)NB);
#define KV4_GO(GG, DD) coli_launch(kv4_attn_k<GG, DD>, grid, 128, 0, c->stream, qp, B.kc, B.kp, B.vc, B.vs, B.kr, B.vr, g_mkq_part, p)
#define KV4_HD(GG) do { if (hd == 64) KV4_GO(GG, 64); else if (hd == 128) KV4_GO(GG, 128); else KV4_GO(GG, 256); } while (0)
    switch (G) {
    case 1: KV4_HD(1); break;
    case 2: KV4_HD(2); break;
    case 4: KV4_HD(4); break;
    case 8: KV4_HD(8); break;
    default: return 0;
    }
#undef KV4_HD
#undef KV4_GO
    if (!launched(c, "kv4 attention")) return 0;
    coli_launch(kv4_merge_k, dim3((unsigned)q->a.H), 128, 0, c->stream, g_mkq_part, fpw(b3), b4 ? fp(b4) : nullptr, p, NB);
    return launched(c, "kv4 merge");
}

/* the one entry point (CcKvq.op): PUT (b0 dst packed, b1 src), DEQ (b0 src packed, b1 dst float16), SUMM (b0 packed K,
 * b1 summaries), ATTN (b0 q, b1 packed K, b2 packed V, b3 out, b4 gate or NULL, b5 summaries or NULL for every
 * position; quest when b5 and budget_pages > 0) */
static int cc_mine_kvq(CcBuf *b0, CcBuf *b1, CcBuf *b2, CcBuf *b3, CcBuf *b4, CcBuf *b5, const CcKvq *p) {
    CcCtx *c = live();
    if (c && p && p->mode == 4) return p->hd >= 64 && p->hd <= 256 && !(p->hd & (p->hd - 1)) ? cc_kv4(c, b0, b1, b2, b3, b4, p) : 0;
    if (!c || !p || (p->mode != 8 && p->mode != 35 && p->mode != 44 && p->mode != 34) || p->hd < 32 || p->hd > 256 || (p->hd & (p->hd - 1))) return 0;
    if (p->op == MINE_KVQ_PUT || p->op == MINE_KVQ_DEQ) {
        if (!b0 || !b1 || p->n < 1 || p->KVH < 1) return 0;
        dim3 g((unsigned)p->n, (unsigned)p->KVH);
        if (p->op == MINE_KVQ_PUT) {
            unsigned char *d = reinterpret_cast<unsigned char *>(fpw(b0));
            if (p->src_f16) coli_launch(mkq_put_k<__half>, g, 128, 0, c->stream, d, reinterpret_cast<const __half *>(fp(b1)), *p);
            else coli_launch(mkq_put_k<float>, g, 128, 0, c->stream, d, fp(b1), *p);
            return launched(c, "kvq put");
        }
        coli_launch(mkq_deq_k, g, 128, 0, c->stream, reinterpret_cast<__half *>(fpw(b1)), reinterpret_cast<const unsigned char *>(fp(b0)), *p);
        return launched(c, "kvq deq");
    }
    if (p->op == MINE_KVQ_SUMM) {
        if (!b0 || !b1 || p->n < 1 || p->page < 1) return 0;
        int pages = (p->t0 + p->n - 1) / p->page - p->t0 / p->page + 1;
        coli_launch(mkq_summ_k, dim3((unsigned)pages, (unsigned)p->KVH), 128, 0, c->stream,
                    reinterpret_cast<__half *>(fpw(b1)), reinterpret_cast<const unsigned char *>(fp(b0)), *p);
        return launched(c, "kvq summaries");
    }
    if (p->op != MINE_KVQ_ATTN || !b0 || !b1 || !b2 || !b3 || p->a.S != 1 || p->a.H % p->a.KVH) return 0;
    const int G = p->a.H / p->a.KVH, KVH = p->a.KVH, hd = p->a.hd, n = p->a.pos_base + 1;
    if (G > MKQ_MAXG || (p->a.has_gate && !b4) || (hd != 64 && hd != 128 && hd != 256) || p->a.hd != p->hd) return 0;
    const int quest = b5 && p->budget_pages > 0 && p->page > 0 && (n + p->page - 1) / p->page > p->budget_pages;
    if (quest && (n + p->page - 1) / p->page > MKQ_SEL_MAX) return 0;
    const int T = quest ? p->budget_pages * p->page : n;
    /* the fast path's parts: about 512 positions each (measured on the GTX 1650 at 3K positions, Qwen3-4B's shape:
     * 82 us a layer against 101-219 for 128-3050; more blocks cost more in their joins than they gain) */
    const int fast = p->mode == 8 && mkq_fast_on();
    static int per_env = -1;
    if (per_env < 0) { const char *e = getenv("MKQ_PER"); per_env = e && atoi(e) >= 32 ? atoi(e) : 512; }
    int NB = fast ? T / per_env : T / 256; if (NB < 1) NB = 1; if (NB > (fast ? 64 : 32)) NB = fast ? 64 : 32;
    if (!mkq_scratch(c, (size_t)KVH * NB * G * (2 + hd), (size_t)KVH * MKQ_SEL_MAX + KVH)) return 0;
    int *list = nullptr, *cnt = nullptr;
    if (quest) {
        list = g_mkq_list; cnt = g_mkq_list + (size_t)KVH * MKQ_SEL_MAX;
        size_t sm = (size_t)G * 256 * sizeof(float) + (size_t)MKQ_SEL_MAX * (sizeof(float) + sizeof(int));
        static int attr_set;
        if (!attr_set) { cudaFuncSetAttribute(mkq_sel_k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm); attr_set = 1; }
        coli_launch(mkq_sel_k, dim3((unsigned)KVH), 256, sm, c->stream, fp(b0), reinterpret_cast<const __half *>(fp(b5)), list, cnt, *p);
        if (!launched(c, "kvq select")) return 0;
    }
    size_t sm = (size_t)G * 256 * sizeof(float);
    size_t sm2 = (size_t)8 * MKQ_MAXG * sizeof(float) + (size_t)4 * G * hd * sizeof(float);
    if (sm2 > sm) sm = sm2;
    if (sm > 48 * 1024) return 0;
    const unsigned char *kp = reinterpret_cast<const unsigned char *>(fp(b1)), *vp = reinterpret_cast<const unsigned char *>(fp(b2));
    const dim3 grid((unsigned)KVH, (unsigned)NB);
#define MKQ_GO(GG, DD) do { auto kf = fast ? mkq_fast_kernel<GG, DD>() : mkq_attn_k<GG, DD>; \
        cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm); \
        coli_launch(kf, grid, 128, sm, c->stream, fp(b0), kp, vp, list, cnt, g_mkq_part, *p); } while (0)
#define MKQ_HD(GG) do { if (hd == 64) MKQ_GO(GG, 2); else if (hd == 128) MKQ_GO(GG, 4); else MKQ_GO(GG, 8); } while (0)
    switch (G) {
    case 1: MKQ_HD(1); break;
    case 2: MKQ_HD(2); break;
    case 4: MKQ_HD(4); break;
    case 8: MKQ_HD(8); break;
    case 16: MKQ_HD(16); break;
    default: return 0;
    }
#undef MKQ_HD
#undef MKQ_GO
    if (!launched(c, "kvq attention")) return 0;
    coli_launch(mkq_merge_k, dim3((unsigned)p->a.H), 128, 0, c->stream, g_mkq_part, fpw(b3), b4 ? fp(b4) : nullptr, *p, NB);
    return launched(c, "kvq merge");
}
